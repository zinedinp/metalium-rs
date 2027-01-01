//! Qwen4's routed experts as a checkpoint stores them, read in place from the memory-mapped shards
//! and made F32 only when a token is routed to one. 256 experts a layer, 40 layers: 31 GB as FP8, 64 GB
//! as BF16, 129 GB as F32. Two forms, told apart by their tensors' names:
//!
//! - **FP8**, a tensor an expert and projection: `layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.weight`
//!   (F8_E4M3, `[out, in]`), each with F32 `weight_scale_inv` blocks of `[128, 128]` (`e4m3 * scale`,
//!   one F32 rounding: [`BlockScaled`]);
//! - **BF16**, two tensors a layer: `layers.{l}.mlp.experts.gate_up_proj` (`[experts, 2 ff, hidden]`, an
//!   expert's gate and then its up) and `.down_proj` (`[experts, hidden, ff]`), as `transformers` keeps
//!   them and a fine-tune of it writes them.

use std::collections::HashMap;
use std::ops::Range;
use std::path::PathBuf;

use super::Qwen4Config;
use crate::expert_bank::{ExpertMatrix, PackedExperts};
use crate::fp8::{bf16, BlockScaled};
use crate::load::{LoadError, MappedFile};

/// FP8 weights' block of rows and columns per scale.
const BLOCK: [usize; 2] = [128, 128];

/// The routed experts of every layer, or of a run of them, each dequantised when asked for.
pub type ExpertBank = crate::expert_bank::ExpertBank<CheckpointExperts>;

/// Where one projection, `[rows, cols]` in the file, lies: its values' file and offset, and the scales of
/// one in FP8; `None`: BF16.
#[derive(Clone, Debug)]
struct Packed {
    file: usize,
    offset: usize,
    rows: usize,
    cols: usize,
    scales: Option<Vec<f32>>,
}

/// The routed experts packed in the memory-mapped checkpoint.
pub struct CheckpointExperts {
    maps: Vec<MappedFile>,
    /// The layer `experts` begin with.
    first: usize,
    /// `[layer][expert]`: gate, up, down.
    experts: Vec<Vec<[Packed; 3]>>,
    hidden: usize,
    ff: usize,
}

impl CheckpointExperts {
    /// The matrix as an FP8 file has it, `[out, in]`.
    fn scaled<'a>(&'a self, p: &'a Packed, scales: &'a [f32]) -> BlockScaled<'a> {
        BlockScaled {
            values: &self.maps[p.file][p.offset..][..p.rows * p.cols],
            size: [p.rows, p.cols],
            scales,
            block: BLOCK,
        }
    }
}

/// The block of a BF16 matrix's transpose that is its columns `cs` by its rows `rs`, written as
/// [`BlockScaled::dequantize_transposed`] writes one. `bytes` are the matrix's, `cols` values a row.
fn transposed_bf16(
    bytes: &[u8],
    cols: usize,
    [cs, rs]: [Range<usize>; 2],
    out: &mut [f32],
    stride: usize,
) {
    /// A square at a time, so that neither side strides over a page a value.
    const SQUARE: usize = 32;
    for r0 in rs.clone().step_by(SQUARE) {
        for c0 in cs.clone().step_by(SQUARE) {
            let (r1, c1) = ((r0 + SQUARE).min(rs.end), (c0 + SQUARE).min(cs.end));
            for r in r0..r1 {
                let line = &bytes[(r * cols + c0) * 2..(r * cols + c1) * 2];
                for (c, v) in (c0..).zip(line.chunks_exact(2)) {
                    let v = bf16(u16::from_le_bytes([v[0], v[1]]));
                    out[(c - cs.start) * stride + r - rs.start] = v;
                }
            }
        }
    }
}

impl PackedExperts for CheckpointExperts {
    fn size(&self) -> [usize; 2] {
        [self.hidden, self.ff]
    }

    fn layers(&self) -> usize {
        self.experts.len()
    }

    fn experts(&self) -> usize {
        self.experts.first().map_or(0, Vec::len)
    }

    fn fill(
        &self,
        matrix: ExpertMatrix,
        rows: Range<usize>,
        cols: Range<usize>,
        out: &mut [f32],
        stride: usize,
    ) {
        // The file's `[out, in]` transposed: its columns are the block's rows.
        let p = &self.experts[matrix.layer - self.first][matrix.expert][matrix.proj as usize];
        if let Some(scales) = &p.scales {
            return self
                .scaled(p, scales)
                .dequantize_transposed(rows, cols, out, stride);
        }
        let bytes = &self.maps[p.file][p.offset..][..p.rows * p.cols * 2];
        transposed_bf16(bytes, p.cols, [rows, cols], out, stride);
    }
}

impl ExpertBank {
    /// The experts of the first `cfg.mixer.layers` layers in `files`, every shape checked.
    pub fn open(files: &[PathBuf], cfg: &Qwen4Config) -> Result<Self, LoadError> {
        Self::open_layers(files, cfg, 0..cfg.mixer.layers, &|l| {
            format!("model.language_model.layers.{l}.")
        })
    }

    /// The experts of `layers`, layer `l`'s tensors named from `stem(l)` on.
    pub(crate) fn open_layers(
        files: &[PathBuf],
        cfg: &Qwen4Config,
        layers: Range<usize>,
        stem: &dyn Fn(usize) -> String,
    ) -> Result<Self, LoadError> {
        let (h, ff, e) = (cfg.mixer.hidden, cfg.expert_ff, cfg.experts);
        let stems: Vec<String> = layers.clone().map(stem).collect();
        let mut maps = Vec::new();
        let mut values: HashMap<String, (usize, usize, Vec<usize>, safetensors::Dtype)> =
            HashMap::new();
        let mut scales: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        for (fi, path) in files.iter().enumerate() {
            let map = MappedFile::open(path)?;
            for (name, t) in map.tensors()?.tensors() {
                if !name.contains(".mlp.experts.") || !stems.iter().any(|s| name.starts_with(s)) {
                    continue;
                }
                if let Some(stem) = name.strip_suffix("_scale_inv") {
                    let v = t
                        .data()
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    if t.dtype() == safetensors::Dtype::F32 {
                        scales.insert(stem.to_string(), (t.shape().to_vec(), v));
                    } else {
                        scales.insert(stem.to_string(), (vec![], vec![]));
                    }
                } else {
                    values.insert(
                        name.clone(),
                        (fi, map.offset(&t), t.shape().to_vec(), t.dtype()),
                    );
                }
            }
            maps.push(map);
        }
        let mut problems = Vec::new();
        let mut experts = Vec::with_capacity(stems.len());
        // A layer's two BF16 tensors, where the checkpoint has them so: each expert's three matrices.
        let joined = |stem: &str, problems: &mut Vec<String>| -> Option<Vec<[Packed; 3]>> {
            let parts = [("gate_up_proj", 2 * ff, h), ("down_proj", h, ff)];
            let named = parts.map(|(proj, ..)| format!("{stem}mlp.experts.{proj}"));
            if !named.iter().any(|name| values.contains_key(name)) {
                return None;
            }
            let found =
                named
                    .iter()
                    .zip(parts)
                    .map(|(name, (_, rows, cols))| match values.get(name) {
                        Some(&(file, offset, ref shape, safetensors::Dtype::BF16))
                            if shape == &[e, rows, cols] =>
                        {
                            Some((file, offset))
                        }
                        v => {
                            let v = v.map(|v| (&v.2, v.3));
                            problems
                                .push(format!("'{name}': {v:?}, not BF16 [{e}, {rows}, {cols}]"));
                            None
                        }
                    });
            let found: Vec<Option<(usize, usize)>> = found.collect();
            let [Some(gate_up), Some(down)] = found[..] else {
                return Some(Vec::new());
            };
            // Matrix `n` of `[rows, cols]` in a tensor of such, one after another.
            let at = |(file, offset): (usize, usize), n: usize, rows: usize, cols: usize| Packed {
                file,
                offset: offset + n * rows * cols * 2,
                rows,
                cols,
                scales: None,
            };
            let expert = |x| {
                [
                    at(gate_up, 2 * x, ff, h),
                    at(gate_up, 2 * x + 1, ff, h),
                    at(down, x, h, ff),
                ]
            };
            Some((0..e).map(expert).collect())
        };
        for stem in &stems {
            if let Some(row) = joined(stem, &mut problems) {
                experts.push(row);
                continue;
            }
            let mut row = Vec::with_capacity(e);
            for x in 0..e {
                let mut find = |proj: &str, rows: usize, cols: usize| {
                    let name = format!("{stem}mlp.experts.{x}.{proj}.weight");
                    let grid = vec![rows.div_ceil(BLOCK[0]), cols.div_ceil(BLOCK[1])];
                    match (values.get(&name), scales.get(&name)) {
                        (Some((file, offset, shape, dtype)), Some((sshape, s)))
                            if *dtype == safetensors::Dtype::F8_E4M3
                                && shape == &[rows, cols]
                                && sshape == &grid =>
                        {
                            Some(Packed {
                                file: *file,
                                offset: *offset,
                                rows,
                                cols,
                                scales: Some(s.clone()),
                            })
                        }
                        (v, s) => {
                            problems.push(format!(
                                "'{name}': {:?} with scales {:?}, not F8_E4M3 [{rows}, {cols}] with F32 {grid:?}",
                                v.map(|v| (&v.2, v.3)),
                                s.map(|s| &s.0)
                            ));
                            None
                        }
                    }
                };
                let gate = find("gate_proj", ff, h);
                let up = find("up_proj", ff, h);
                let down = find("down_proj", h, ff);
                if let (Some(g), Some(u), Some(d)) = (gate, up, down) {
                    row.push([g, u, d]);
                }
            }
            experts.push(row);
        }
        if !problems.is_empty() {
            problems.truncate(20);
            return Err(LoadError::Mismatch(problems));
        }
        let packed = CheckpointExperts {
            maps,
            first: layers.start,
            experts,
            hidden: h,
            ff,
        };
        // 12.6 MB an expert in F32: 3.2 GB, a token's 8 experts in each of 32 layers.
        Ok(Self::new(packed, 256))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_bank::assert_reads;
    use crate::quant::Format;

    /// A checkpoint of `layers` layers' FP8 experts (every byte value, or every `finite` one, scales
    /// with low bits set) written to a temporary file, and a bank over it.
    fn bank(
        hidden: usize,
        ff: usize,
        experts: usize,
        layers: usize,
        finite: bool,
    ) -> (ExpertBank, PathBuf) {
        let mut cfg = super::super::QWEN4_TOY;
        (
            cfg.mixer.hidden,
            cfg.expert_ff,
            cfg.experts,
            cfg.mixer.layers,
        ) = (hidden, ff, experts, layers);
        let mut tensors: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut k = 0u32;
        for l in 0..layers {
            for x in 0..experts {
                for (proj, rows, cols) in [
                    ("gate_proj", ff, hidden),
                    ("up_proj", ff, hidden),
                    ("down_proj", hidden, ff),
                ] {
                    let name =
                        format!("model.language_model.layers.{l}.mlp.experts.{x}.{proj}.weight");
                    let values = (0..rows * cols)
                        .map(|i| (i as u32 * 31 + k * 7 + i as u32 / 5) as u8)
                        .map(|b| if finite && b & 0x7f == 0x7f { b ^ 1 } else { b })
                        .collect();
                    let grid = [rows.div_ceil(BLOCK[0]), cols.div_ceil(BLOCK[1])];
                    let scales: Vec<u8> = (0..grid[0] * grid[1])
                        .flat_map(|i| {
                            f32::from_bits(0x3b80_0001 + (i as u32 + k) * 0x0001_3579).to_le_bytes()
                        })
                        .collect();
                    tensors.push((
                        name.clone(),
                        safetensors::Dtype::F8_E4M3,
                        vec![rows, cols],
                        values,
                    ));
                    tensors.push((
                        format!("{name}_scale_inv"),
                        safetensors::Dtype::F32,
                        grid.to_vec(),
                        scales,
                    ));
                    k += 1;
                }
            }
        }
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensors
            .iter()
            .map(|(n, d, s, b)| {
                (
                    n.clone(),
                    safetensors::tensor::TensorView::new(*d, s.clone(), b).unwrap(),
                )
            })
            .collect();
        let path = std::env::temp_dir().join(format!(
            "qwen4-experts-test-{}-{hidden}-{ff}-{layers}.safetensors",
            std::process::id()
        ));
        safetensors::serialize_to_file(views, None, &path).unwrap();
        (
            ExpertBank::open(std::slice::from_ref(&path), &cfg).unwrap(),
            path,
        )
    }

    /// Scales of another type, whose bytes are no whole number of F32s, are named as wrong.
    #[test]
    fn a_checkpoint_with_scales_of_another_type_is_refused() {
        let name = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv";
        let bytes = [1; 3];
        let scales = safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![3], &bytes);
        let path = std::env::temp_dir().join(format!(
            "qwen4-experts-test-{}-u8-scales.safetensors",
            std::process::id()
        ));
        safetensors::serialize_to_file([(name, scales.unwrap())], None, &path).unwrap();
        let opened = ExpertBank::open(std::slice::from_ref(&path), &super::super::QWEN4_TOY);
        let _ = std::fs::remove_file(path);
        assert!(matches!(opened.err(), Some(LoadError::Mismatch(_))));
    }

    /// A bank that rounds gives a layer's dense matrices of the experts it gives one at a time.
    #[test]
    fn a_rounding_banks_dense_layer_is_its_rounded_experts() {
        let (h, ff, e) = (300, 96, 4);
        let (bank, path) = bank(h, ff, e, 1, true);
        let rounded = bank.rounded(Format::Bfp4);
        let [gate, up, down] = rounded.dense(0, 0..e);
        for x in 0..e {
            let one = rounded.expert(0, x);
            for r in 0..h {
                let at = r * e * ff + x * ff;
                assert_eq!(
                    gate[at..][..ff],
                    one.gate[r * ff..][..ff],
                    "gate {x}, row {r}"
                );
                assert_eq!(up[at..][..ff], one.up[r * ff..][..ff], "up {x}, row {r}");
            }
            assert_eq!(down[x * ff * h..][..ff * h], one.down[..], "down {x}");
        }
        assert_ne!(gate, bank.dense(0, 0..e)[0], "control: the format rounds");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn the_fused_dense_layer_is_the_per_expert_one_bit_for_bit() {
        // Ragged blocks both ways (hidden 300 = 2 blocks + 44, ff 96), two layers of 4 experts.
        let (bank, path) = bank(300, 96, 4, 2, false);
        // Each expert dequantised whole, then transposed.
        let by_expert = |matrix: ExpertMatrix| {
            let held = bank.packed();
            let p = &held.experts[matrix.layer][matrix.expert][matrix.proj as usize];
            let packed = held.scaled(p, p.scales.as_deref().expect("an FP8 expert"));
            let (w, [rows, cols]) = (packed.dequantized(), packed.size);
            (0..w.len())
                .map(|i| w[i % rows * cols + i / rows])
                .collect()
        };
        for layer in 0..2 {
            for range in [0..4, 1..3] {
                assert_reads(&bank, layer, range, &by_expert);
            }
        }
        drop(bank);
        let _ = std::fs::remove_file(path);
    }

    /// A BF16 checkpoint's two tensors a layer give each expert's own slice of them, transposed: an
    /// expert's gate the first half of its rows in `gate_up_proj`, its up the second. Of another shape
    /// they are refused by name.
    #[test]
    fn a_bf16_checkpoints_joined_tensors_are_its_experts() {
        let (h, ff, e, layers) = (300, 96, 4, 2);
        let mut cfg = super::super::QWEN4_TOY;
        (
            cfg.mixer.hidden,
            cfg.expert_ff,
            cfg.experts,
            cfg.mixer.layers,
        ) = (h, ff, e, layers);
        let value = |layer: usize, down: bool, i: usize| {
            let k = (i as u32).wrapping_mul(2_654_435) ^ (layer as u32 * 77 + u32::from(down) * 31);
            // Any finite BF16: not every exponent bit set.
            (k >> 7) as u16 & 0xbfff
        };
        let written = |ff: usize, name: &str| {
            let tensors: Vec<(String, Vec<usize>, Vec<u8>)> = (0..layers)
                .flat_map(|l| [(l, false), (l, true)])
                .map(|(l, down)| {
                    let (proj, shape) = match down {
                        true => ("down_proj", vec![e, h, ff]),
                        false => ("gate_up_proj", vec![e, 2 * ff, h]),
                    };
                    let n = shape.iter().product();
                    let bytes = (0..n).flat_map(|i| value(l, down, i).to_le_bytes());
                    let name = format!("model.language_model.layers.{l}.mlp.experts.{proj}");
                    (name, shape, bytes.collect())
                })
                .collect();
            let views = tensors.iter().map(|(n, s, b)| {
                let bf16 = safetensors::Dtype::BF16;
                let view = safetensors::tensor::TensorView::new(bf16, s.clone(), b);
                (n.clone(), view.unwrap())
            });
            let path =
                std::env::temp_dir().join(format!("qwen4-experts-{}-{name}", std::process::id()));
            safetensors::serialize_to_file(views, None, &path).unwrap();
            path
        };
        let path = written(ff, "bf16.safetensors");
        let bank = ExpertBank::open(std::slice::from_ref(&path), &cfg).unwrap();
        let by_expert = |m: ExpertMatrix| {
            let down = m.proj == crate::expert_bank::ExpertProj::Down;
            let (rows, cols) = if down { (h, ff) } else { (ff, h) };
            let first = match down {
                true => m.expert * rows * cols,
                false => (2 * m.expert + m.proj as usize) * rows * cols,
            };
            let at = |i: usize| bf16(value(m.layer, down, first + i));
            (0..rows * cols)
                .map(|i| at(i % rows * cols + i / rows))
                .collect()
        };
        for layer in 0..layers {
            for range in [0..e, 1..3] {
                assert_reads(&bank, layer, range, &by_expert);
            }
        }
        drop(bank);
        let _ = std::fs::remove_file(path);
        let path = written(ff + 2, "bf16-wrong.safetensors");
        let Some(LoadError::Mismatch(why)) =
            ExpertBank::open(std::slice::from_ref(&path), &cfg).err()
        else {
            panic!("tensors of another shape taken")
        };
        assert!(why[0].contains("gate_up_proj"), "{why:?}");
        let _ = std::fs::remove_file(path);
    }
}
