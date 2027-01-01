//! [`Qwen35`] loaded one layer at a time, and from a cache of its packed weights
//! ([`crate::weight_cache`]): for a model whose checkpoint does not fit the card, or the host, in F32.

use std::collections::HashMap;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::tensor::{DType, Tensor, TensorData};
use burn_tt::storage::{BfpFormat, BfpTiles};

use super::config::Qwen35Config;
use super::layer::Layer;
use super::Qwen35;
use crate::host_embed::HostEmbedding;
use crate::load::{load_safetensors_shards, Layout, LoadError, Loaded};
use crate::nn::ToF32;
use crate::weight_cache::{Record, Writer};

/// Whether a checkpoint name is the text model's embedding table.
pub fn is_embed_table(name: &str) -> bool {
    name.trim_start_matches("model.")
        .trim_start_matches("language_model.")
        == "embed_tokens.weight"
}

impl<B: burn_tt::storage::StorageBackend> Qwen35<B> {
    /// What [`Self::streamed`] loaded, for the model's trace snapshots.
    fn identify(&mut self, paths: &[std::path::PathBuf], plan: &crate::quant::Plan) {
        self.files = burn_tt::snapshot::files(paths).unwrap_or_default();
        self.setup = format!("host {} plan {:?}", self.host.is_some(), plan.cache_key());
    }

    /// [`Qwen35::pretrained`] in F32, then [`Qwen35::prepared`] and [`Qwen35::for_inference`]
    /// under `numerics` and `options`, done **one layer at a time**: a layer is read, widened,
    /// prepared and stored in its format before the next is read. The whole-model path holds every
    /// layer in F32 at once (a 27B checkpoint is 54 GB already in BF16), this one holds one beside
    /// the stored layers; the result is the same, bit for bit (`streamed_load`). `paths` are the
    /// checkpoint's shards, anywhere on disk.
    pub fn streamed(
        config: &Qwen35Config,
        paths: &[std::path::PathBuf],
        numerics: burn_tt::Numerics,
        options: crate::quant::WeightOptions,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let plan = crate::quant::Plan::for_numerics(numerics, options);
        Self::streamed_with_plan(config, paths, numerics, options, &plan, device)
    }

    /// [`Qwen35::streamed`] with the weight formats of `plan` in place of the contract's, e.g. a
    /// per-layer plan (`layers.0.` rules) that keeps the most sensitive layers wider.
    pub fn streamed_with_plan(
        config: &Qwen35Config,
        paths: &[std::path::PathBuf],
        numerics: burn_tt::Numerics,
        options: crate::quant::WeightOptions,
        plan: &crate::quant::Plan,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let cfg = *config;
        let mut model = Self::new(config, device);
        let layers = std::mem::take(&mut model.layers);
        let host = options.host_embedding;
        if host {
            // Before the first pass, so the device table is never loaded.
            model =
                model.with_host_embedding(HostEmbedding::from_shards(paths, &is_embed_table)?)?;
        }

        // First the embedding table, the final norm and the head; the decoder layers, the vision
        // tower and the MTP head are skipped here.
        let top = load_safetensors_shards(
            &mut model,
            paths,
            &Layout {
                // With the table on the host the module has no `embed_tokens`, so the file's is
                // left unused and listed as ignored.
                remaps: &[(r"^(model\.)?language_model\.", "")],
                pytorch: true,
                ignore: &|name| {
                    name.contains("layers.")
                        || name.contains("visual.")
                        || name.starts_with("mtp.")
                        || (host && is_embed_table(name))
                },
            },
        )?;
        let mut model = model.map(&mut ToF32);
        model.norm.shift();
        let mut model = crate::quant::apply(model, plan, &crate::quant::Nearest);
        let mut applied = top.applied;

        // Then each layer as a module of its own: its prefix is cut so its tensors reach the
        // layer's paths, and everything else in the files is ignored. The renames match the full
        // name, so they run before the cut.
        const ROOTS: [&str; 5] = [
            "input_layernorm.",
            "post_attention_layernorm.",
            "linear_attn.",
            "self_attn.",
            "mlp.",
        ];
        use std::time::Instant;
        // Each layer from the shards that hold it (one or two of a large checkpoint's), not all.
        let shards = crate::load::ShardNames::read(paths)?;
        let own = |i: usize, n: &str| {
            n.trim_start_matches("model.")
                .trim_start_matches("language_model.")
                .starts_with(&format!("layers.{i}."))
        };
        let read = |i: usize, mut layer: Layer<B>| -> Result<(Layer<B>, usize), LoadError> {
            let prefix = format!(r"^(model\.)?language_model\.layers\.{i}\.");
            let layer_paths = shards.holding(|n| own(i, n));
            let applied = load_safetensors_shards(
                &mut layer,
                &layer_paths,
                &Layout {
                    remaps: &[
                        (r"\.linear_attn\.A_log$", ".linear_attn.a_log"),
                        (r"\.linear_attn\.conv1d\.weight$", ".linear_attn.conv1d"),
                        (prefix.as_str(), ""),
                    ],
                    pytorch: true,
                    ignore: &|name| !ROOTS.iter().any(|r| name.starts_with(r)),
                },
            )?
            .applied;
            Ok((layer, applied))
        };
        // Reading the next layer overlaps preparing and quantizing this one: a reader thread
        // stays one layer ahead (the channel holds one), so the host holds at most two layers in
        // F32 at a time. The layers arrive in order; the first error ends both sides.
        let mut last = Instant::now();
        std::thread::scope(|scope| -> Result<(), LoadError> {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            let read = &read;
            scope.spawn(move || {
                for (i, layer) in layers.into_iter().enumerate() {
                    let out = read(i, layer);
                    let failed = out.is_err();
                    if tx.send((i, out)).is_err() || failed {
                        break;
                    }
                }
            });
            for (i, out) in rx {
                let (layer, n) = out?;
                applied += n;
                let mut layer = layer.map(&mut ToF32);
                layer.prepare(&cfg);
                // The plan sees the whole model's names (`layers.{i}.…`), as in `for_inference`.
                let at = format!("layers.{i}");
                let layer = crate::quant::apply_at(layer, &at, plan, &crate::quant::Nearest);
                model.layers.push(layer);
                // The time since the last layer was done: with the overlap, what a layer costs.
                crate::progress::report(crate::progress::Progress::Layer {
                    done: i + 1,
                    total: cfg.layers,
                    name: format!("layers.{i}"),
                    kind: if cfg.is_full(i) {
                        "Attention"
                    } else {
                        "DeltaNet"
                    },
                    bytes: shards.bytes(|n| own(i, n)),
                    secs: last.elapsed().as_secs_f64(),
                });
                last = Instant::now();
            }
            Ok(())
        })?;
        if model.layers.len() != cfg.layers {
            return Err(LoadError::Store(format!(
                "the reader stopped after {} of {} layers",
                model.layers.len(),
                cfg.layers
            )));
        }

        // As `for_inference` sets them for a model loaded in F32.
        model.numerics = Some(numerics);
        model.stream = Some(DType::F32);
        model.set_kv(numerics, options);
        model.set_operand(numerics, options);
        model.identify(paths, plan);
        // The first pass lists the layers it skipped; those the layer passes loaded are not ignored.
        let loaded_later = |name: &str| {
            let name = name
                .trim_start_matches("model.")
                .trim_start_matches("language_model.");
            name.strip_prefix("layers.")
                .and_then(|rest| rest.split('.').next()?.parse::<usize>().ok())
                .is_some_and(|i| i < cfg.layers)
        };
        let ignored = top
            .ignored
            .into_iter()
            .filter(|n| !loaded_later(n))
            .collect();
        Ok((model, Loaded { applied, ignored }))
    }
}

impl Qwen35<burn_tt::Tt> {
    /// [`Qwen35::streamed`] with a cache of its packed tiles at `cache`. A file whose checksum matches
    /// this checkpoint, plan and architecture is uploaded unchanged. Anything else is packed on
    /// the card and written there for the next start.
    pub fn streamed_cached(
        config: &Qwen35Config,
        paths: &[std::path::PathBuf],
        numerics: burn_tt::Numerics,
        options: crate::quant::WeightOptions,
        cache: &std::path::Path,
        device: &burn_tt::TtDevice,
    ) -> Result<(Self, Loaded), LoadError> {
        let plan = crate::quant::Plan::for_numerics(numerics, options);
        Self::streamed_cached_with_plan(config, paths, numerics, options, &plan, cache, device)
    }

    /// [`Qwen35::streamed_cached`] with the weight formats of `plan` (as
    /// [`Qwen35::streamed_with_plan`]): the cache's header covers the plan's key, its name first
    /// when it has one, so a cache made under another plan is a miss and is rebuilt.
    pub fn streamed_cached_with_plan(
        config: &Qwen35Config,
        paths: &[std::path::PathBuf],
        numerics: burn_tt::Numerics,
        options: crate::quant::WeightOptions,
        plan: &crate::quant::Plan,
        cache: &std::path::Path,
        device: &burn_tt::TtDevice,
    ) -> Result<(Self, Loaded), LoadError> {
        let identity = crate::weight_cache::Identity {
            model: crate::weight_cache::model_identity(paths).map_err(LoadError::Store)?,
            plan: plan.cache_key(),
            layout: architecture(config, options, plan),
        };
        use crate::progress::{report, CacheStage, Progress};
        let started = std::time::Instant::now();
        let miss = |why: String| {
            report(Progress::Cache {
                stage: CacheStage::Miss(why),
                done: 0,
                total: 0,
                records: 0,
                secs: 0.0,
            });
        };
        match crate::weight_cache::Reader::open(cache, &identity).map_err(LoadError::Store)? {
            Some(reader) => {
                match Self::from_cache(config, paths, numerics, options, plan, reader, device) {
                    Ok(loaded) => {
                        eprintln!(
                            "weight cache: hit {} in {:.1} s",
                            cache.display(),
                            started.elapsed().as_secs_f64()
                        );
                        return Ok(loaded);
                    }
                    Err(CacheLoad::Corrupt(why)) => {
                        eprintln!("weight cache: {why}; packing again");
                        miss(why);
                        let _ = std::fs::remove_file(cache);
                    }
                    Err(CacheLoad::Fail(e)) => return Err(e),
                }
            }
            None if cache.exists() => {
                miss("made for another checkpoint, plan or format version".into());
            }
            None => miss("no file yet".into()),
        }
        let (model, loaded) =
            Self::streamed_with_plan(config, paths, numerics, options, plan, device)?;
        let started = std::time::Instant::now();
        let mut writer =
            crate::weight_cache::Writer::create(cache, &identity).map_err(LoadError::Store)?;
        let records = model.write_cache(&mut writer)?;
        writer.finish().map_err(LoadError::Store)?;
        let bytes = std::fs::metadata(cache).map_or(0, |m| m.len());
        report(Progress::Cache {
            stage: CacheStage::Done { wrote: true },
            done: bytes,
            total: bytes,
            records,
            secs: started.elapsed().as_secs_f64(),
        });
        eprintln!(
            "weight cache: wrote {} ({:.1} GB) in {:.1} s",
            cache.display(),
            bytes as f64 / 1e9,
            started.elapsed().as_secs_f64()
        );
        Ok((model, loaded))
    }

    fn from_cache(
        config: &Qwen35Config,
        paths: &[std::path::PathBuf],
        numerics: burn_tt::Numerics,
        options: crate::quant::WeightOptions,
        plan: &crate::quant::Plan,
        mut reader: crate::weight_cache::Reader,
        device: &burn_tt::TtDevice,
    ) -> Result<(Self, Loaded), CacheLoad> {
        use crate::progress::{report, CacheStage, Progress};
        let started = std::time::Instant::now();
        let mut kept = HashMap::<String, Cached>::new();
        let mut n = 0;
        // A reader thread reads and hashes record i+1 while record i is uploaded. Two records
        // in flight bound the memory to the two largest matrices plus the one being uploaded.
        std::thread::scope(|scope| -> Result<(), CacheLoad> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(Record, u64, u64), String>>(2);
            scope.spawn(move || loop {
                let next = reader.next_record();
                let (done, total) = reader.progress();
                let item = match next {
                    Ok(Some(r)) => Ok((r, done, total)),
                    Ok(None) => break,
                    Err(e) => Err(e),
                };
                let failed = item.is_err();
                if tx.send(item).is_err() || failed {
                    break;
                }
            });
            for item in rx {
                let (record, done, total) = item.map_err(CacheLoad::Corrupt)?;
                n += 1;
                let name = record.name().to_string();
                kept.insert(name, Cached::of(record, device)?);
                report(Progress::Cache {
                    stage: CacheStage::Read,
                    done,
                    total,
                    records: n,
                    secs: started.elapsed().as_secs_f64(),
                });
            }
            Ok(())
        })?;
        report(Progress::Cache {
            stage: CacheStage::Done { wrote: false },
            done: 0,
            total: 0,
            records: n,
            secs: started.elapsed().as_secs_f64(),
        });
        // The prepared model with no matrix made, each parameter then the cache's of its name.
        let mut model = Self::without_layers(config, device);
        model.layers = (0..config.layers)
            .map(|i| Layer::prepared_shell(config, i, device))
            .collect();
        model.norm.shift();
        if options.host_embedding {
            let table = HostEmbedding::from_shards(paths, &is_embed_table);
            model = table
                .and_then(|table| model.with_host_embedding(table))
                .map_err(CacheLoad::Fail)?;
        }
        let mut fill = Fill {
            kept,
            path: Vec::new(),
            problems: Vec::new(),
        };
        let mut model = model.map(&mut fill);
        let mut problems = fill.problems;
        problems.extend(fill.kept.into_keys().map(|n| format!("{n}: unused")));
        if !problems.is_empty() {
            return Err(CacheLoad::Corrupt(format!(
                "made for another build of the model: {}",
                problems.join(", ")
            )));
        }
        model.numerics = Some(numerics);
        model.stream = Some(DType::F32);
        model.set_kv(numerics, options);
        model.set_operand(numerics, options);
        model.identify(paths, plan);
        let ignored = Vec::new();
        Ok((
            model,
            Loaded {
                applied: n,
                ignored,
            },
        ))
    }

    /// Every parameter into `writer`; the number of records.
    fn write_cache(&self, writer: &mut Writer) -> Result<usize, LoadError> {
        let mut visitor = CacheWriter {
            writer,
            error: None,
            path: Vec::new(),
            records: 0,
            started: std::time::Instant::now(),
        };
        self.visit(&mut visitor);
        let records = visitor.records;
        visitor.error.map_or(Ok(records), Err)
    }
}

/// A block format as a record names it: its mantissa's width, 8, 4 or 2.
fn width(format: BfpFormat) -> u8 {
    match format {
        BfpFormat::Bfp8 => 8,
        BfpFormat::Bfp4 => 4,
        BfpFormat::Bfp2 => 2,
    }
}

/// A record as the model takes it: a matrix on the card already, or a parameter's values.
enum Cached {
    Matrix(Tensor<burn_tt::Tt, 2>),
    Values {
        dtype: DType,
        dims: Vec<usize>,
        values: Vec<f32>,
    },
}

impl Cached {
    fn of(record: Record, device: &burn_tt::TtDevice) -> Result<Self, CacheLoad> {
        match record {
            Record::Image {
                name,
                format,
                rows,
                cols,
                slot_bytes,
                tiles,
            } => {
                let format = [BfpFormat::Bfp8, BfpFormat::Bfp4, BfpFormat::Bfp2]
                    .into_iter()
                    .find(|&f| width(f) == format && f.slot_bytes() == u64::from(slot_bytes))
                    .ok_or_else(|| {
                        CacheLoad::Corrupt(format!(
                            "{name}: BFP{format} in {slot_bytes}-byte slots"
                        ))
                    })?;
                let image = BfpTiles {
                    rows: rows as usize,
                    cols: cols as usize,
                    format,
                    tiles,
                };
                Ok(Cached::Matrix(burn_tt::storage::tensor_from_bfp_tiles(
                    device, image,
                )))
            }
            Record::Values {
                name,
                dtype,
                dims,
                values,
            } => Ok(Cached::Values {
                dtype: match dtype {
                    0 => DType::F32,
                    1 => DType::BF16,
                    2 => DType::F16,
                    _ => return Err(CacheLoad::Corrupt(format!("{name}: dtype {dtype}"))),
                },
                dims: dims.into_iter().map(|d| d as usize).collect(),
                values,
            }),
        }
    }
}

/// Puts each parameter's cached values in its place, by its module path.
struct Fill {
    kept: HashMap<String, Cached>,
    path: Vec<String>,
    problems: Vec<String>,
}

impl ModuleMapper<burn_tt::Tt> for Fill {
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(
        &mut self,
        param: Param<Tensor<burn_tt::Tt, D>>,
    ) -> Param<Tensor<burn_tt::Tt, D>> {
        let name = self.path.join(".");
        // The parameter's device without making it: a matrix not made yet stays so.
        let device = param.lazy_device();
        let tensor = match self.kept.remove(&name) {
            Some(Cached::Matrix(t)) => {
                let any: Box<dyn std::any::Any> = Box::new(t);
                any.downcast::<Tensor<burn_tt::Tt, D>>().ok().map(|t| *t)
            }
            Some(Cached::Values {
                dtype,
                dims,
                values,
            }) if dims.len() == D => {
                let t = Tensor::<burn_tt::Tt, D>::from_data(TensorData::new(values, dims), &device);
                Some(match dtype {
                    DType::F32 => t,
                    dtype => t.cast(dtype),
                })
            }
            _ => None,
        };
        match tensor {
            Some(t) => Param::initialized(param.id, t),
            None => {
                self.problems.push(format!("{name}: missing"));
                param
            }
        }
    }
}

/// The architecture a cache's tiles are of.
fn architecture(
    config: &Qwen35Config,
    options: crate::quant::WeightOptions,
    plan: &crate::quant::Plan,
) -> String {
    use crate::quant::Format;
    let mut formats = plan.rules().iter().map(|(_, format)| *format);
    let narrow = formats.any(|f| matches!(f, Format::Bfp4 | Format::Bfp2));
    format!(
        "{config:?} host={} mlp4={}{}",
        options.host_embedding,
        options.mlp_bfp4,
        // How a weight for BFP4 or BFP2 is rounded ([`crate::quant::Nearest`]).
        if narrow { " nearest" } else { "" }
    )
}

enum CacheLoad {
    /// The file does not hash, or is not this model's. The caller packs again.
    Corrupt(String),
    Fail(LoadError),
}

struct CacheWriter<'a> {
    writer: &'a mut Writer,
    error: Option<LoadError>,
    path: Vec<String>,
    records: usize,
    started: std::time::Instant,
}

impl ModuleVisitor<burn_tt::Tt> for CacheWriter<'_> {
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_string());
    }
    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<burn_tt::Tt, D>>) {
        if self.error.is_some() {
            return;
        }
        let name = self.path.join(".");
        let tensor = param.val();
        let record = match burn_tt::storage::bfp_tiles(&tensor) {
            Err(e) => {
                self.error = Some(LoadError::Store(format!("{name}: {e}")));
                return;
            }
            Ok(Some(image)) => Record::Image {
                name,
                format: width(image.format),
                rows: image.rows as u32,
                cols: image.cols as u32,
                slot_bytes: image.format.slot_bytes() as u32,
                tiles: image.tiles,
            },
            Ok(None) => {
                let dtype = match tensor.dtype() {
                    DType::F32 => 0,
                    DType::BF16 => 1,
                    DType::F16 => 2,
                    other => {
                        self.error = Some(LoadError::Store(format!(
                            "{name}: {other:?} is not a cached dtype"
                        )));
                        return;
                    }
                };
                let dims = tensor.dims().into_iter().map(|d| d as u32).collect();
                let values = tensor
                    .into_data()
                    .convert::<f32>()
                    .into_vec::<f32>()
                    .expect("a float parameter");
                Record::Values {
                    name,
                    dtype,
                    dims,
                    values,
                }
            }
        };
        if let Err(e) = self.writer.push(&record) {
            self.error = Some(LoadError::Store(e));
            return;
        }
        self.records += 1;
        crate::progress::report(crate::progress::Progress::Cache {
            stage: crate::progress::CacheStage::Write,
            done: self.writer.written(),
            total: 0,
            records: self.records,
            secs: self.started.elapsed().as_secs_f64(),
        });
    }
}
