//! [`Qwen35`] loaded one layer at a time, and from a cache of its packed weights
//! ([`crate::weight_cache`]): for a model whose checkpoint does not fit the card, or the host, in F32.

use std::collections::HashMap;
use std::time::Instant;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::tensor::{DType, Tensor, TensorData};
use burn_tt::Tt;

use super::config::Qwen35Config;
use super::layer::Layer;
use super::mtp::Mtp;
use super::Qwen35;
use crate::host_embed::HostEmbedding;
use crate::load::{load_safetensors_shards, Layout, LoadError, Loaded};
use crate::nn::ToF32;
use crate::progress::{CacheStage, Progress};
use crate::weight_cache::{Identity, Reader, Record, Writer};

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

impl Qwen35<Tt> {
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
        let (mut model, loaded) = through_cache(
            (cache, &identity(config, paths, options, plan)?),
            device,
            &crate::progress::report,
            || Self::shell(config, paths, options, device),
            || Self::streamed_with_plan(config, paths, numerics, options, plan, device),
        )?;
        model.numerics = Some(numerics);
        model.stream = Some(DType::F32);
        model.set_kv(numerics, options);
        model.set_operand(numerics, options);
        model.identify(paths, plan);
        Ok((model, loaded))
    }

    /// Have the checkpoint's multi-token-prediction layer ([`Mtp`], `mtp.*` of `paths`) guess `guesses`
    /// tokens a round for this model, its weights in `plan`'s formats (names under `mtp.`) and, with
    /// `cache`, through a file of its packed tiles beside the model's ([`guesser_cache`]).
    pub fn guess_with(
        &mut self,
        paths: &[std::path::PathBuf],
        options: crate::quant::WeightOptions,
        plan: &crate::quant::Plan,
        cache: Option<&std::path::Path>,
        guesses: usize,
    ) -> Result<Loaded, LoadError> {
        let (cfg, device) = (self.config, self.device());
        let pack = || {
            let (mtp, loaded) = Mtp::from_shards(&cfg, paths, &device)?;
            let mtp = crate::quant::apply_at(mtp, "mtp", plan, &crate::quant::Nearest);
            Ok((mtp, loaded))
        };
        let (mtp, loaded) = match cache {
            None => pack()?,
            Some(cache) => {
                let mut of = identity(&cfg, paths, options, plan)?;
                of.layout = format!("mtp {}", of.layout);
                through_cache(
                    (&guesser_cache(cache), &of),
                    &device,
                    &|_| {},
                    || Ok(Mtp::prepared_shell(&cfg, &device)),
                    pack,
                )?
            }
        };
        self.set_guesser(mtp, guesses);
        Ok(loaded)
    }

    /// The prepared model with no matrix made: what the cache fills.
    fn shell(
        config: &Qwen35Config,
        paths: &[std::path::PathBuf],
        options: crate::quant::WeightOptions,
        device: &burn_tt::TtDevice,
    ) -> Result<Self, LoadError> {
        let mut model = Self::without_layers(config, device);
        model.layers = (0..config.layers)
            .map(|i| Layer::prepared_shell(config, i, device))
            .collect();
        model.norm.shift();
        match options.host_embedding {
            true => model.with_host_embedding(HostEmbedding::from_shards(paths, &is_embed_table)?),
            false => Ok(model),
        }
    }
}

/// The file of the guesser's packed tiles beside the model's at `cache` ([`Qwen35::guess_with`]).
pub fn guesser_cache(cache: &std::path::Path) -> std::path::PathBuf {
    cache.with_extension("mtp")
}

/// What a cache of a model's tiles is of.
fn identity(
    config: &Qwen35Config,
    paths: &[std::path::PathBuf],
    options: crate::quant::WeightOptions,
    plan: &crate::quant::Plan,
) -> Result<Identity, LoadError> {
    Ok(Identity {
        model: crate::weight_cache::model_identity(paths).map_err(LoadError::Store)?,
        plan: plan.cache_key(),
        layout: architecture(config, options, plan),
    })
}

/// A module from the file of its packed tiles at `cache`, if that is `identity`'s: `shell`'s parameters,
/// each then the file's of its name. Anything else is made by `pack` and written there for the next start.
/// `tell` hears how far it is.
fn through_cache<M: Module<Tt>>(
    (cache, identity): (&std::path::Path, &Identity),
    device: &burn_tt::TtDevice,
    tell: &dyn Fn(Progress),
    shell: impl FnOnce() -> Result<M, LoadError>,
    pack: impl FnOnce() -> Result<(M, Loaded), LoadError>,
) -> Result<(M, Loaded), LoadError> {
    let started = Instant::now();
    let secs = |since: Instant| since.elapsed().as_secs_f64();
    let miss = |why: String| {
        tell(Progress::Cache {
            stage: CacheStage::Miss(why),
            done: 0,
            total: 0,
            records: 0,
            secs: 0.0,
        });
    };
    match Reader::open(cache, identity).map_err(LoadError::Store)? {
        Some(reader) => {
            let read = records(reader, device, tell);
            match read.and_then(|kept| filled(shell().map_err(CacheLoad::Fail)?, kept)) {
                Ok((module, applied)) => {
                    let (at, secs) = (cache.display(), secs(started));
                    eprintln!("weight cache: hit {at} in {secs:.1} s");
                    let ignored = Vec::new();
                    return Ok((module, Loaded { applied, ignored }));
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
    let (module, loaded) = pack()?;
    let started = Instant::now();
    let mut writer = Writer::create(cache, identity).map_err(LoadError::Store)?;
    let records = write_cache(&module, &mut writer, tell)?;
    writer.finish().map_err(LoadError::Store)?;
    let bytes = std::fs::metadata(cache).map_or(0, |m| m.len());
    tell(Progress::Cache {
        stage: CacheStage::Done { wrote: true },
        done: bytes,
        total: bytes,
        records,
        secs: secs(started),
    });
    eprintln!(
        "weight cache: wrote {} ({:.1} GB) in {:.1} s",
        cache.display(),
        bytes as f64 / 1e9,
        secs(started)
    );
    Ok((module, loaded))
}

/// Every record of `reader` by its name, the matrices on the card.
fn records(
    mut reader: Reader,
    device: &burn_tt::TtDevice,
    tell: &dyn Fn(Progress),
) -> Result<HashMap<String, Cached>, CacheLoad> {
    let started = Instant::now();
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
            tell(Progress::Cache {
                stage: CacheStage::Read,
                done,
                total,
                records: n,
                secs: started.elapsed().as_secs_f64(),
            });
        }
        Ok(())
    })?;
    tell(Progress::Cache {
        stage: CacheStage::Done { wrote: false },
        done: 0,
        total: 0,
        records: n,
        secs: started.elapsed().as_secs_f64(),
    });
    Ok(kept)
}

/// `module` with each parameter `kept`'s of its name, and how many they are.
fn filled<M: Module<Tt>>(
    module: M,
    kept: HashMap<String, Cached>,
) -> Result<(M, usize), CacheLoad> {
    let n = kept.len();
    let mut fill = Fill {
        kept,
        path: Vec::new(),
        problems: Vec::new(),
    };
    let module = module.map(&mut fill);
    let mut problems = fill.problems;
    problems.extend(fill.kept.into_keys().map(|n| format!("{n}: unused")));
    match problems.is_empty() {
        true => Ok((module, n)),
        false => Err(CacheLoad::Corrupt(format!(
            "made for another build of the model: {}",
            problems.join(", ")
        ))),
    }
}

/// Every parameter of `module` into `writer`; the number of records.
fn write_cache<M: Module<Tt>>(
    module: &M,
    writer: &mut Writer,
    tell: &dyn Fn(Progress),
) -> Result<usize, LoadError> {
    let mut visitor = CacheWriter {
        writer,
        tell,
        error: None,
        path: Vec::new(),
        records: 0,
        started: Instant::now(),
    };
    module.visit(&mut visitor);
    let records = visitor.records;
    visitor.error.map_or(Ok(records), Err)
}

/// A record as the model takes it: a matrix on the card already, or a parameter's values.
enum Cached {
    Matrix(Tensor<Tt, 2>),
    Values {
        dtype: DType,
        dims: Vec<usize>,
        values: Vec<f32>,
    },
}

impl Cached {
    fn of(record: Record, device: &burn_tt::TtDevice) -> Result<Self, CacheLoad> {
        match record {
            Record::Image { .. } => {
                let tiles = record.into_tiles().map_err(CacheLoad::Corrupt)?;
                Ok(Cached::Matrix(burn_tt::storage::tensor_from_bfp_tiles(
                    device, tiles,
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

impl ModuleMapper<Tt> for Fill {
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<Tt, D>>) -> Param<Tensor<Tt, D>> {
        let name = self.path.join(".");
        // The parameter's device without making it: a matrix not made yet stays so.
        let device = param.lazy_device();
        let tensor = match self.kept.remove(&name) {
            Some(Cached::Matrix(t)) => {
                let any: Box<dyn std::any::Any> = Box::new(t);
                any.downcast::<Tensor<Tt, D>>().ok().map(|t| *t)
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
    tell: &'a dyn Fn(Progress),
    error: Option<LoadError>,
    path: Vec<String>,
    records: usize,
    started: Instant,
}

impl ModuleVisitor<Tt> for CacheWriter<'_> {
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_string());
    }
    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<Tt, D>>) {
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
            Ok(Some(tiles)) => Record::of_tiles(name, tiles),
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
        (self.tell)(Progress::Cache {
            stage: CacheStage::Write,
            done: self.writer.written(),
            total: 0,
            records: self.records,
            secs: self.started.elapsed().as_secs_f64(),
        });
    }
}
