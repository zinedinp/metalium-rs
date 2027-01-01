//! The routed experts as an earlier load packed them: [`KeptExperts`], a file of their tiles beside the
//! checkpoint ([`crate::weight_cache`]), read in place of the checkpoint's four times as many bytes.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver};
use std::time::Instant;

use burn::module::Param;
use burn::tensor::backend::Backend;
use burn::tensor::Tensor;
use burn_tt::{Tt, TtDevice, Zeros};

use super::Qwen4Config;
use crate::load::LoadError;
use crate::moe::DenseExperts;
use crate::progress::{report, CacheStage, Progress};
use crate::quant::Format;
use crate::weight_cache::{model_identity, Identity, Reader, Record, Writer};

/// Packs a layer's experts from the checkpoint onto the card.
pub type Pack<'a, B> = &'a dyn Fn() -> Result<DenseExperts<B>, LoadError>;

/// Where a load takes each layer's routed experts from.
pub trait ExpertStore<B: Backend> {
    /// The experts of the layer `name`, by `pack` unless they are at hand. Layers are asked for in the
    /// same order by every load of a model.
    fn layer(&mut self, name: &str, pack: Pack<'_, B>) -> Result<DenseExperts<B>, LoadError>;
}

/// The checkpoint alone: every load packs them.
pub struct FromCheckpoint;

impl<B: Backend> ExpertStore<B> for FromCheckpoint {
    fn layer(&mut self, _name: &str, pack: Pack<'_, B>) -> Result<DenseExperts<B>, LoadError> {
        pack()
    }
}

/// A file of packed experts. The first load writes it, every later one of the same checkpoint and
/// format uploads it as it is.
pub struct KeptExperts {
    path: PathBuf,
    device: TtDevice,
    at: At,
    began: Instant,
    records: usize,
}

enum At {
    /// Records as a thread reads and checks them, and the file's bytes read and in all.
    Read(Receiver<Result<(Record, u64, u64), String>>),
    /// Into a file beside [`KeptExperts::path`], which takes its place once it is whole.
    Write(Box<Writer>),
    Off,
}

fn store(e: String) -> LoadError {
    LoadError::Store(e)
}

impl KeptExperts {
    /// The file at `path` for the checkpoint in `paths`, its experts in `format` laid out with `zeros`.
    pub fn open(
        path: &Path,
        config: &Qwen4Config,
        paths: &[PathBuf],
        (format, zeros): (Format, Zeros),
        device: &TtDevice,
    ) -> Result<Self, LoadError> {
        // By the files themselves: a link to the checkpoint's folder, or another working folder, is the same one.
        let paths: Vec<PathBuf> = paths
            .iter()
            .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
            .collect();
        let identity = Identity {
            model: model_identity(&paths).map_err(store)?,
            plan: format!("plan experts-{}\nexperts {format:?} nearest", tag(format)),
            layout: format!("{config:?} {zeros:?}"),
        };
        let began = Instant::now();
        let at = match Reader::open(path, &identity).map_err(store)? {
            Some(mut reader) => {
                // One record waits while another is uploaded.
                let (tx, rx) = sync_channel(1);
                std::thread::spawn(move || {
                    while let Some(next) = reader.next_record().transpose() {
                        let (done, total) = reader.progress();
                        let failed = next.is_err();
                        if tx.send(next.map(|r| (r, done, total))).is_err() || failed {
                            break;
                        }
                    }
                });
                At::Read(rx)
            }
            None => {
                let why = match path.exists() {
                    true => "made for another checkpoint, format or file version",
                    false => "no file yet",
                };
                step(CacheStage::Miss(why.into()), (0, 0), 0, began);
                At::Write(Box::new(
                    Writer::create(&part(path), &identity).map_err(store)?,
                ))
            }
        };
        Ok(Self {
            path: path.to_path_buf(),
            device: *device,
            at,
            began,
            records: 0,
        })
    }

    /// Every layer has been asked for: a file that was written takes its place.
    pub fn finish(self) -> Result<(), LoadError> {
        let wrote = match self.at {
            At::Off => return Ok(()),
            At::Read(_) => false,
            At::Write(writer) => {
                writer.finish().map_err(store)?;
                std::fs::rename(part(&self.path), &self.path)
                    .map_err(|e| store(format!("{}: {e}", self.path.display())))?;
                true
            }
        };
        let bytes = std::fs::metadata(&self.path).map_or(0, |m| m.len());
        let stage = CacheStage::Done { wrote };
        step(stage, (bytes, bytes), self.records, self.began);
        Ok(())
    }

    /// The next three records, where they are those of the layer `name`.
    fn read(&mut self, name: &str) -> Result<DenseExperts<Tt>, String> {
        let At::Read(records) = &self.at else {
            return Err("not being read".into());
        };
        let mut next = |part: &str| -> Result<Tensor<Tt, 2>, String> {
            let (record, done, total) = records.recv().map_err(|_| "no more records")??;
            let want = format!("{name}.{part}");
            if record.name() != want {
                return Err(format!("{} where {want} should be", record.name()));
            }
            let tiles = record.into_tiles()?;
            self.records += 1;
            step(CacheStage::Read, (done, total), self.records, self.began);
            Ok(burn_tt::storage::tensor_from_bfp_tiles(&self.device, tiles))
        };
        Ok(DenseExperts::new(next("gate")?, next("up")?, next("down")?))
    }

    fn write(&mut self, name: &str, experts: &DenseExperts<Tt>) -> Result<(), LoadError> {
        let At::Write(writer) = &mut self.at else {
            return Ok(());
        };
        for (part, matrix) in ["gate", "up", "down"].into_iter().zip(experts.matrices()) {
            let name = format!("{name}.{part}");
            let tiles = burn_tt::storage::bfp_tiles(&Param::val(matrix))
                .map_err(|e| store(format!("{name}: {e}")))?
                .ok_or_else(|| store(format!("{name}: not in a block format")))?;
            writer.push(&Record::of_tiles(name, tiles)).map_err(store)?;
            self.records += 1;
            let done = writer.written();
            step(CacheStage::Write, (done, 0), self.records, self.began);
        }
        Ok(())
    }
}

impl ExpertStore<Tt> for KeptExperts {
    fn layer(&mut self, name: &str, pack: Pack<'_, Tt>) -> Result<DenseExperts<Tt>, LoadError> {
        if matches!(self.at, At::Read(_)) {
            match self.read(name) {
                Ok(experts) => return Ok(experts),
                Err(why) => {
                    eprintln!("expert cache {}: {why}; packing again", self.path.display());
                    // The next load writes it anew.
                    let _ = std::fs::remove_file(&self.path);
                    self.at = At::Off;
                }
            }
        }
        let experts = pack()?;
        self.write(name, &experts)?;
        Ok(experts)
    }
}

/// Where a file is written until it is whole.
fn part(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".part");
    name.into()
}

/// A block format's name in a plan.
fn tag(format: Format) -> String {
    format!("{format:?}").to_lowercase()
}

fn step(stage: CacheStage, (done, total): (u64, u64), records: usize, began: Instant) {
    report(Progress::Cache {
        stage,
        done,
        total,
        records,
        secs: began.elapsed().as_secs_f64(),
    });
}
