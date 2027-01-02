//! The tables a model looks up from the host, kept near: a checkpoint on a rotating disk serves its weights
//! once, but every cold row of an embedding or n-gram table costs a seek (5 ms, a token's several). So they are
//! copied to one file on a disk that does not rotate ([`near`]), and the model reads that
//! ([`HostEmbedding`](crate::host_embed::HostEmbedding), [`NgramTable`](crate::qwen4::ple::NgramTable)).

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::load::{LoadError, MappedFile};

/// What a disk keeps free beside a copy.
const LEFT_FREE: u64 = 20_000_000_000;

/// A table in a checkpoint's file.
struct Table {
    file: usize,
    offset: usize,
    bytes: usize,
    /// `"name":{"dtype":..,"shape":[..],"data_offsets":` of its line in the copy's header.
    line: String,
}

fn at(path: &Path, what: impl std::fmt::Display) -> LoadError {
    LoadError::Store(format!("{}: {what}", path.display()))
}

/// The file with the tensors `is_table` names in `files`, at `copy`: written the first time and whenever the
/// checkpoint is another. `None` where no table lies on a rotating disk, `copy` would lie on one too, or its
/// disk has no room (said once): the checkpoint's own files then serve.
pub fn near(
    files: &[PathBuf],
    copy: &Path,
    is_table: &dyn Fn(&str) -> bool,
) -> Result<Option<PathBuf>, LoadError> {
    let into = copy.parent().filter(|dir| !dir.as_os_str().is_empty());
    let into = into.unwrap_or_else(|| Path::new("."));
    if on_rotational_disk(into) != Some(false) {
        return Ok(None);
    }
    near_of(files, copy, is_table, &|f| {
        on_rotational_disk(f) == Some(true)
    })
}

fn near_of(
    files: &[PathBuf],
    copy: &Path,
    is_table: &dyn Fn(&str) -> bool,
    is_far: &dyn Fn(&Path) -> bool,
) -> Result<Option<PathBuf>, LoadError> {
    let tables = tables_in(files, is_table)?;
    if !tables.iter().any(|t| is_far(&files[t.file])) {
        return Ok(None);
    }
    let of = crate::weight_cache::model_identity(files).map_err(LoadError::Store)?;
    if source_of(copy).is_some_and(|source| source == of) {
        return Ok(Some(copy.to_path_buf()));
    }
    let bytes: u64 = tables.iter().map(|t| t.bytes as u64).sum();
    // What lies there already is of another checkpoint and makes room.
    let old = std::fs::metadata(copy).map_or(0, |m| m.len());
    let free = copy
        .parent()
        .and_then(burn_tt::snapshot::free_bytes)
        .unwrap_or(u64::MAX);
    if free.saturating_add(old) < bytes + LEFT_FREE {
        eprintln!(
            "tables: {:.1} GB would leave {} with less than {:.0} GB free, so they are read from the \
             checkpoint's rotating disk: each cold row costs a seek",
            bytes as f64 / 1e9,
            copy.display(),
            LEFT_FREE as f64 / 1e9
        );
        return Ok(None);
    }
    eprintln!(
        "tables: {:.1} GB copied from the checkpoint's rotating disk to {}",
        bytes as f64 / 1e9,
        copy.display()
    );
    let _ = std::fs::remove_file(copy);
    write(files, &tables, &of, copy)?;
    Ok(Some(copy.to_path_buf()))
}

/// The tables, in the order they lie on the disk.
fn tables_in(files: &[PathBuf], is_table: &dyn Fn(&str) -> bool) -> Result<Vec<Table>, LoadError> {
    let mut tables = Vec::new();
    for (file, path) in files.iter().enumerate() {
        let map = MappedFile::open(path)?;
        for (name, t) in map.tensors()?.tensors() {
            if !is_table(&name) {
                continue;
            }
            let line = (|| {
                let (name, dtype) = (
                    serde_json::to_string(&name)?,
                    serde_json::to_string(&t.dtype())?,
                );
                let shape = serde_json::to_string(t.shape())?;
                Ok(format!("{name}:{{\"dtype\":{dtype},\"shape\":{shape}"))
            })();
            tables.push(Table {
                file,
                offset: map.offset(&t),
                bytes: t.data().len(),
                line: line.map_err(|e: serde_json::Error| at(path, e))?,
            });
        }
    }
    tables.sort_by_key(|t| (t.file, t.offset));
    Ok(tables)
}

/// The checkpoint `copy` was made from, by its own word.
fn source_of(copy: &Path) -> Option<String> {
    let mut file = File::open(copy).ok()?;
    let mut n = [0u8; 8];
    file.read_exact(&mut n).ok()?;
    let mut header = vec![0u8; usize::try_from(u64::from_le_bytes(n)).ok()?.min(1 << 26)];
    file.read_exact(&mut header).ok()?;
    let header: serde_json::Value = serde_json::from_slice(&header).ok()?;
    Some(header["__metadata__"]["of"].as_str()?.to_string())
}

/// `tables` as a safetensors file at `copy`, whole or not at all.
fn write(files: &[PathBuf], tables: &[Table], of: &str, copy: &Path) -> Result<(), LoadError> {
    let mut end = 0;
    let lines = tables.iter().map(|t| {
        end += t.bytes;
        format!("{},\"data_offsets\":[{},{end}]}}", t.line, end - t.bytes)
    });
    let lines: Vec<String> = lines.collect();
    let of = serde_json::to_string(of).map_err(|e| at(copy, e))?;
    let mut header = format!("{{\"__metadata__\":{{\"of\":{of}}},{}}}", lines.join(","));
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let new = copy.with_extension("part");
    let io = |e: std::io::Error| at(&new, e);
    let mut out = BufWriter::with_capacity(8 << 20, File::create(&new).map_err(io)?);
    out.write_all(&(header.len() as u64).to_le_bytes())
        .map_err(io)?;
    out.write_all(header.as_bytes()).map_err(io)?;
    for t in tables {
        let path = &files[t.file];
        let mut from = File::open(path).map_err(|e| at(path, e))?;
        from.seek(SeekFrom::Start(t.offset as u64))
            .map_err(|e| at(path, e))?;
        let bytes = t.bytes as u64;
        let copied = std::io::copy(&mut from.take(bytes), &mut out).map_err(io)?;
        if copied != bytes {
            return Err(at(path, format!("{copied} of a table's {bytes} bytes")));
        }
    }
    let file = out.into_inner().map_err(|e| at(&new, e.error()))?;
    file.sync_all().map_err(io)?;
    std::fs::rename(&new, copy).map_err(io)
}

/// Whether `path` lies on a rotational disk (`/sys/dev/block/<dev>/queue/rotational`, or its
/// parent's for a partition); nothing where sysfs doesn't say (a network or virtual filesystem).
pub(crate) fn on_rotational_disk(path: &Path) -> Option<bool> {
    use std::os::unix::fs::MetadataExt;
    let dev = std::fs::metadata(path).ok()?.dev();
    let (major, minor) = (libc::major(dev), libc::minor(dev));
    let block = PathBuf::from(format!("/sys/dev/block/{major}:{minor}"));
    let flag = std::fs::read_to_string(block.join("queue/rotational"))
        .or_else(|_| std::fs::read_to_string(block.join("../queue/rotational")))
        .ok()?;
    Some(flag.trim() == "1")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_embed::{write_table, HostEmbedding};

    #[test]
    fn a_table_is_copied_once_and_again_for_another_checkpoint() {
        let dir = std::env::temp_dir().join(format!("host-tables-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let files = ["a", "b"].map(|n| dir.join(format!("{n}.safetensors")));
        let values = |k: usize| -> Vec<f32> { (0..24).map(|i| (i * k) as f32).collect() };
        write_table(&files[0], "other", &values(1), 6, 4).unwrap();
        write_table(&files[1], "table", &values(2), 6, 4).unwrap();
        let copy = dir.join("near.tables");
        let is_table = |n: &str| n == "table";
        let made = |far: bool| near_of(&files, &copy, &is_table, &|_| far).unwrap();
        assert_eq!(
            made(false),
            None,
            "nothing is copied from a disk that does not rotate"
        );
        assert!(!copy.exists());
        let read = || {
            let table = HostEmbedding::from_shards(std::slice::from_ref(&copy), &is_table).unwrap();
            table.rows(&[5, 0])
        };
        let want = |k| [&values(k)[20..24], &values(k)[0..4]].concat();
        assert_eq!(made(true), Some(copy.clone()));
        assert_eq!(read(), want(2));
        let time = || std::fs::metadata(&copy).unwrap().modified().unwrap();
        let before = time();
        made(true);
        assert_eq!(time(), before, "the same checkpoint's copy stays");
        write_table(
            &files[1],
            "table",
            &[values(3), vec![0.0; 4]].concat(),
            7,
            4,
        )
        .unwrap();
        made(true);
        assert_eq!(read(), want(3), "another checkpoint's is made anew");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
