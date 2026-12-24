//! Replaces a file so that a failure at any time leaves the old or the new one.

use crate::{BackendError, StorageError};
use std::collections::hash_map::RandomState;
use std::ffi::{OsStr, OsString};
use std::fs::{File, OpenOptions, TryLockError};
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::path::{Component, Path, PathBuf};

const TEMPORARY_SUFFIX: &str = ".tmp";

pub(crate) fn io_error(error: io::Error) -> StorageError {
    StorageError::Io(BackendError::Io(error))
}

#[cfg(test)]
std::thread_local! {
    /// How many more operations on destinations work in this thread, before the
    /// storage is full
    pub(crate) static REMAINING_OPERATIONS: core::cell::Cell<Option<u64>> =
        const { core::cell::Cell::new(None) };
}

/// Comes before every operation that changes a destination, so that tests can
/// make each of them fail.
#[cfg_attr(not(test), allow(clippy::unnecessary_wraps))]
#[inline]
pub(crate) fn before_change() -> io::Result<()> {
    #[cfg(test)]
    if let Some(remaining) = REMAINING_OPERATIONS.get() {
        let Some(remaining) = remaining.checked_sub(1) else {
            return Err(io::ErrorKind::StorageFull.into());
        };
        REMAINING_OPERATIONS.set(Some(remaining));
    }
    Ok(())
}

/// Create or replace `path` with what `write` writes. The file only appears
/// under its name once it is complete and on the disk.
///
/// A database that is open is not replaced, and neither is any of `sources`.
pub(crate) fn write_atomically(
    path: &Path,
    sources: &[&Path],
    write: impl FnOnce(&mut File) -> Result<(), StorageError>,
) -> Result<(), StorageError> {
    // Replace what a symbolic link refers to, not the link
    let path = match resolve(path) {
        Ok(path) => path,
        Err(error) if error.kind() == io::ErrorKind::NotFound => path.to_path_buf(),
        Err(error) => return Err(io_error(error)),
    };
    for source in sources {
        if resolve(source).map_err(io_error)? == path {
            return Err(StorageError::invalid_config(
                "the destination is one of the files that are needed to create it",
            ));
        }
    }
    check_replaceable(&path)?;
    remove_abandoned(&path);

    let (mut file, temporary) = create_temporary(&path)?;
    let result = write(&mut file)
        .and_then(|()| {
            before_change()
                .and_then(|()| file.sync_all())
                .map_err(io_error)
        })
        // It may have been opened in the meantime
        .and_then(|()| check_replaceable(&path));
    // While the file is open, it is locked, so nobody removes it as abandoned. WASI
    // has no locks, and cannot rename an open file if it runs on Windows.
    let file = (!cfg!(target_os = "wasi")).then_some(file);
    let result = result.and_then(|()| {
        before_change()
            .and_then(|()| std::fs::rename(&temporary, &path))
            .map_err(io_error)
    });
    drop(file);
    if result.is_err() {
        // The first error is the one that matters
        let _ = std::fs::remove_file(&temporary);
        return result;
    }
    sync_directory(&path)
}

/// The path of an existing file, always in the same form.
fn resolve(path: &Path) -> io::Result<PathBuf> {
    match path.canonicalize() {
        // WASI cannot do this. Symbolic links are then not followed.
        Err(error) if error.kind() == io::ErrorKind::Unsupported => {
            path.metadata()?;
            Ok(without_dots(path))
        }
        result => result,
    }
}

/// Removes `.` and `..` from a path without looking at the file system.
fn without_dots(path: &Path) -> PathBuf {
    let mut result = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => match result.components().next_back() {
                Some(Component::Normal(_)) => {
                    result.pop();
                }
                Some(Component::RootDir) => {}
                _ => result.push(component),
            },
            _ => result.push(component),
        }
    }
    result
}

fn check_replaceable(path: &Path) -> Result<(), StorageError> {
    match path.metadata() {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(io_error(error)),
        Ok(metadata) if !metadata.is_file() => {
            return Err(StorageError::invalid_config(
                "the destination exists and is not a file",
            ));
        }
        Ok(_) => {}
    }
    // Databases lock their file while they are open
    let file = File::open(path).map_err(io_error)?;
    match file.try_lock() {
        Err(TryLockError::WouldBlock) => Err(io_error(io::Error::new(
            io::ErrorKind::ResourceBusy,
            "the destination is a database that is open, or a backup that is being read",
        ))),
        // Dropping the file releases the lock. Some file systems have no locks.
        Ok(()) | Err(TryLockError::Error(_)) => Ok(()),
    }
}

/// `.<name>.`, which all temporary files for `name` start with
fn temporary_prefix(name: &OsStr) -> OsString {
    let mut prefix = OsString::from(".");
    prefix.push(name);
    prefix.push(".");
    prefix
}

fn create_temporary(path: &Path) -> Result<(File, PathBuf), StorageError> {
    let name = path
        .file_name()
        .ok_or_else(|| StorageError::invalid_config("the destination has no file name"))?;
    loop {
        let mut temporary = temporary_prefix(name);
        // The keys of each `RandomState` differ
        let random = RandomState::new().build_hasher().finish();
        temporary.push(format!("{random:016x}{TEMPORARY_SUFFIX}"));
        let temporary = path.with_file_name(temporary);
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => {
                // Marks it as in use. Where there are no locks, nothing is
                // removed as abandoned either.
                let _ = file.try_lock();
                return Ok((file, temporary));
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(io_error(error)),
        }
    }
}

/// Remove what was left behind when the power failed or the process was killed.
/// Otherwise every such backup would take up space forever.
fn remove_abandoned(path: &Path) {
    let Some(name) = path.file_name() else {
        return;
    };
    let prefix = temporary_prefix(name);
    let directory = parent_directory(path);
    // This is only for tidiness, so errors do not matter
    let Ok(entries) = directory.read_dir() else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let is_temporary = name
            .as_encoded_bytes()
            .strip_prefix(prefix.as_encoded_bytes())
            .and_then(|name| name.strip_suffix(TEMPORARY_SUFFIX.as_bytes()))
            .is_some_and(|random| random.len() == 16 && random.iter().all(u8::is_ascii_hexdigit));
        if !is_temporary {
            continue;
        }
        let path = directory.join(name);
        let is_abandoned = OpenOptions::new()
            .write(true)
            .open(&path)
            .is_ok_and(|file| file.try_lock().is_ok());
        if is_abandoned {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn parent_directory(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

/// Without this, the new name may be lost in a power cut.
#[cfg(unix)]
fn sync_directory(path: &Path) -> Result<(), StorageError> {
    let result = File::open(parent_directory(path)).and_then(|directory| directory.sync_all());
    match result {
        // Some file systems cannot do this for directories
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::InvalidInput | io::ErrorKind::Unsupported
            ) =>
        {
            Ok(())
        }
        result => result.map_err(io_error),
    }
}

#[cfg(not(unix))]
#[expect(clippy::unnecessary_wraps)]
fn sync_directory(_path: &Path) -> Result<(), StorageError> {
    Ok(())
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn paths_without_dots() {
        for (path, expected) in [
            ("a", "a"),
            ("./a", "a"),
            ("a/./b/", "a/b"),
            ("a/../b", "b"),
            ("../a", "../a"),
            ("a/../../b", "../b"),
            ("../../a", "../../a"),
            ("/a/../../b", "/b"),
        ] {
            assert_eq!(without_dots(Path::new(path)), Path::new(expected), "{path}");
        }
    }

    /// Also where paths cannot be resolved, which is why this is a test of the
    /// library: those of `tests/backup_tests.rs` need threads.
    #[test]
    fn a_source_is_not_replaced() {
        let dir = if cfg!(target_os = "wasi") {
            tempfile::tempdir_in("/tmp").unwrap()
        } else {
            tempfile::tempdir().unwrap()
        };
        let source = dir.path().join("source");
        std::fs::write(&source, "content").unwrap();
        std::fs::create_dir(dir.path().join("other")).unwrap();
        for name in ["source", "./source", "other/../source"] {
            let path = dir.path().join(name);
            let result = write_atomically(&path, &[&source], |_| Ok(()));
            assert!(
                matches!(result, Err(StorageError::InvalidConfiguration { .. })),
                "{name}: {result:?}"
            );
        }
        assert_eq!(std::fs::read(&source).unwrap(), b"content");
    }
}
