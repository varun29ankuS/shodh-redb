//! Incremental backups.
//!
//! An incremental backup has the pages of a commit that differ from an earlier
//! full backup. It is made from pages rather than from tables, so it has
//! everything that a full backup has, whatever the types of the tables.
//!
//! # Format
//!
//! All numbers are little endian.
//!
//! ```text
//! magic (8 bytes), version (u32), reserved (u32)
//! header of the full backup (320 bytes), length of the full backup (u64)
//! length of the database (u64)
//! any number of: offset (u64), length (u32), data
//! u64::MAX, 0u32
//! SHA-256 of everything before
//! ```
//!
//! The header of the full backup has the checksums of the roots of its trees,
//! which depend on all of its content.

use crate::atomic_file::{before_change, io_error, write_atomically};
use crate::backup::{file_len, open_backup, read_at, verify_and_repair_header, write_at};
use crate::tree_store::{SnapshotHeader, visit_snapshot_pages};
use crate::{Database, StorageError};
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::ops::Range;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, Write};
use std::path::Path;
use std::time::{Duration, Instant};

const MAGIC: [u8; 8] = *b"shdbincr";
const VERSION: u32 = 1;
const END: u64 = u64::MAX;
const HASH_SIZE: usize = 32;
const CHUNK_SIZE: usize = 256 * 1024;

/// Summary of an incremental backup.
#[derive(Clone, Debug)]
pub struct IncrementalBackupReport {
    /// Size of the database file.
    pub database_bytes: u64,
    /// How much of the database differs from the full backup.
    pub changed_bytes: u64,
    /// Size of the incremental backup.
    pub bytes_written: u64,
    /// How long it took.
    pub duration: Duration,
}

fn format_error(message: &str) -> StorageError {
    StorageError::Corrupted(alloc::format!("incremental backup: {message}"))
}

fn wrong_full_backup() -> StorageError {
    format_error("the full backup is not the one it was made from, or was modified since")
}

/// Everything written here is part of the hash at the end.
struct DeltaWriter<W: Write> {
    out: BufWriter<W>,
    hash: Sha256,
    bytes_written: u64,
    changed_bytes: u64,
}

impl<W: Write> DeltaWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> Result<(), StorageError> {
        self.hash.update(bytes);
        self.bytes_written += bytes.len() as u64;
        before_change()
            .and_then(|()| self.out.write_all(bytes))
            .map_err(io_error)
    }

    fn write_run(&mut self, offset: u64, data: &[u8]) -> Result<(), StorageError> {
        // A page may have more than a `u32` can count
        let mut offset = offset;
        for part in data.chunks(1 << 30) {
            #[allow(clippy::cast_possible_truncation)]
            let len = part.len() as u32;
            self.write(&offset.to_le_bytes())?;
            self.write(&len.to_le_bytes())?;
            self.write(part)?;
            self.changed_bytes += u64::from(len);
            offset += u64::from(len);
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(u64, u64), StorageError> {
        self.write(&END.to_le_bytes())?;
        self.write(&0u32.to_le_bytes())?;
        let hash = self.hash.finalize();
        before_change()
            .and_then(|()| self.out.write_all(&hash))
            .and_then(|()| self.out.flush())
            .map_err(io_error)?;
        Ok((self.bytes_written + HASH_SIZE as u64, self.changed_bytes))
    }
}

/// The parts of `new` that differ from `old`, as ranges of whole blocks.
/// Everything after the end of `old` differs.
fn changed_ranges(new: &[u8], old: &[u8], block_size: usize) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = Vec::new();
    let mut start = 0;
    for block in new.chunks(block_size) {
        let end = start + block.len();
        if old.get(start..end) != Some(block) {
            match ranges.last_mut() {
                Some(last) if last.end == start => last.end = end,
                _ => ranges.push(start..end),
            }
        }
        start = end;
    }
    ranges
}

struct FullBackup {
    file: File,
    len: u64,
    header: [u8; SnapshotHeader::SIZE],
}

impl FullBackup {
    fn open(path: &Path) -> Result<Self, StorageError> {
        let file = open_backup(path)?;
        let len = file_len(&file)?;
        let read = |offset: u64, buffer: &mut [u8]| read_at(&file, offset, buffer);
        // Refuse anything that is not a backup
        SnapshotHeader::from_file(len, read)?;
        let mut header = [0; SnapshotHeader::SIZE];
        read(0, &mut header)?;
        Ok(Self { file, len, header })
    }

    /// Reads less if the file is shorter.
    fn read_up_to(
        &self,
        offset: u64,
        buffer: &mut Vec<u8>,
        len: usize,
    ) -> Result<(), StorageError> {
        let available = self.len.saturating_sub(offset);
        let len = usize::try_from(available).map_or(len, |available| available.min(len));
        buffer.resize(len, 0);
        read_at(&self.file, offset, buffer)
    }
}

/// Reads an incremental backup, whose hash is right.
struct DeltaReader<R: Read>(R);

impl<R: Read> DeltaReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> Result<(), StorageError> {
        self.0.read_exact(buffer).map_err(|error| {
            if error.kind() == io::ErrorKind::UnexpectedEof {
                format_error("the file is incomplete")
            } else {
                io_error(error)
            }
        })
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], StorageError> {
        let mut array = [0; N];
        self.read(&mut array)?;
        Ok(array)
    }

    fn u64(&mut self) -> Result<u64, StorageError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32, StorageError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    /// Checks that it was made from this backup, and returns the length of the
    /// database.
    fn file_header(&mut self, full: &FullBackup) -> Result<u64, StorageError> {
        if self.array()? != MAGIC {
            return Err(format_error("this is not an incremental backup"));
        }
        if self.u32()? != VERSION {
            return Err(format_error("unsupported version"));
        }
        self.u32()?;
        if self.array()? != full.header || self.u64()? != full.len {
            return Err(wrong_full_backup());
        }
        self.u64()
    }

    /// Where the next run belongs, or `None` after the last one.
    fn run_header(&mut self, database_len: u64) -> Result<Option<Range<u64>>, StorageError> {
        let offset = self.u64()?;
        let len = u64::from(self.u32()?);
        if offset == END && len == 0 {
            return Ok(None);
        }
        offset
            .checked_add(len)
            .filter(|end| len > 0 && *end <= database_len)
            .map(|end| Some(offset..end))
            .ok_or_else(|| format_error("invalid position"))
    }
}

fn verify_hash(delta: &File) -> Result<(), StorageError> {
    let mut remaining = file_len(delta)?
        .checked_sub(HASH_SIZE as u64)
        .ok_or_else(|| format_error("the file is incomplete"))?;
    let mut reader = DeltaReader(delta);
    if reader.array()? != MAGIC {
        return Err(format_error("this is not an incremental backup"));
    }
    let mut hash = Sha256::new();
    hash.update(MAGIC);
    remaining = remaining
        .checked_sub(MAGIC.len() as u64)
        .ok_or_else(|| format_error("the file is incomplete"))?;
    let mut buffer = vec![0; CHUNK_SIZE];
    while remaining > 0 {
        #[allow(clippy::cast_possible_truncation)]
        let n = remaining.min(CHUNK_SIZE as u64) as usize;
        reader.read(&mut buffer[..n])?;
        hash.update(&buffer[..n]);
        remaining -= n as u64;
    }
    if reader.array::<HASH_SIZE>()?[..] != hash.finalize()[..] {
        return Err(format_error("the file is damaged"));
    }
    Ok(())
}

fn restore(full: &FullBackup, delta: &File, out: &mut File) -> Result<(), StorageError> {
    let mut delta_file = delta;
    delta_file.rewind().map_err(io_error)?;
    let mut delta = DeltaReader(BufReader::new(delta));
    let database_len = delta.file_header(full)?;

    let mut full_file = &full.file;
    full_file.rewind().map_err(io_error)?;
    before_change()
        .and_then(|()| io::copy(&mut full_file.take(database_len), out))
        .and_then(|_| before_change())
        .and_then(|()| out.set_len(database_len))
        .map_err(io_error)?;
    let mut buffer = vec![0; CHUNK_SIZE];
    while let Some(run) = delta.run_header(database_len)? {
        let mut position = run.start;
        while position < run.end {
            #[allow(clippy::cast_possible_truncation)]
            let n = (run.end - position).min(CHUNK_SIZE as u64) as usize;
            delta.read(&mut buffer[..n])?;
            write_at(out, position, &buffer[..n])?;
            position += n as u64;
        }
    }
    // Detects damage to the full backup, as far as it is still used
    verify_and_repair_header(out)
}

impl Database {
    /// Write what has changed since the full backup `full_backup`, which
    /// [`backup`](Self::backup) has written, to the file `dest`.
    ///
    /// Together, the two files have the same content as a new full backup. To
    /// restore it, only they are needed, not other incremental backups. An
    /// incremental backup grows with the number of changes, so make a new full
    /// backup from time to time. Making one reads all of the database and most of
    /// the full backup.
    ///
    /// The full backup must not be modified afterwards. [`Database::open`]
    /// modifies it, so open a copy instead, for example one that
    /// [`restore_backup`](Self::restore_backup) has made.
    ///
    /// What [`backup`](Self::backup) says about concurrency and failures applies
    /// here too.
    ///
    /// ```no_run
    /// # fn main() -> Result<(), shodh_redb::StorageError> {
    /// # let db = shodh_redb::Database::create("my.db").unwrap();
    /// use shodh_redb::Database;
    ///
    /// db.backup("sunday.backup")?;
    /// // later
    /// db.backup_incremental("monday.delta", "sunday.backup")?;
    /// db.backup_incremental("tuesday.delta", "sunday.backup")?;
    ///
    /// Database::restore_incremental("sunday.backup", "tuesday.delta", "restored.db")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn backup_incremental(
        &self,
        dest: impl AsRef<Path>,
        full_backup: impl AsRef<Path>,
    ) -> Result<IncrementalBackupReport, StorageError> {
        let start = Instant::now();
        let full = FullBackup::open(full_backup.as_ref())?;
        let snapshot = self.hold_snapshot()?;
        let database_bytes = snapshot.header.file_len();
        let sizes = Cell::new((0, 0));

        // Drops the snapshot before the file is synced, which may take long
        let sizes_ref = &sizes;
        write_atomically(dest.as_ref(), &[full_backup.as_ref()], move |file| {
            let header = &snapshot.header;
            let block_size = header.page_size() as usize;
            let mut delta = DeltaWriter {
                out: BufWriter::with_capacity(CHUNK_SIZE, file),
                hash: Sha256::new(),
                bytes_written: 0,
                changed_bytes: 0,
            };
            delta.write(&MAGIC)?;
            delta.write(&VERSION.to_le_bytes())?;
            delta.write(&0u32.to_le_bytes())?;
            delta.write(&full.header)?;
            delta.write(&full.len.to_le_bytes())?;
            delta.write(&header.file_len().to_le_bytes())?;

            let mut old = vec![];
            let mut write_changes = |offset: u64, new: &[u8]| {
                full.read_up_to(offset, &mut old, new.len())?;
                for range in changed_ranges(new, &old, block_size) {
                    delta.write_run(offset + range.start as u64, &new[range])?;
                }
                Ok(())
            };
            visit_snapshot_pages(
                header,
                |offset, buffer| snapshot.read(offset, buffer),
                &mut write_changes,
            )?;
            write_changes(header.mirror_offset(), &header.mirror())?;
            write_changes(0, &header.to_bytes())?;
            sizes_ref.set(delta.finish()?);
            Ok(())
        })?;

        let (bytes_written, changed_bytes) = sizes.get();
        Ok(IncrementalBackupReport {
            database_bytes,
            changed_bytes,
            bytes_written,
            duration: start.elapsed(),
        })
    }

    /// Create the database file `dest` from a full backup and an incremental
    /// backup that was made from it.
    ///
    /// Verifies all of the result, and fails without creating or changing `dest`
    /// if one of the files is damaged, or if they do not belong together.
    pub fn restore_incremental(
        full_backup: impl AsRef<Path>,
        incremental_backup: impl AsRef<Path>,
        dest: impl AsRef<Path>,
    ) -> Result<(), StorageError> {
        let (full_path, delta_path) = (full_backup.as_ref(), incremental_backup.as_ref());
        let delta = File::open(delta_path).map_err(io_error)?;
        verify_hash(&delta)?;
        let full = FullBackup::open(full_path)?;
        write_atomically(dest.as_ref(), &[full_path, delta_path], |out| {
            restore(&full, &delta, out)
        })
    }
}
