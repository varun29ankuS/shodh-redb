//! Full backups of an open database.
//!
//! A backup has the pages that the last durable commit needs, at the same place
//! as in the database, and a header that describes only that commit. Writers
//! never change pages that belong to a commit: they write to free pages. So it is
//! enough to prevent that the pages of this commit become free, as for a read
//! transaction, and to copy exactly those pages. What else is in the file, and
//! how it changes in the meantime, does not matter.

use crate::atomic_file::{io_error, write_atomically};
use crate::transaction_tracker::{TransactionId, TransactionTracker};
use crate::tree_store::{SnapshotHeader, TransactionalMemory, visit_snapshot_pages};
use crate::{Database, StorageError};
use std::fs::{File, TryLockError};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

/// The last durable commit, whose pages are not reused until this is dropped.
pub(crate) struct HeldSnapshot {
    pub(crate) header: SnapshotHeader,
    mem: Arc<TransactionalMemory>,
    transaction_tracker: Arc<TransactionTracker>,
    held: Vec<TransactionId>,
}

impl HeldSnapshot {
    pub(crate) fn read(&self, offset: u64, buffer: &mut [u8]) -> Result<(), StorageError> {
        self.mem.read_raw(offset, buffer)
    }
}

impl Drop for HeldSnapshot {
    fn drop(&mut self) {
        for id in &self.held {
            let _ = self.transaction_tracker.deallocate_read_transaction(*id);
        }
    }
}

/// Open a file that nobody may modify until it is closed.
pub(crate) fn open_backup(path: &Path) -> Result<File, StorageError> {
    let file = File::open(path).map_err(io_error)?;
    match file.try_lock_shared() {
        Err(TryLockError::WouldBlock) => Err(io_error(io::Error::new(
            io::ErrorKind::ResourceBusy,
            "the backup is open as a database",
        ))),
        // Some file systems have no locks
        Ok(()) | Err(TryLockError::Error(_)) => Ok(file),
    }
}

pub(crate) fn file_len(file: &File) -> Result<u64, StorageError> {
    Ok(file.metadata().map_err(io_error)?.len())
}

pub(crate) fn read_at(file: &File, offset: u64, buffer: &mut [u8]) -> Result<(), StorageError> {
    let mut file = file;
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.read_exact(buffer))
        .map_err(|error| {
            if error.kind() == io::ErrorKind::UnexpectedEof {
                StorageError::Corrupted("the backup is incomplete".into())
            } else {
                io_error(error)
            }
        })
}

pub(crate) fn write_at(file: &File, offset: u64, data: &[u8]) -> Result<(), StorageError> {
    let mut file = file;
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.write_all(data))
        .map_err(io_error)
}

/// Write a file that has only this commit. `read` reads from a file that has it.
fn write_snapshot(
    header: &SnapshotHeader,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), StorageError>,
    out: &File,
) -> Result<(), StorageError> {
    // Pages that are not written remain zero
    out.set_len(header.file_len()).map_err(io_error)?;
    visit_snapshot_pages(header, read, |offset, pages| write_at(out, offset, pages))?;
    write_header(header, out)
}

fn write_header(header: &SnapshotHeader, out: &File) -> Result<(), StorageError> {
    write_at(out, header.mirror_offset(), &header.mirror())?;
    write_at(out, 0, &header.to_bytes())
}

/// Verify the checksums of everything in a backup, and replace a damaged copy of
/// what its header has twice.
pub(crate) fn verify_and_repair_header(file: &File) -> Result<(), StorageError> {
    let header = SnapshotHeader::from_file(file_len(file)?, |offset, buffer| {
        read_at(file, offset, buffer)
    })?;
    visit_snapshot_pages(
        &header,
        |offset, buffer| read_at(file, offset, buffer),
        |_, _| Ok(()),
    )?;
    write_header(&header, file)
}

impl Database {
    pub(crate) fn hold_snapshot(&self) -> Result<HeldSnapshot, StorageError> {
        let mem = self.get_memory();
        mem.check_io_errors()?;
        if mem.storage_failure() {
            return Err(StorageError::RecoveryRequired);
        }
        let transaction_tracker = self.get_transaction_tracker().clone();
        let (header, held) = transaction_tracker.hold_durable_snapshot(&mem)?;
        Ok(HeldSnapshot {
            header,
            mem,
            transaction_tracker,
            held,
        })
    }

    /// Write a backup of the database to the file `path`.
    ///
    /// The backup has exactly the content of the last durable commit before the
    /// call: all tables of every kind, blobs, change data capture, vector
    /// indexes, persistent savepoints and the transaction history. Commits with
    /// [`Durability::None`](crate::Durability::None) are only included once a
    /// durable commit has followed.
    ///
    /// The result is a database file. Open it with [`Database::open`], which
    /// first has to read all of it, or copy it back with
    /// [`restore_backup`](Self::restore_backup), which leaves the backup as it is.
    /// To save only what changes afterwards, see
    /// [`backup_incremental`](Self::backup_incremental).
    ///
    /// # Concurrency
    ///
    /// Reads and writes continue while the backup is made. This neither waits for
    /// a write transaction nor blocks one.
    ///
    /// Like a read transaction, it prevents the reuse of pages that are replaced
    /// in the meantime, so the file of the database grows by about as much as is
    /// written until the backup is complete. Afterwards that space is used again.
    ///
    /// # Failures
    ///
    /// Every page is verified before it is written, so a damaged database results
    /// in an error rather than in a damaged backup. An existing file at `path` is
    /// replaced only when the new backup is complete and on the disk, so there
    /// has to be space for both. If the power fails, a hidden temporary file may
    /// remain next to it, which the next backup to the same path removes.
    ///
    /// Replacing a database that is open is an error.
    pub fn backup(&self, path: impl AsRef<Path>) -> Result<(), StorageError> {
        let snapshot = self.hold_snapshot()?;
        // Drops the snapshot before the file is synced, which may take long
        write_atomically(path.as_ref(), &[], move |file| {
            write_snapshot(
                &snapshot.header,
                |offset, buffer| snapshot.read(offset, buffer),
                file,
            )
        })
    }

    /// Create the database file `dest` from a backup that [`backup`](Self::backup)
    /// has written.
    ///
    /// Verifies all of it, and fails without creating or changing `dest` if the
    /// backup is damaged. Backups by version 0.6 or earlier cannot be restored
    /// with this, but only opened with [`Database::open`].
    pub fn restore_backup(
        backup: impl AsRef<Path>,
        dest: impl AsRef<Path>,
    ) -> Result<(), StorageError> {
        let backup = backup.as_ref();
        let file = open_backup(backup)?;
        let read = |offset: u64, buffer: &mut [u8]| read_at(&file, offset, buffer);
        let header = SnapshotHeader::from_file(file_len(&file)?, read)?;
        write_atomically(dest.as_ref(), &[backup], |out| {
            write_snapshot(&header, read, out)
        })
    }
}
