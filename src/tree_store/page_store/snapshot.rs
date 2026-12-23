use crate::transaction_tracker::TransactionId;
use crate::tree_store::PageNumber;
use crate::tree_store::btree_base::BtreeHeader;
use crate::tree_store::page_store::header::{
    DB_HEADER_SIZE, DatabaseHeader, MAGICNUMBER, MIRROR_MAGIC,
};
use crate::tree_store::page_store::layout::DatabaseLayout;
use crate::{DatabaseError, Result, StorageError};
use core::ops::Range;

/// The bytes of a header that describe the layout of the file. No checksum
/// covers them. They follow the magic number, the flags and the padding.
const LAYOUT_FIELDS: Range<usize> = 12..37;

/// The header of a file that has a single commit of a database and nothing else.
///
/// Such a file has the same layout as the database, so all pages keep their
/// place, but what does not belong to the commit is missing from it.
pub(crate) struct SnapshotHeader {
    header: DatabaseHeader,
    layout: DatabaseLayout,
}

impl SnapshotHeader {
    pub(crate) const SIZE: usize = DB_HEADER_SIZE;

    /// `layout` is the one that the last durable commit has.
    pub(super) fn new(header: &DatabaseHeader, layout: DatabaseLayout) -> Result<Self> {
        // Blobs behind the pages are converted when a database is opened for writing
        if header.primary_slot().blob_region_offset > 0 {
            return Err(StorageError::Corrupted(
                "the blobs of an earlier version have not been converted".into(),
            ));
        }
        Ok(Self {
            header: header.for_snapshot(layout),
            layout,
        })
    }

    /// Get the header from a file, which has to be a snapshot or a database that
    /// was closed. `read` reads from it.
    pub(crate) fn from_file(
        file_len: u64,
        mut read: impl FnMut(u64, &mut [u8]) -> Result,
    ) -> Result<Self> {
        const NOT_A_BACKUP: &str = "this is not a database file";

        if file_len < DB_HEADER_SIZE as u64 {
            return Err(StorageError::format_error(NOT_A_BACKUP));
        }
        let mut bytes = [0; DB_HEADER_SIZE];
        read(0, &mut bytes)?;
        if bytes[..MAGICNUMBER.len()] != MAGICNUMBER {
            return Err(StorageError::format_error(NOT_A_BACKUP));
        }
        let (mut header, repair_info) =
            DatabaseHeader::from_bytes(&bytes).map_err(|error| match error {
                DatabaseError::Storage(error) => error,
                error => StorageError::Corrupted(alloc::format!("{error}")),
            })?;
        if repair_info.primary_corrupted {
            if repair_info.secondary_corrupted {
                return Err(StorageError::Corrupted(
                    "both commit slots are damaged".into(),
                ));
            }
            header.swap_primary_slot();
        }
        if header.recovery_required
            && header.primary_slot().transaction_id != header.secondary_slot().transaction_id
        {
            return Err(StorageError::format_error(
                "the database is open, or was not closed properly",
            ));
        }

        // The mirror detects damage to the layout, which has no checksum
        let layout = header.layout();
        let mut mirror = [0; DB_HEADER_SIZE];
        if layout
            .len()
            .checked_add(DB_HEADER_SIZE as u64)
            .is_none_or(|end| end > file_len)
        {
            return Err(StorageError::Corrupted("the file is incomplete".into()));
        }
        read(layout.len(), &mut mirror)?;
        if mirror[..MIRROR_MAGIC.len()] != MIRROR_MAGIC
            || mirror[LAYOUT_FIELDS] != bytes[LAYOUT_FIELDS]
        {
            return Err(StorageError::Corrupted(
                "the header and its copy at the end of the file differ".into(),
            ));
        }
        // It also has the commit slots. If the last commit in the header is damaged,
        // the one before it must not be restored without notice.
        mirror[..MAGICNUMBER.len()].copy_from_slice(&MAGICNUMBER);
        if let Ok((mirror, damage)) = DatabaseHeader::from_bytes(&mirror)
            && !damage.primary_corrupted
            && mirror.primary_slot().transaction_id != header.primary_slot().transaction_id
        {
            return Err(StorageError::Corrupted(
                "the last commit in the header is damaged".into(),
            ));
        }
        Self::new(&header, layout)
    }

    pub(crate) fn to_bytes(&self) -> [u8; DB_HEADER_SIZE] {
        self.header.to_bytes(true)
    }

    /// The copy of the header that follows the pages.
    pub(crate) fn mirror(&self) -> [u8; DB_HEADER_SIZE] {
        let mut bytes = self.to_bytes();
        bytes[..MIRROR_MAGIC.len()].copy_from_slice(&MIRROR_MAGIC);
        bytes
    }

    pub(crate) fn mirror_offset(&self) -> u64 {
        self.layout.len()
    }

    pub(crate) fn file_len(&self) -> u64 {
        self.layout.len() + DB_HEADER_SIZE as u64
    }

    pub(crate) fn page_size(&self) -> u32 {
        self.header.page_size()
    }

    pub(crate) fn is_compressed(&self) -> bool {
        self.header.compression.is_enabled()
    }

    pub(crate) fn transaction_id(&self) -> TransactionId {
        self.header.primary_slot().transaction_id
    }

    pub(crate) fn user_root(&self) -> Option<BtreeHeader> {
        self.header.primary_slot().user_root
    }

    pub(crate) fn system_root(&self) -> Option<BtreeHeader> {
        self.header.primary_slot().system_root
    }

    /// Where a page is in the file.
    pub(crate) fn page_range(&self, page: PageNumber) -> Result<Range<u64>> {
        let region = self.layout.full_region_layout();
        let range = page.address_range(
            self.page_size().into(),
            region.len(),
            region.data_section().start,
            self.page_size(),
        )?;
        if range.end > self.layout.len() {
            return Err(StorageError::page_corrupted(
                page,
                "the page is outside of the file",
            ));
        }
        Ok(range)
    }
}
