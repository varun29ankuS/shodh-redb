use crate::compat::Arc;
use crate::transaction_tracker::{SavepointId, TransactionId, TransactionTracker};
use crate::tree_store::page_store::page_manager::{FILE_FORMAT_VERSION3, FILE_FORMAT_VERSION5};
use crate::tree_store::{BtreeHeader, TransactionalMemory};
use crate::{TypeName, Value};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Debug;
use core::mem::size_of;

// on-disk format:
// * 1 byte: version
// * 8 bytes: savepoint id
// * 8 bytes: transaction id
// * 1 byte: user root not-null
// * 8 bytes: user root page
// * 8 bytes: user root checksum
/// A database savepoint
///
/// May be used with [`WriteTransaction::restore_savepoint`] to restore the database to the state
/// when this savepoint was created
///
/// [`WriteTransaction::restore_savepoint`]: crate::WriteTransaction::restore_savepoint
pub struct Savepoint {
    version: u8,
    id: SavepointId,
    // Each savepoint has an associated read transaction id to ensure that any pages it references
    // are not freed
    transaction_id: TransactionId,
    user_root: Option<BtreeHeader>,
    transaction_tracker: Arc<TransactionTracker>,
    ephemeral: bool,
}

impl Savepoint {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_ephemeral(
        mem: &TransactionalMemory,
        transaction_tracker: Arc<TransactionTracker>,
        id: SavepointId,
        transaction_id: TransactionId,
        user_root: Option<BtreeHeader>,
    ) -> Self {
        Self {
            id,
            transaction_id,
            version: mem.get_version(),
            user_root,
            transaction_tracker,
            ephemeral: true,
        }
    }

    pub(crate) fn get_id(&self) -> SavepointId {
        self.id
    }

    pub(crate) fn get_transaction_id(&self) -> TransactionId {
        self.transaction_id
    }

    pub(crate) fn get_user_root(&self) -> Option<BtreeHeader> {
        self.user_root
    }

    pub(crate) fn db_address(&self) -> *const TransactionTracker {
        core::ptr::from_ref(self.transaction_tracker.as_ref())
    }

    pub(crate) fn set_persistent(&mut self) {
        self.ephemeral = false;
    }
}

impl Drop for Savepoint {
    fn drop(&mut self) {
        if self.ephemeral {
            let _ = self
                .transaction_tracker
                .deallocate_savepoint(self.get_id(), self.get_transaction_id());
        }
    }
}

/// Whether a savepoint may carry this file format version.
///
/// A savepoint records the version of the database it was taken in, and the
/// serialized layout is the same for all of these. V4 is every compressed
/// database, and V5 every database with a blob region, so accepting only V3
/// made persistent savepoints panic on both.
fn is_supported_version(version: u8) -> bool {
    (FILE_FORMAT_VERSION3..=FILE_FORMAT_VERSION5).contains(&version)
}

#[derive(Debug)]
pub(crate) enum SerializedSavepoint<'a> {
    Ref(&'a [u8]),
    Owned(Vec<u8>),
}

impl SerializedSavepoint<'_> {
    pub(crate) fn from_savepoint(savepoint: &Savepoint) -> Self {
        debug_assert!(is_supported_version(savepoint.version));
        let mut result = vec![savepoint.version];
        result.extend(savepoint.id.0.to_le_bytes());
        result.extend(savepoint.transaction_id.raw_id().to_le_bytes());

        if let Some(header) = savepoint.user_root {
            result.push(1);
            result.extend(header.to_le_bytes());
        } else {
            result.push(0);
            result.extend([0; BtreeHeader::serialized_size()]);
        }

        Self::Owned(result)
    }

    fn data(&self) -> &[u8] {
        match self {
            SerializedSavepoint::Ref(x) => x,
            SerializedSavepoint::Owned(x) => x.as_slice(),
        }
    }

    #[cfg(feature = "std")]
    pub(crate) fn user_root(&self) -> Result<Option<BtreeHeader>, crate::StorageError> {
        Ok(self.parse()?.3)
    }

    pub(crate) fn to_savepoint(
        &self,
        transaction_tracker: Arc<TransactionTracker>,
    ) -> Result<Savepoint, crate::StorageError> {
        let (version, id, transaction_id, user_root) = self.parse()?;
        Ok(Savepoint {
            version,
            id,
            transaction_id,
            user_root,
            transaction_tracker,
            ephemeral: false,
        })
    }

    #[allow(clippy::type_complexity)]
    fn parse(
        &self,
    ) -> Result<(u8, SavepointId, TransactionId, Option<BtreeHeader>), crate::StorageError> {
        let data = self.data();
        let expected_len = size_of::<u8>()
            + size_of::<u64>()
            + size_of::<u64>()
            + 1
            + BtreeHeader::serialized_size();
        if data.len() < expected_len {
            return Err(crate::StorageError::Corrupted(
                "savepoint data truncated".into(),
            ));
        }
        let mut offset = 0;

        let version = data[offset];
        if !is_supported_version(version) {
            return Err(crate::StorageError::Corrupted(alloc::format!(
                "savepoint has unsupported file format version {version}"
            )));
        }
        offset += size_of::<u8>();

        let id = u64::from_le_bytes(
            data[offset..(offset + size_of::<u64>())]
                .try_into()
                .map_err(|_| {
                    crate::StorageError::Corrupted("savepoint: id field truncated".into())
                })?,
        );
        offset += size_of::<u64>();

        let transaction_id = u64::from_le_bytes(
            data[offset..(offset + size_of::<u64>())]
                .try_into()
                .map_err(|_| {
                    crate::StorageError::Corrupted(
                        "savepoint: transaction_id field truncated".into(),
                    )
                })?,
        );
        offset += size_of::<u64>();

        let not_null = data[offset];
        if not_null > 1 {
            return Err(crate::StorageError::Corrupted(alloc::format!(
                "savepoint not_null flag invalid: {not_null}"
            )));
        }
        offset += 1;
        let user_root = if not_null == 1 {
            Some(BtreeHeader::from_le_bytes(
                data[offset..(offset + BtreeHeader::serialized_size())]
                    .try_into()
                    .map_err(|_| {
                        crate::StorageError::Corrupted(
                            "savepoint: user_root header truncated".into(),
                        )
                    })?,
            ))
        } else {
            None
        };

        Ok((
            version,
            SavepointId(id),
            TransactionId::new(transaction_id),
            user_root,
        ))
    }
}

impl Value for SerializedSavepoint<'_> {
    type SelfType<'a>
        = SerializedSavepoint<'a>
    where
        Self: 'a;
    type AsBytes<'a>
        = &'a [u8]
    where
        Self: 'a;

    fn fixed_width() -> Option<usize> {
        None
    }

    fn from_bytes<'a>(data: &'a [u8]) -> Self::SelfType<'a>
    where
        Self: 'a,
    {
        SerializedSavepoint::Ref(data)
    }

    fn as_bytes<'a, 'b: 'a>(value: &'a Self::SelfType<'b>) -> Self::AsBytes<'a>
    where
        Self: 'b,
    {
        value.data()
    }

    fn type_name() -> TypeName {
        TypeName::internal("redb::SerializedSavepoint")
    }
}
