use crate::compat::Mutex;
use crate::error::StorageError;
use crate::types::{Key, TypeName, Value};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

// ---------------------------------------------------------------------------
// CdcConfig
// ---------------------------------------------------------------------------

/// Configuration for Change Data Capture.
///
/// Set on the database [`Builder`](crate::Builder) via `set_cdc()`.
/// When disabled (the default), CDC has zero overhead.
#[derive(Debug, Clone, Default)]
pub struct CdcConfig {
    /// Whether CDC is enabled.
    pub enabled: bool,
    /// Maximum number of committed transactions to retain in the CDC log.
    /// 0 means unlimited (entries are never pruned automatically).
    pub retention_max_txns: u64,
}

// ---------------------------------------------------------------------------
// ChangeOp
// ---------------------------------------------------------------------------

/// The type of mutation captured by a CDC event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ChangeOp {
    /// A new key was inserted (no previous value existed).
    Insert = 0,
    /// An existing key was overwritten with a new value.
    Update = 1,
    /// A key was removed.
    Delete = 2,
    /// The on-disk record could not be deserialized. Consumers should skip
    /// records with this variant -- they do not represent real mutations.
    Corrupted = 255,
}

impl ChangeOp {
    fn from_u8(v: u8) -> Result<Self, StorageError> {
        match v {
            0 => Ok(Self::Insert),
            1 => Ok(Self::Update),
            2 => Ok(Self::Delete),
            other => Err(StorageError::format_error(format!(
                "invalid ChangeOp discriminant byte: {other}"
            ))),
        }
    }
}

// ---------------------------------------------------------------------------
// CdcEvent -- in-memory accumulator (not persisted directly)
// ---------------------------------------------------------------------------

/// In-memory change event accumulated during a write transaction.
///
/// These are flushed to the CDC system table on commit.
pub(crate) struct CdcEvent {
    pub table_name: String,
    pub op: ChangeOp,
    pub key: Vec<u8>,
    pub new_value: Option<Vec<u8>>,
    pub old_value: Option<Vec<u8>>,
}

/// Where a guard that changes values of a table in place records them.
pub(crate) struct ChangeLog<'a> {
    pub events: &'a Mutex<Vec<CdcEvent>>,
    pub table_name: String,
}

impl ChangeLog<'_> {
    pub(crate) fn record_update(&self, key: Vec<u8>, old_value: Vec<u8>, new_value: Vec<u8>) {
        self.events.lock().push(CdcEvent {
            table_name: self.table_name.clone(),
            op: ChangeOp::Update,
            key,
            new_value: Some(new_value),
            old_value: Some(old_value),
        });
    }
}

/// The change of a value that is still being written. The event has everything else.
pub(crate) struct PendingChange<'a> {
    pub events: &'a Mutex<Vec<CdcEvent>>,
    pub event: CdcEvent,
}

impl PendingChange<'_> {
    pub(crate) fn record(self, new_value: Vec<u8>) {
        let Self { events, mut event } = self;
        event.new_value = Some(new_value);
        events.lock().push(event);
    }
}

// ---------------------------------------------------------------------------
// CdcKey -- system table key (fixed-width, 12 bytes)
// ---------------------------------------------------------------------------

/// Key for the CDC log system table.
///
/// Encoded as 12 bytes big-endian: `[transaction_id: u64][sequence: u32]`.
/// Big-endian ensures lexicographic byte order matches numeric order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CdcKey {
    pub transaction_id: u64,
    pub sequence: u32,
}

impl CdcKey {
    pub const SERIALIZED_SIZE: usize = 12;

    pub fn new(transaction_id: u64, sequence: u32) -> Self {
        Self {
            transaction_id,
            sequence,
        }
    }

    #[allow(clippy::big_endian_bytes)]
    pub(crate) fn to_be_bytes(self) -> [u8; Self::SERIALIZED_SIZE] {
        let mut buf = [0u8; Self::SERIALIZED_SIZE];
        buf[..8].copy_from_slice(&self.transaction_id.to_be_bytes());
        buf[8..12].copy_from_slice(&self.sequence.to_be_bytes());
        buf
    }

    #[allow(clippy::big_endian_bytes)]
    pub(crate) fn from_be_bytes(data: &[u8]) -> Self {
        debug_assert!(
            data.len() >= Self::SERIALIZED_SIZE,
            "CdcKey::from_be_bytes: truncated data ({} < {})",
            data.len(),
            Self::SERIALIZED_SIZE,
        );
        if data.len() < Self::SERIALIZED_SIZE {
            return Self {
                transaction_id: 0,
                sequence: 0,
            };
        }
        let transaction_id = u64::from_be_bytes([
            data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
        ]);
        let sequence = u32::from_be_bytes([data[8], data[9], data[10], data[11]]);
        Self {
            transaction_id,
            sequence,
        }
    }
}

impl PartialOrd for CdcKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CdcKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.transaction_id
            .cmp(&other.transaction_id)
            .then(self.sequence.cmp(&other.sequence))
    }
}

impl Value for CdcKey {
    type SelfType<'a>
        = CdcKey
    where
        Self: 'a;
    type AsBytes<'a>
        = [u8; CdcKey::SERIALIZED_SIZE]
    where
        Self: 'a;

    fn fixed_width() -> Option<usize> {
        Some(Self::SERIALIZED_SIZE)
    }

    fn from_bytes<'a>(data: &'a [u8]) -> Self::SelfType<'a>
    where
        Self: 'a,
    {
        Self::from_be_bytes(data)
    }

    fn as_bytes<'a, 'b: 'a>(value: &'a Self::SelfType<'b>) -> Self::AsBytes<'a>
    where
        Self: 'b,
    {
        value.to_be_bytes()
    }

    fn type_name() -> TypeName {
        TypeName::internal("redb::cdc::CdcKey")
    }
}

impl Key for CdcKey {
    fn compare(data1: &[u8], data2: &[u8]) -> Ordering {
        // Big-endian serialization means raw byte comparison is correct.
        let len = Self::SERIALIZED_SIZE.min(data1.len()).min(data2.len());
        data1[..len]
            .cmp(&data2[..len])
            .then_with(|| data1.len().cmp(&data2.len()))
    }
}

// ---------------------------------------------------------------------------
// CdcRecord -- system table value (variable-width)
// ---------------------------------------------------------------------------

const NONE_SENTINEL: u32 = u32::MAX;

/// Magic byte identifying a versioned CDC record. Chosen to be > 2 (outside
/// the valid `ChangeOp` discriminant range) so that legacy v0 records --
/// which start directly with an op byte (0, 1, or 2) -- can be distinguished.
const CDC_FORMAT_MAGIC: u8 = 0xCD;

/// Current CDC record format version.
const CDC_FORMAT_VERSION: u8 = 1;

/// Serialized CDC change record stored in the system table.
///
/// Binary layout (v1, current):
/// ```text
/// [CDC_FORMAT_MAGIC: u8 = 0xCD][version: u8 = 1]
/// [op: u8]
/// [table_name_len: u16 LE][table_name: N bytes]
/// [key_len: u32 LE][key: N bytes]
/// [new_val_len: u32 LE][new_val: N bytes]    -- 0xFFFFFFFF if None
/// [old_val_len: u32 LE][old_val: N bytes]    -- 0xFFFFFFFF if None
/// ```
///
/// Legacy (v0) records omit the magic+version header and start directly with
/// the `op` byte. The deserializer distinguishes the two: if the first byte
/// equals `CDC_FORMAT_MAGIC` it is a versioned record, otherwise legacy.
#[derive(Clone)]
pub struct CdcRecord {
    pub op: ChangeOp,
    pub table_name: String,
    pub key: Vec<u8>,
    pub new_value: Option<Vec<u8>>,
    pub old_value: Option<Vec<u8>>,
}

impl fmt::Debug for CdcRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CdcRecord")
            .field("op", &self.op)
            .field("table_name", &self.table_name)
            .field("key", &self.key)
            .field("new_value", &self.new_value)
            .field("old_value", &self.old_value)
            .finish()
    }
}

impl CdcRecord {
    pub(crate) fn from_event(event: &CdcEvent) -> Result<Self, StorageError> {
        if u16::try_from(event.table_name.len()).is_err() {
            return Err(StorageError::format_error(format!(
                "CDC table_name exceeds u16::MAX bytes ({})",
                event.table_name.len()
            )));
        }
        if event.key.len() >= NONE_SENTINEL as usize {
            return Err(StorageError::format_error(format!(
                "CDC key exceeds maximum serializable length ({})",
                event.key.len()
            )));
        }
        if event
            .new_value
            .as_ref()
            .is_some_and(|v| v.len() >= NONE_SENTINEL as usize)
        {
            return Err(StorageError::format_error(format!(
                "CDC new_value exceeds maximum serializable length ({})",
                event.new_value.as_ref().unwrap().len()
            )));
        }
        if event
            .old_value
            .as_ref()
            .is_some_and(|v| v.len() >= NONE_SENTINEL as usize)
        {
            return Err(StorageError::format_error(format!(
                "CDC old_value exceeds maximum serializable length ({})",
                event.old_value.as_ref().unwrap().len()
            )));
        }
        Ok(Self {
            op: event.op,
            table_name: event.table_name.clone(),
            key: event.key.clone(),
            new_value: event.new_value.clone(),
            old_value: event.old_value.clone(),
        })
    }

    pub(crate) fn serialized_size(&self) -> usize {
        2 // magic + version
        + 1 // op
        + 2 + self.table_name.len() // table_name_len + table_name
        + 4 + self.key.len() // key_len + key
        + 4 + self.new_value.as_ref().map_or(0, Vec::len) // new_val_len + new_val
        + 4 + self.old_value.as_ref().map_or(0, Vec::len) // old_val_len + old_val
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.serialized_size());

        buf.push(CDC_FORMAT_MAGIC);
        buf.push(CDC_FORMAT_VERSION);
        buf.push(self.op as u8);

        let name_len = u16::try_from(self.table_name.len()).unwrap_or(u16::MAX);
        buf.extend_from_slice(&name_len.to_le_bytes());
        buf.extend_from_slice(&self.table_name.as_bytes()[..usize::from(name_len)]);

        let key_len = u32::try_from(self.key.len()).unwrap_or(NONE_SENTINEL - 1);
        buf.extend_from_slice(&key_len.to_le_bytes());
        buf.extend_from_slice(&self.key[..key_len as usize]);

        match &self.new_value {
            Some(v) => {
                let len = u32::try_from(v.len()).unwrap_or(NONE_SENTINEL - 1);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&v[..len as usize]);
            }
            None => {
                buf.extend_from_slice(&NONE_SENTINEL.to_le_bytes());
            }
        }

        match &self.old_value {
            Some(v) => {
                let len = u32::try_from(v.len()).unwrap_or(NONE_SENTINEL - 1);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&v[..len as usize]);
            }
            None => {
                buf.extend_from_slice(&NONE_SENTINEL.to_le_bytes());
            }
        }

        buf
    }

    pub fn deserialize(data: &[u8]) -> Result<Self, StorageError> {
        let mut pos = 0;

        if data.is_empty() {
            return Err(StorageError::format_error("CDC record is empty"));
        }

        // Detect format: if first byte is the magic, this is a versioned
        // record. Otherwise it is a legacy v0 record whose first byte is the
        // op discriminant (0, 1, or 2).
        if data[pos] == CDC_FORMAT_MAGIC {
            pos += 1; // skip magic
            if pos >= data.len() {
                return Err(StorageError::format_error(
                    "CDC record truncated at version byte",
                ));
            }
            let version = data[pos];
            pos += 1;
            if version != CDC_FORMAT_VERSION {
                return Err(StorageError::format_error(format!(
                    "unsupported CDC record version {version} (expected {CDC_FORMAT_VERSION})"
                )));
            }
        }

        if pos >= data.len() {
            return Err(StorageError::format_error(
                "CDC record truncated at op byte",
            ));
        }
        let op = ChangeOp::from_u8(data[pos])?;
        pos += 1;

        if pos + 2 > data.len() {
            return Err(StorageError::format_error(
                "CDC record truncated at table name length",
            ));
        }
        let name_len = u16::from_le_bytes(data[pos..pos + 2].try_into().map_err(|_| {
            StorageError::format_error("CDC record: invalid table name length bytes")
        })?);
        pos += 2;
        if pos
            .checked_add(usize::from(name_len))
            .is_none_or(|end| end > data.len())
        {
            return Err(StorageError::format_error(
                "CDC record truncated at table name",
            ));
        }
        let table_name =
            String::from_utf8_lossy(&data[pos..pos + usize::from(name_len)]).into_owned();
        pos += usize::from(name_len);

        if pos + 4 > data.len() {
            return Err(StorageError::format_error(
                "CDC record truncated at key length",
            ));
        }
        let key_len = u32::from_le_bytes(
            data[pos..pos + 4]
                .try_into()
                .map_err(|_| StorageError::format_error("CDC record: invalid key length bytes"))?,
        );
        pos += 4;
        if pos
            .checked_add(key_len as usize)
            .is_none_or(|end| end > data.len())
        {
            return Err(StorageError::format_error(
                "CDC record truncated at key data",
            ));
        }
        let key = data[pos..pos + key_len as usize].to_vec();
        pos += key_len as usize;

        if pos + 4 > data.len() {
            return Err(StorageError::format_error(
                "CDC record truncated at new value length",
            ));
        }
        let new_val_len = u32::from_le_bytes(data[pos..pos + 4].try_into().map_err(|_| {
            StorageError::format_error("CDC record: invalid new value length bytes")
        })?);
        pos += 4;
        let new_value = if new_val_len == NONE_SENTINEL {
            None
        } else {
            if pos
                .checked_add(new_val_len as usize)
                .is_none_or(|end| end > data.len())
            {
                return Err(StorageError::format_error(
                    "CDC record truncated at new value data",
                ));
            }
            let v = data[pos..pos + new_val_len as usize].to_vec();
            pos += new_val_len as usize;
            Some(v)
        };

        if pos + 4 > data.len() {
            return Err(StorageError::format_error(
                "CDC record truncated at old value length",
            ));
        }
        let old_val_len = u32::from_le_bytes(data[pos..pos + 4].try_into().map_err(|_| {
            StorageError::format_error("CDC record: invalid old value length bytes")
        })?);
        pos += 4;
        let old_value = if old_val_len == NONE_SENTINEL {
            None
        } else {
            if pos
                .checked_add(old_val_len as usize)
                .is_none_or(|end| end > data.len())
            {
                return Err(StorageError::format_error(
                    "CDC record truncated at old value data",
                ));
            }
            let v = data[pos..pos + old_val_len as usize].to_vec();
            let _ = pos + old_val_len as usize; // last field
            Some(v)
        };

        Ok(Self {
            op,
            table_name,
            key,
            new_value,
            old_value,
        })
    }
}

impl Value for CdcRecord {
    type SelfType<'a>
        = CdcRecord
    where
        Self: 'a;
    type AsBytes<'a>
        = Vec<u8>
    where
        Self: 'a;

    fn fixed_width() -> Option<usize> {
        None
    }

    fn from_bytes<'a>(data: &'a [u8]) -> Self::SelfType<'a>
    where
        Self: 'a,
    {
        match Self::deserialize(data) {
            Ok(record) => record,
            Err(_) => CdcRecord {
                op: ChangeOp::Corrupted,
                table_name: String::new(),
                key: Vec::new(),
                new_value: None,
                old_value: None,
            },
        }
    }

    fn as_bytes<'a, 'b: 'a>(value: &'a Self::SelfType<'b>) -> Self::AsBytes<'a>
    where
        Self: 'b,
    {
        value.serialize()
    }

    fn type_name() -> TypeName {
        TypeName::internal("redb::cdc::CdcRecord")
    }
}

// ---------------------------------------------------------------------------
// ChangeStream -- public query result type
// ---------------------------------------------------------------------------

/// A single change record from the CDC log, returned by
/// [`ReadTransaction::read_cdc_since()`](crate::ReadTransaction::read_cdc_since).
#[derive(Debug, Clone)]
pub struct ChangeStream {
    /// Transaction that produced this change.
    pub transaction_id: u64,
    /// Sequence number within the transaction (0-based).
    pub sequence: u32,
    /// Type of mutation.
    pub op: ChangeOp,
    /// Name of the table that was modified.
    pub table_name: String,
    /// Serialized key bytes.
    pub key: Vec<u8>,
    /// Serialized new value bytes (`None` for [`ChangeOp::Delete`]).
    pub new_value: Option<Vec<u8>>,
    /// Serialized old value bytes (`None` for [`ChangeOp::Insert`]).
    pub old_value: Option<Vec<u8>>,
}

impl ChangeStream {
    pub(crate) fn from_key_record(key: CdcKey, record: CdcRecord) -> Self {
        Self {
            transaction_id: key.transaction_id,
            sequence: key.sequence,
            op: record.op,
            table_name: record.table_name,
            key: record.key,
            new_value: record.new_value,
            old_value: record.old_value,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A declared length near `u32::MAX` must be reported as a truncated
    /// record, never panic. The bounds checks are written as
    /// `pos.checked_add(len)` because `pos + len` wraps on 32-bit targets
    /// (wasm32 / WASI), which would let the guard pass and push the failure
    /// into the slice index as a panic instead of a `StorageError`.
    #[test]
    fn deserialize_rejects_length_that_would_overflow_pointer_width() {
        // Legacy v0 record: op byte, then u16 table-name length, then name.
        let mut rec = Vec::new();
        rec.push(0u8); // op discriminant
        rec.extend_from_slice(&1u16.to_le_bytes()); // name_len = 1
        rec.push(b't'); // table name
        rec.extend_from_slice(&(u32::MAX - 1).to_le_bytes()); // key_len, absurd
        // No key bytes follow -- the record is truncated.

        let result = CdcRecord::deserialize(&rec);
        assert!(
            result.is_err(),
            "a record declaring a near-u32::MAX key length must be rejected, got {result:?}"
        );
    }

    #[test]
    fn deserialize_rejects_oversized_table_name_length() {
        let mut rec = Vec::new();
        rec.push(0u8); // op discriminant
        rec.extend_from_slice(&u16::MAX.to_le_bytes()); // name_len, absurd
        // No name bytes follow.

        assert!(
            CdcRecord::deserialize(&rec).is_err(),
            "a record declaring a u16::MAX table name length must be rejected"
        );
    }

    #[test]
    fn cdc_key_round_trip() {
        let key = CdcKey::new(42, 7);
        let bytes = key.to_be_bytes();
        let decoded = CdcKey::from_be_bytes(&bytes);
        assert_eq!(key, decoded);
    }

    #[test]
    fn cdc_key_ordering() {
        let a = CdcKey::new(1, 0);
        let b = CdcKey::new(1, 1);
        let c = CdcKey::new(2, 0);
        assert!(a < b);
        assert!(b < c);

        // Big-endian: raw byte comparison matches numeric ordering
        let ab = a.to_be_bytes();
        let bb = b.to_be_bytes();
        let cb = c.to_be_bytes();
        assert_eq!(CdcKey::compare(&ab, &bb), core::cmp::Ordering::Less);
        assert_eq!(CdcKey::compare(&bb, &cb), core::cmp::Ordering::Less);
    }

    #[test]
    fn cdc_key_be_ordering_across_byte_boundary() {
        // Regression: LE encoding caused txn_id=256 to sort before txn_id=1
        let small = CdcKey::new(1, 0);
        let large = CdcKey::new(256, 0);
        let sb = small.to_be_bytes();
        let lb = large.to_be_bytes();
        assert_eq!(CdcKey::compare(&sb, &lb), core::cmp::Ordering::Less);
        // Also verify raw lexicographic order is correct
        assert!(sb < lb);
    }

    #[test]
    fn cdc_record_round_trip_insert() {
        let record = CdcRecord {
            op: ChangeOp::Insert,
            table_name: String::from("my_table"),
            key: vec![1, 2, 3],
            new_value: Some(vec![4, 5, 6]),
            old_value: None,
        };
        let bytes = record.serialize();
        let decoded = CdcRecord::deserialize(&bytes).unwrap();
        assert_eq!(decoded.op, ChangeOp::Insert);
        assert_eq!(decoded.table_name, "my_table");
        assert_eq!(decoded.key, vec![1, 2, 3]);
        assert_eq!(decoded.new_value, Some(vec![4, 5, 6]));
        assert!(decoded.old_value.is_none());
    }

    #[test]
    fn cdc_record_round_trip_update() {
        let record = CdcRecord {
            op: ChangeOp::Update,
            table_name: String::from("t"),
            key: vec![10],
            new_value: Some(vec![20]),
            old_value: Some(vec![30]),
        };
        let bytes = record.serialize();
        let decoded = CdcRecord::deserialize(&bytes).unwrap();
        assert_eq!(decoded.op, ChangeOp::Update);
        assert_eq!(decoded.new_value, Some(vec![20]));
        assert_eq!(decoded.old_value, Some(vec![30]));
    }

    #[test]
    fn cdc_record_round_trip_delete() {
        let record = CdcRecord {
            op: ChangeOp::Delete,
            table_name: String::from("x"),
            key: vec![99],
            new_value: None,
            old_value: Some(vec![100]),
        };
        let bytes = record.serialize();
        let decoded = CdcRecord::deserialize(&bytes).unwrap();
        assert_eq!(decoded.op, ChangeOp::Delete);
        assert!(decoded.new_value.is_none());
        assert_eq!(decoded.old_value, Some(vec![100]));
    }

    #[test]
    fn cdc_record_empty_values() {
        let record = CdcRecord {
            op: ChangeOp::Insert,
            table_name: String::new(),
            key: vec![],
            new_value: Some(vec![]),
            old_value: None,
        };
        let bytes = record.serialize();
        let decoded = CdcRecord::deserialize(&bytes).unwrap();
        assert_eq!(decoded.table_name, "");
        assert!(decoded.key.is_empty());
        assert_eq!(decoded.new_value, Some(vec![]));
    }

    #[test]
    fn cdc_change_op_invalid_discriminant() {
        let err = ChangeOp::from_u8(255).unwrap_err();
        match err {
            crate::error::StorageError::FormatError { detail } => {
                assert!(detail.contains("invalid ChangeOp discriminant"));
            }
            other => panic!("expected StorageError::FormatError, got: {other:?}"),
        }
    }

    #[test]
    fn cdc_record_deserialize_empty_data() {
        let err = CdcRecord::deserialize(&[]).unwrap_err();
        match err {
            crate::error::StorageError::FormatError { detail } => {
                assert!(detail.contains("empty"));
            }
            other => panic!("expected StorageError::FormatError, got: {other:?}"),
        }
    }

    #[test]
    fn cdc_record_deserialize_invalid_op() {
        let record = CdcRecord {
            op: ChangeOp::Insert,
            table_name: String::from("t"),
            key: vec![1],
            new_value: None,
            old_value: None,
        };
        let mut bytes = record.serialize();
        // Corrupt the op byte
        bytes[0] = 99;
        let err = CdcRecord::deserialize(&bytes).unwrap_err();
        match err {
            crate::error::StorageError::FormatError { detail } => {
                assert!(detail.contains("invalid ChangeOp discriminant"));
            }
            other => panic!("expected StorageError::FormatError, got: {other:?}"),
        }
    }
}
