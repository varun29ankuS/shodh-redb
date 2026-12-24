#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use redb::{Database, TableDefinition, VerifyLevel};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::OnceLock;

const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("table");
const HEADER_SIZE: usize = 320;

#[derive(Arbitrary, Debug)]
enum Input {
    /// Any files
    Raw { full: Vec<u8>, delta: Vec<u8> },
    /// A valid header and hash, but any content
    Runs {
        grow: u16,
        runs: Vec<(u32, Vec<u8>)>,
    },
    /// A full backup with some damage
    Damaged { changes: Vec<(u32, u8)> },
}

fn full_backup() -> &'static [u8] {
    static BACKUP: OnceLock<Vec<u8>> = OnceLock::new();
    BACKUP.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path().join("database")).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(TABLE).unwrap();
            for key in 0..200 {
                table.insert(&key, [1; 100].as_slice()).unwrap();
            }
        }
        txn.commit().unwrap();
        let path = dir.path().join("full");
        db.backup(&path).unwrap();
        std::fs::read(path).unwrap()
    })
}

fn must_be_valid(path: &Path) {
    let report = Database::verify_backup(path, VerifyLevel::Pages).unwrap();
    assert!(report.valid, "{report:?}");
}

// A damaged backup must be an error, not a panic, and never be restored.
fuzz_target!(|input: Input| {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    let restored = path("restored");
    let (full, delta) = match input {
        Input::Raw { full, delta } => (full, delta),
        Input::Runs { grow, runs } => {
            let full = full_backup().to_vec();
            let mut delta = b"shdbincr\x01\0\0\0\0\0\0\0".to_vec();
            delta.extend(&full[..HEADER_SIZE]);
            delta.extend((full.len() as u64).to_le_bytes());
            delta.extend((full.len() as u64 + u64::from(grow)).to_le_bytes());
            for (offset, data) in runs {
                delta.extend(u64::from(offset).to_le_bytes());
                delta.extend((data.len() as u32).to_le_bytes());
                delta.extend(data);
            }
            delta.extend(u64::MAX.to_le_bytes());
            delta.extend(0u32.to_le_bytes());
            let hash = Sha256::digest(&delta);
            delta.extend(&hash[..]);
            (full, delta)
        }
        Input::Damaged { changes } => {
            let mut full = full_backup().to_vec();
            for (offset, value) in changes {
                let offset = offset as usize % full.len();
                full[offset] = value;
            }
            (full, vec![])
        }
    };
    std::fs::write(path("full"), full).unwrap();
    std::fs::write(path("delta"), delta).unwrap();
    if Database::restore_incremental(path("full"), path("delta"), &restored).is_ok() {
        must_be_valid(&restored);
    }
    if Database::restore_backup(path("full"), &restored).is_ok() {
        must_be_valid(&restored);
    }
});
