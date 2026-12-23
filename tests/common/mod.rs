//! A disk that can lose power, for tests.

use shodh_redb::{BackendError, StorageBackend};
use std::io;
use std::sync::{Arc, Mutex};

const SECTOR: usize = 512;

#[derive(Clone)]
enum Op {
    Write(u64, Vec<u8>),
    SetLen(u64),
    Sync,
}

#[derive(Default)]
struct DiskState {
    /// What the disk contained before the first operation
    initial: Vec<u8>,
    /// What reads return
    current: Vec<u8>,
    log: Vec<Op>,
    remaining: Option<usize>,
}

/// What a power cut does to the operations since the last sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// All survive, as if only the process had been killed
    Nothing,
    /// None survive
    Everything,
    /// Any of them may be missing, in whole or in part, also if later ones
    /// survive. This includes changes of the length.
    Random(u64),
}

#[derive(Clone)]
pub struct Disk(Arc<Mutex<DiskState>>);

impl std::fmt::Debug for Disk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Disk").finish_non_exhaustive()
    }
}

fn write(bytes: &mut Vec<u8>, offset: usize, data: &[u8]) {
    // The length change before this write may have been lost
    if bytes.len() < offset + data.len() {
        bytes.resize(offset + data.len(), 0);
    }
    bytes[offset..offset + data.len()].copy_from_slice(data);
}

fn apply(bytes: &mut Vec<u8>, op: &Op) {
    match op {
        Op::Write(offset, data) => write(bytes, usize::try_from(*offset).unwrap(), data),
        Op::SetLen(len) => bytes.resize(usize::try_from(*len).unwrap(), 0),
        Op::Sync => {}
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) % n
    }
}

/// Goes through the operations of a disk, to cut the power after each of them.
pub struct PowerCuts {
    log: Vec<Op>,
    position: usize,
    /// What reads would return
    current: Vec<u8>,
    /// What is certain to survive
    durable: Vec<u8>,
    /// The operations before this are durable
    synced: usize,
}

impl Disk {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self(Arc::new(Mutex::new(DiskState {
            initial: bytes.clone(),
            current: bytes,
            ..DiskState::default()
        })))
    }

    /// Fail every write, sync and length change after the next `operations`.
    pub fn cut_power_after(&self, operations: usize) {
        self.0.lock().unwrap().remaining = Some(operations);
    }

    /// The number of writes, syncs and length changes so far.
    pub fn operations(&self) -> usize {
        self.0.lock().unwrap().log.len()
    }

    /// What is on the disk if it loses power now.
    pub fn after_power_cut(&self, loss: Loss) -> Vec<u8> {
        let mut cuts = self.power_cuts();
        cuts.advance_to(cuts.log.len());
        cuts.image(loss)
    }

    pub fn power_cuts(&self) -> PowerCuts {
        let disk = self.0.lock().unwrap();
        PowerCuts {
            log: disk.log.clone(),
            position: 0,
            current: disk.initial.clone(),
            durable: disk.initial.clone(),
            synced: 0,
        }
    }

    fn run(&self, op: Op) -> Result<(), BackendError> {
        let mut disk = self.0.lock().unwrap();
        match &mut disk.remaining {
            Some(0) => return Err(io::Error::other("no power").into()),
            Some(remaining) => *remaining -= 1,
            None => {}
        }
        apply(&mut disk.current, &op);
        disk.log.push(op);
        Ok(())
    }
}

impl PowerCuts {
    /// Go forward to where the first `operations` operations have been done.
    pub fn advance_to(&mut self, operations: usize) {
        assert!(operations >= self.position);
        for i in self.position..operations {
            if matches!(self.log[i], Op::Sync) {
                for op in &self.log[self.synced..i] {
                    apply(&mut self.durable, op);
                }
                self.synced = i + 1;
            }
            apply(&mut self.current, &self.log[i]);
        }
        self.position = operations;
    }

    /// What is on the disk after losing power here.
    ///
    /// Reordering needs no case of its own: an older write that reaches the disk
    /// after a newer one gives the same result as losing the newer one.
    pub fn image(&self, loss: Loss) -> Vec<u8> {
        let mut bytes = self.durable.clone();
        let mut random = match loss {
            Loss::Nothing => return self.current.clone(),
            Loss::Everything => return bytes,
            Loss::Random(seed) => Random(seed),
        };
        // From almost nothing being lost to almost everything
        let lost_percent = [5, 30, 60, 95][usize::try_from(random.below(4)).unwrap()];
        for op in &self.log[self.synced..self.position] {
            if random.below(100) < lost_percent {
                continue;
            }
            match op {
                // Devices write whole sectors, in any order
                Op::Write(offset, data) if random.below(4) == 0 => {
                    let offset = usize::try_from(*offset).unwrap();
                    let mut start = 0;
                    while start < data.len() {
                        let end = data.len().min(start + SECTOR - (offset + start) % SECTOR);
                        if random.below(2) == 0 {
                            write(&mut bytes, offset + start, &data[start..end]);
                        }
                        start = end;
                    }
                }
                op => apply(&mut bytes, op),
            }
        }
        bytes
    }
}

impl StorageBackend for Disk {
    fn len(&self) -> Result<u64, BackendError> {
        Ok(self.0.lock().unwrap().current.len() as u64)
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        let start = usize::try_from(offset).unwrap();
        let disk = self.0.lock().unwrap();
        let data = disk
            .current
            .get(start..start + out.len())
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        out.copy_from_slice(data);
        Ok(())
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.run(Op::SetLen(len))
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        self.run(Op::Sync)
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.run(Op::Write(offset, data.to_vec()))
    }
}
