use super::hardware::{FlashGeometry, FlashHardware};
use super::{invalid_input, other_error};
use crate::compat::Mutex;
use crate::error::BackendError;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::{Debug, Formatter};
use core::ops::Range;
use embedded_storage::nor_flash::{NorFlash, NorFlashError};

/// A range of any NOR flash that has an [`embedded-storage`](embedded_storage)
/// driver, for use with [`FlashBackend`](super::FlashBackend).
///
/// Drivers exist for the internal flash of most microcontrollers, such as
/// ESP32, RP2040, STM32 and nRF, and for external SPI flash chips.
///
/// ```rust,ignore
/// // The partition or the part of the chip that is reserved for the database
/// let flash = NorFlashRange::new(driver, 0x21_0000..0x31_0000, 100_000)?;
/// let db = Builder::new().create_with_backend(FlashBackend::mount(flash)?)?;
/// ```
pub struct NorFlashRange<F> {
    flash: Mutex<F>,
    start: u32,
    geometry: FlashGeometry,
}

impl<F> Debug for NorFlashRange<F> {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NorFlashRange")
            .field("start", &self.start)
            .field("geometry", &self.geometry)
            .finish_non_exhaustive()
    }
}

impl<F: NorFlash> NorFlashRange<F> {
    /// What most flash chips program at once. Larger writes are split.
    const PROGRAM_SIZE: usize = 256;

    /// Use the bytes in `range` of `flash`. Nothing else is read or written.
    ///
    /// `max_erase_cycles` is the endurance of one sector according to the data
    /// sheet, commonly 100,000 for external and 10,000 for internal flash.
    ///
    /// # Errors
    ///
    /// Fails if the range is not aligned to the sectors of the flash or lies
    /// outside of it.
    pub fn new(
        flash: F,
        range: Range<u32>,
        max_erase_cycles: u32,
    ) -> core::result::Result<Self, BackendError> {
        let erase_block_size = u32::try_from(F::ERASE_SIZE)
            .ok()
            .filter(|size| *size > 0)
            .ok_or_else(|| invalid_input("unsupported flash sector size"))?;
        if range.start % erase_block_size != 0 || range.end % erase_block_size != 0 {
            return Err(invalid_input("flash range is not aligned to sectors"));
        }
        if range.is_empty() || range.end as usize > flash.capacity() {
            return Err(invalid_input("flash range is empty or outside of the chip"));
        }
        // A multiple of the smallest unit that can be written, but no more
        // than a sector.
        let program_size = Self::PROGRAM_SIZE.max(F::WRITE_SIZE).min(F::ERASE_SIZE);
        if F::WRITE_SIZE == 0 || program_size % F::WRITE_SIZE != 0 {
            return Err(invalid_input("unsupported flash write size"));
        }
        Ok(Self {
            flash: Mutex::new(flash),
            start: range.start,
            geometry: FlashGeometry {
                erase_block_size,
                write_page_size: u32::try_from(program_size)
                    .map_err(|_| invalid_input("unsupported flash write size"))?,
                total_blocks: (range.end - range.start) / erase_block_size,
                max_erase_cycles,
            },
        })
    }

    /// Translate a range within this device to one on the chip.
    fn locate(&self, offset: u64, len: usize) -> core::result::Result<u32, BackendError> {
        let end = offset.checked_add(len as u64);
        if end.is_none_or(|end| end > self.geometry.total_capacity()) {
            return Err(invalid_input("access outside of the flash range"));
        }
        u32::try_from(offset)
            .ok()
            .and_then(|offset| offset.checked_add(self.start))
            .ok_or_else(|| invalid_input("access outside of the flash range"))
    }
}

fn device_error<E: NorFlashError>(operation: &str, error: &E) -> BackendError {
    other_error(&format!("flash {operation} failed: {:?}", error.kind()))
}

impl<F: NorFlash + Send + 'static> FlashHardware for NorFlashRange<F> {
    fn read(&self, offset: u64, buf: &mut [u8]) -> core::result::Result<(), BackendError> {
        let address = self.locate(offset, buf.len())?;
        let unit = F::READ_SIZE.max(1);
        // Less than a unit, and the address is a u32
        let skip = address as usize % unit;
        #[allow(clippy::cast_possible_truncation)]
        let start = address - skip as u32;
        let mut flash = self.flash.lock();
        if skip == 0 && buf.len() % unit == 0 {
            return flash
                .read(address, buf)
                .map_err(|e| device_error("read", &e));
        }
        // The driver only reads whole units, so read more and copy a part
        let mut aligned: Vec<u8> = vec![0; (skip + buf.len()).next_multiple_of(unit)];
        flash
            .read(start, &mut aligned)
            .map_err(|e| device_error("read", &e))?;
        buf.copy_from_slice(&aligned[skip..skip + buf.len()]);
        Ok(())
    }

    fn write_page(&self, offset: u64, data: &[u8]) -> core::result::Result<(), BackendError> {
        let address = self.locate(offset, data.len())?;
        self.flash
            .lock()
            .write(address, data)
            .map_err(|e| device_error("write", &e))
    }

    fn erase_block(&self, block_index: u32) -> core::result::Result<(), BackendError> {
        let size = self.geometry.erase_block_size;
        let address = self.locate(u64::from(block_index) * u64::from(size), size as usize)?;
        self.flash
            .lock()
            .erase(address, address + size)
            .map_err(|e| device_error("erase", &e))
    }

    fn is_bad_block(&self, _block_index: u32) -> core::result::Result<bool, BackendError> {
        // NOR flash has no factory-marked blocks. Blocks that fail later are
        // recorded by the translation layer.
        Ok(false)
    }

    fn mark_bad_block(&self, _block_index: u32) -> core::result::Result<(), BackendError> {
        Ok(())
    }

    fn geometry(&self) -> FlashGeometry {
        self.geometry
    }

    fn sync(&self) -> core::result::Result<(), BackendError> {
        // Drivers return once the chip has finished
        Ok(())
    }
}
