#[cfg(test)]
use crate::compat::HashSet;
#[cfg(feature = "std")]
use crate::tree_store::PageNumber;
use crate::tree_store::page_store::bitmap::BtreeBitmap;
use crate::tree_store::page_store::page_manager::MAX_MAX_PAGE_ORDER;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::min;
use core::mem::size_of;

const MAX_ORDER_OFFSET: usize = 0;
const PADDING: usize = 3;
const NUM_PAGES_OFFSET: usize = MAX_ORDER_OFFSET + size_of::<u8>() + PADDING;
const FREE_END_OFFSETS: usize = NUM_PAGES_OFFSET + size_of::<u32>();

pub(super) fn calculate_usable_order(pages: u32) -> u8 {
    if pages == 0 {
        return 0;
    }
    let max_order = (32 - pages.leading_zeros() - 1).try_into().unwrap();
    min(MAX_MAX_PAGE_ORDER, max_order)
}

fn next_higher_order(page_number: u32) -> u32 {
    page_number / 2
}

fn buddy_page(page_number: u32) -> u32 {
    page_number ^ 1
}

// Handles allocation of dynamically sized pages, supports pages of up to page_size * 2^max_order bytes
//
// Pages are marked free at only a single order, and it must always be the largest order
pub(crate) struct BuddyAllocator {
    free: Vec<BtreeBitmap>,
    len: u32,
    max_order: u8,
}

impl BuddyAllocator {
    pub(crate) fn new(num_pages: u32, max_page_capacity: u32) -> Self {
        let max_order = calculate_usable_order(max_page_capacity);

        let mut capacity_for_order = max_page_capacity;
        let mut pages_for_order = num_pages;
        let mut free = vec![];
        for _ in 0..=max_order {
            free.push(BtreeBitmap::new(pages_for_order, capacity_for_order));

            pages_for_order = next_higher_order(pages_for_order);
            capacity_for_order = next_higher_order(capacity_for_order);
        }

        // Mark the available pages, starting with the highest order
        let mut accounted_pages = 0;
        for order in (0..=max_order).rev() {
            let order_size = 2u32.pow(order.into());
            while accounted_pages + order_size <= num_pages {
                let page = accounted_pages / order_size;
                // SAFETY: bitmap was just created with matching capacity; indices are in-bounds
                free[order as usize].clear(page).unwrap();
                accounted_pages += order_size;
            }
        }
        // Greedy power-of-2 decomposition always accounts for exactly num_pages.
        debug_assert_eq!(accounted_pages, num_pages);

        Self {
            free,
            len: num_pages,
            max_order,
        }
    }

    pub(crate) fn xxh3_hash(&self) -> u128 {
        let mut result = 0;
        for x in &self.free {
            result ^= x.xxh3_hash();
        }

        result
    }

    // Data structure format:
    // max_order: u8
    // padding: 3 bytes
    // num_pages: u32
    // free_ends: array of u32, with ending offset for BtreeBitmap structure for the given order
    // ... BtreeBitmap structures
    pub(crate) fn to_vec(&self) -> crate::Result<Vec<u8>> {
        let mut result = vec![];
        result.push(self.max_order);
        result.extend([0u8; 3]);
        result.extend(self.len.to_le_bytes());

        let vecs: Vec<Vec<u8>> = self
            .free
            .iter()
            .map(|order| order.to_vec())
            .collect::<crate::Result<Vec<_>>>()?;

        let mut data_offset = result.len() + (self.max_order as usize + 1) * size_of::<u32>();
        let end_metadata = data_offset;
        for serialized in &vecs {
            data_offset += serialized.len();
            let offset_u32: u32 = u32::try_from(data_offset).map_err(|_| {
                crate::StorageError::Internal(
                    "BuddyAllocator serialized data exceeds u32 range".into(),
                )
            })?;
            result.extend(offset_u32.to_le_bytes());
        }
        // Metadata section is exactly (max_order + 1) u32 offsets; validated by construction.
        debug_assert_eq!(end_metadata, result.len());
        for serialized in &vecs {
            result.extend(serialized);
        }

        Ok(result)
    }

    pub(crate) fn from_bytes(data: &[u8]) -> Result<Self, crate::StorageError> {
        if data.len() < FREE_END_OFFSETS {
            return Err(crate::StorageError::Corrupted(
                "BuddyAllocator: buffer too small for header".into(),
            ));
        }
        let max_order = data[MAX_ORDER_OFFSET];
        // `max_order` is a u8 read straight off disk. `new()` derives it via
        // `calculate_usable_order`, which clamps to MAX_MAX_PAGE_ORDER, so a
        // larger value cannot come from this crate -- but nothing rejected one,
        // and it sizes both the offset table and the `free` vector. Every
        // `0..=self.max_order` loop and every `free[order]` index downstream
        // then works from a bound the rest of the page store does not share.
        if max_order > MAX_MAX_PAGE_ORDER {
            return Err(crate::StorageError::Corrupted(alloc::format!(
                "BuddyAllocator: max_order {max_order} exceeds the maximum {MAX_MAX_PAGE_ORDER}"
            )));
        }
        let num_pages = u32::from_le_bytes(
            data[NUM_PAGES_OFFSET..(NUM_PAGES_OFFSET + size_of::<u32>())]
                .try_into()
                .map_err(|_| {
                    crate::StorageError::Corrupted(
                        "BuddyAllocator: failed to read num_pages".into(),
                    )
                })?,
        );

        let mut metadata = FREE_END_OFFSETS;
        let mut data_start = FREE_END_OFFSETS + (max_order as usize + 1) * size_of::<u32>();

        let mut free = vec![];
        for _ in 0..=max_order {
            if metadata + size_of::<u32>() > data.len() {
                return Err(crate::StorageError::Corrupted(
                    "BuddyAllocator: truncated offset table".into(),
                ));
            }
            let data_end = u32::from_le_bytes(
                data[metadata..(metadata + size_of::<u32>())]
                    .try_into()
                    .map_err(|_| {
                        crate::StorageError::Corrupted(
                            "BuddyAllocator: failed to read offset".into(),
                        )
                    })?,
            ) as usize;
            if data_end > data.len() || data_start > data_end {
                return Err(crate::StorageError::Corrupted(
                    "BuddyAllocator: offset out of bounds".into(),
                ));
            }
            free.push(BtreeBitmap::from_bytes(&data[data_start..data_end])?);
            data_start = data_end;
            metadata += size_of::<u32>();
        }

        // `num_pages` is stored separately from the bitmaps it describes, so a
        // crafted file can disagree with them. `new()` builds order 0 with
        // exactly `num_pages` entries and halves for each higher order, so the
        // chain is checkable. Without this, `len()` reports a count the leaf
        // bitmap cannot back, and callers iterating `0..len()` read past it.
        match free.first() {
            Some(order_zero) if order_zero.len() == num_pages => {}
            Some(order_zero) => {
                return Err(crate::StorageError::Corrupted(alloc::format!(
                    "BuddyAllocator: num_pages {num_pages} does not match the order-0 bitmap                      length {}",
                    order_zero.len()
                )));
            }
            None => {
                return Err(crate::StorageError::Corrupted(
                    "BuddyAllocator: no order-0 bitmap".into(),
                ));
            }
        }
        for order in 1..free.len() {
            let expected = next_higher_order(free[order - 1].len());
            if free[order].len() != expected {
                return Err(crate::StorageError::Corrupted(alloc::format!(
                    "BuddyAllocator: order {order} has {} entries, expected {expected} to cover                      order {} with {} entries",
                    free[order].len(),
                    order - 1,
                    free[order - 1].len()
                )));
            }
        }

        Ok(Self {
            free,
            len: num_pages,
            max_order,
        })
    }

    // A page must be free at exactly one order -- see the type comment above.
    // Nothing enforces that on the way in: `from_bytes` reads the free bitmaps
    // straight off disk and checks only their framing. If the same physical
    // page is free at two orders, the allocator hands it out twice, and the
    // second caller gets a `PageMut` over bytes the first one is still
    // writing. A debug build trips the `open_dirty_pages` assertion in
    // `allocate_helper`; a release build has no assertion there and corrupts
    // the database silently. So this has to be checked before anything is
    // allocated from the state, not after.
    //
    // Each free block is expanded to order-0 granularity and accumulated. A
    // bit that is already claimed means two blocks cover the same page. Every
    // iteration of the inner loop either claims fresh bits or returns, so the
    // total work is bounded by `self.len` however large the on-disk orders
    // claim to be -- a crafted image cannot turn this into a long scan.
    pub(crate) fn check_free_orders_disjoint(&self) -> Result<(), crate::StorageError> {
        let mut claimed = vec![0u64; (self.len as usize).div_ceil(64)];
        let len = u64::from(self.len);

        for (order, bitmap) in self.free.iter().enumerate() {
            let order = u32::try_from(order).map_err(|_| {
                crate::StorageError::Corrupted(alloc::format!(
                    "BuddyAllocator: order {order} is out of range"
                ))
            })?;
            // A block at this order spans 2^order pages. Past order 63 the
            // span is unrepresentable, and anything at or above order 32
            // already exceeds the u32 page space, so no free bit at such an
            // order can name a real block. Saturating keeps the range check
            // below as the single place that rejects them.
            let block_pages = 1u64.checked_shl(order).unwrap_or(u64::MAX);
            let bitmap_len = u64::from(bitmap.len());

            for (word_index, word) in bitmap.leaf_words().iter().enumerate() {
                let first_bit = (word_index as u64) * 64;
                if first_bit >= bitmap_len {
                    break;
                }
                // Bits past the bitmap's length are padding. `to_vec` leaves
                // them set, but a crafted image can zero them to invent free
                // pages, so mask them back to allocated rather than trusting
                // what is on disk.
                let live = bitmap_len - first_bit;
                let mask = if live >= 64 {
                    u64::MAX
                } else {
                    (1u64 << live) - 1
                };
                // A clear bit is a free page.
                let mut free_bits = !word & mask;

                while free_bits != 0 {
                    let bit = free_bits.trailing_zeros();
                    free_bits &= free_bits - 1;
                    let page = first_bit + u64::from(bit);

                    let start = page.checked_mul(block_pages);
                    let end = start.and_then(|start| start.checked_add(block_pages));
                    let (Some(start), Some(end)) = (start, end) else {
                        return Err(crate::StorageError::Corrupted(alloc::format!(
                            "BuddyAllocator: free page {page} at order {order} overflows the page space"
                        )));
                    };
                    if end > len {
                        return Err(crate::StorageError::Corrupted(alloc::format!(
                            "BuddyAllocator: free block {start}..{end} at order {order} extends past the {len} pages in the region"
                        )));
                    }
                    Self::claim_pages(&mut claimed, start, end, order)?;
                }
            }
        }

        Ok(())
    }

    // Marks `start..end` in the order-0 accumulator, rejecting any page that
    // some earlier block already claimed. Whole words at a time, so the cost
    // is proportional to the pages covered divided by 64 rather than to the
    // block count.
    fn claim_pages(
        claimed: &mut [u64],
        start: u64,
        end: u64,
        order: u32,
    ) -> Result<(), crate::StorageError> {
        let mut bit = start;
        while bit < end {
            // `end <= self.len` was checked by the caller and `claimed` holds
            // one word per 64 pages, so this index is in bounds.
            let word = (bit / 64) as usize;
            let offset = bit % 64;
            let span = min(64 - offset, end - bit);
            let mask = if span == 64 {
                u64::MAX
            } else {
                ((1u64 << span) - 1) << offset
            };

            if claimed[word] & mask != 0 {
                return Err(crate::StorageError::Corrupted(alloc::format!(
                    "BuddyAllocator: free block {start}..{end} at order {order} overlaps a page that is already free at another order"
                )));
            }
            claimed[word] |= mask;
            bit += span;
        }

        Ok(())
    }

    #[inline]
    pub(crate) fn highest_free_order(&self) -> Option<u8> {
        (0..=self.max_order)
            .rev()
            .find(|order| self.get_order_free(*order).has_unset())
    }

    pub(crate) fn count_allocated_pages(&self) -> u32 {
        self.len() - self.count_free_pages()
    }

    /// How many allocations of this order will succeed, if there are no others.
    pub(crate) fn count_free(&self, order: u8) -> u32 {
        (order..=self.max_order)
            .map(|free| self.get_order_free(free).count_unset() << (free - order))
            .sum()
    }

    pub(crate) fn count_free_pages(&self) -> u32 {
        let mut pages = 0;
        for order in 0..=self.max_order {
            pages += self.get_order_free(order).count_unset() * 2u32.pow(order.into());
        }
        pages
    }

    pub(crate) fn get_max_order(&self) -> u8 {
        self.max_order
    }

    fn find_free_order(&self, mut page: u32) -> Result<Option<u8>, crate::StorageError> {
        for order in 0..=self.max_order {
            if page < self.get_order_free(order).len() && !self.get_order_free(order).get(page)? {
                return Ok(Some(order));
            }
            page = next_higher_order(page);
        }
        Ok(None)
    }

    pub(crate) fn trailing_free_pages(&self) -> Result<u32, crate::StorageError> {
        let mut free_pages = 0;
        let mut next_page = self.len() - 1;
        while let Some(order) = self.find_free_order(next_page)? {
            let order_size = 2u32.pow(order.into());
            free_pages += order_size;
            if order_size > next_page {
                break;
            }
            next_page -= order_size;
        }

        Ok(free_pages)
    }

    #[cfg(feature = "std")]
    #[cfg_attr(not(debug_assertions), expect(dead_code))]
    #[cfg_attr(not(test), expect(clippy::unused_self))]
    #[cfg_attr(not(test), expect(unused_variables))]
    pub(crate) fn check_allocated_pages(&self, region: u32, allocated_pages: &[PageNumber]) {
        #[cfg(test)]
        // Check the result against the free index to be sure it matches
        {
            let mut free_check = HashSet::new();
            for i in 0..self.len() {
                if self.find_free_order(i).unwrap().is_none() {
                    free_check.insert(PageNumber::new(region, i, 0));
                }
            }

            let mut check_result = HashSet::new();
            for page in allocated_pages {
                check_result.extend(page.to_order0());
            }
            assert_eq!(free_check, check_result);
        }
    }

    pub(crate) fn len(&self) -> u32 {
        self.len
    }

    pub(crate) fn resize(&mut self, new_size: u32) -> Result<(), crate::StorageError> {
        self.debug_check_consistency();
        if new_size > self.len() {
            let mut processed_pages = self.len();
            let mut pages_for_order = new_size;
            for order in &mut self.free {
                order.resize(pages_for_order, true);
                pages_for_order = next_higher_order(pages_for_order);
            }
            // Align to the highest order possible
            while processed_pages < new_size {
                let order: u8 = processed_pages.trailing_zeros().try_into().unwrap();
                let order_size = 2u32.pow(order.into());
                let page = processed_pages / order_size;
                debug_assert_eq!(processed_pages % order_size, 0);
                if order >= self.max_order || processed_pages + order_size > new_size {
                    break;
                }
                self.free_inner(page, order)?;
                processed_pages += order_size;
            }
            // Allocate the remaining space, at the highest order
            for order in (0..=self.max_order).rev() {
                let order_size = 2u32.pow(order.into());
                while processed_pages + order_size <= new_size {
                    let page = processed_pages / order_size;
                    self.free_inner(page, order)?;
                    processed_pages += order_size;
                }
            }
            if processed_pages != new_size {
                return Err(crate::StorageError::Corrupted(
                    "buddy_allocator: resize accounting mismatch".into(),
                ));
            }
        } else {
            let mut processed_pages = new_size;
            // Align to the highest order possible
            while processed_pages < self.len() {
                let order: u8 = processed_pages.trailing_zeros().try_into().unwrap();
                if order >= self.max_order {
                    break;
                }
                let order_size = 2u32.pow(order.into());
                let page = processed_pages / order_size;
                debug_assert_eq!(processed_pages % order_size, 0);
                if processed_pages
                    .checked_add(order_size)
                    .is_none_or(|end| end > self.len())
                {
                    break;
                }
                self.record_alloc_inner(page, order)?;
                processed_pages += order_size;
            }
            // Allocate the remaining space, at the highest order
            for order in (0..=self.max_order).rev() {
                let order_size = 2u32.pow(order.into());
                while processed_pages + order_size <= self.len() {
                    let page = processed_pages / order_size;
                    self.record_alloc_inner(page, order)?;
                    processed_pages += order_size;
                }
            }
            if processed_pages != self.len() {
                return Err(crate::StorageError::Corrupted(
                    "buddy_allocator: resize accounting mismatch".into(),
                ));
            }
            let mut pages_for_order = new_size;
            for order in &mut self.free {
                order.resize(pages_for_order, true);
                pages_for_order = next_higher_order(pages_for_order);
            }
        }
        self.len = new_size;
        self.debug_check_consistency();
        Ok(())
    }

    #[allow(unused_variables)]
    #[cfg_attr(not(debug_assertions), allow(clippy::unused_self))]
    fn debug_check_consistency(&self) {
        // Don't enable when fuzzing, because this is kind of expensive
        #[cfg(all(debug_assertions, not(fuzzing)))]
        {
            let mut processed = 0;
            // Ensure that no page is free at multiple orders
            while processed < self.len() {
                let mut found = false;
                let mut page = processed;
                for order in 0..=self.max_order {
                    let allocator = &self.free[order as usize];
                    if allocator.len() <= page {
                        break;
                    }
                    if !allocator.get(page).unwrap() {
                        assert!(!found);
                        found = true;
                    }
                    page = next_higher_order(page);
                }
                processed += 1;
            }

            // Ensure that all buddy pages are merged, except at the highest order
            for order in (0..self.max_order).rev() {
                let order_len = self.len() / (2u32.pow(order.into()));
                let allocator = &self.free[order as usize];
                for page in 0..order_len {
                    if !allocator.get(page).unwrap() {
                        let buddy = buddy_page(page);
                        if buddy < allocator.len() {
                            let buddy_allocated = allocator.get(buddy).unwrap();
                            assert!(buddy_allocated, "order={order} page={page} buddy={buddy}",);
                        }
                    }
                }
            }
        }
    }

    // Allocates a page of the given order at the lowest index possible. Will split a higher order page,
    // to get one of lower index
    pub(crate) fn alloc_lowest(&mut self, order: u8) -> Result<Option<u32>, crate::StorageError> {
        // Lowest index at the requested order
        let Some(mut best_index_at_order) = self.alloc_inner(order)? else {
            return Ok(None);
        };
        // Best (index, order) found
        let mut best = (best_index_at_order, order);

        // Find the lowest index at which we can fill this allocation, across all orders
        let mut multiplier = 2;
        for i in (order + 1)..=self.max_order {
            if let Some(index) = self.alloc_inner(i)? {
                let index_at_order = index * multiplier;
                if index_at_order < best_index_at_order {
                    self.free_inner(best.0, best.1)?;
                    best_index_at_order = index_at_order;
                    best = (index, i);
                } else {
                    self.free_inner(index, i)?;
                }
            }
            multiplier *= 2;
        }

        // Split the page, until we get to the requested order
        while best.1 > order {
            let (best_index, best_order) = best;
            let (free1, free2) = (best_index * 2, best_index * 2 + 1);
            let allocator = self.get_order_free_mut(best_order - 1);
            allocator.clear(free2)?;
            best = (free1, best_order - 1);
        }
        if best.0 != best_index_at_order {
            return Err(crate::StorageError::Corrupted(
                "buddy_allocator: alloc_lowest accounting mismatch".into(),
            ));
        }

        Ok(Some(best.0))
    }

    pub(crate) fn alloc(&mut self, order: u8) -> Result<Option<u32>, crate::StorageError> {
        self.alloc_inner(order)
    }

    pub(crate) fn alloc_inner(&mut self, order: u8) -> Result<Option<u32>, crate::StorageError> {
        if order > self.max_order {
            return Ok(None);
        }
        let allocator = self.get_order_free_mut(order);
        if let Some(x) = allocator.alloc()? {
            Ok(Some(x))
        } else {
            // Try to allocate a higher order page and split it
            let Some(upper_page) = self.alloc_inner(order + 1)? else {
                return Ok(None);
            };
            let (free1, free2) = (upper_page * 2, upper_page * 2 + 1);
            let allocator = self.get_order_free_mut(order);
            allocator.clear(free2)?;

            Ok(Some(free1))
        }
    }

    // `page_number` must be free
    pub(crate) fn record_alloc(
        &mut self,
        page_number: u32,
        order: u8,
    ) -> Result<(), crate::StorageError> {
        if order > self.max_order {
            return Err(crate::StorageError::Corrupted(
                "buddy_allocator: order exceeds max_order".into(),
            ));
        }
        // Split parent pages as necessary, and update the free index
        self.record_alloc_inner(page_number, order)
    }

    pub(crate) fn record_alloc_inner(
        &mut self,
        page_number: u32,
        order: u8,
    ) -> Result<(), crate::StorageError> {
        // Same exposure as `free_inner`, same reason: this recurses on
        // `order + 1` to split a parent, so reaching it at `max_order` walks
        // one past the last bitmap. `record_alloc` guards its own entry but
        // cannot guard the recursion below it.
        if order > self.max_order {
            return Err(crate::StorageError::Corrupted(alloc::format!(
                "buddy_allocator: order {order} exceeds max_order {} while recording an allocation",
                self.max_order
            )));
        }
        let allocator = self.get_order_free_mut(order);
        if allocator.get(page_number)? {
            // Need to split parent page
            let upper_page = next_higher_order(page_number);
            self.record_alloc_inner(upper_page, order + 1)?;
            let allocator = self.get_order_free_mut(order);

            let (free1, free2) = (upper_page * 2, upper_page * 2 + 1);
            debug_assert!(free1 == page_number || free2 == page_number);
            if free1 == page_number {
                allocator.clear(free2)?;
            } else {
                allocator.clear(free1)?;
            }
        } else {
            allocator.set(page_number)?;
        }
        Ok(())
    }

    /// data must have been initialized by `Self::init_new()`
    pub(crate) fn free(&mut self, page_number: u32, order: u8) -> Result<(), crate::StorageError> {
        // Update the free index and merge free pages
        self.free_inner(page_number, order)
    }

    pub(crate) fn free_inner(
        &mut self,
        page_number: u32,
        order: u8,
    ) -> Result<(), crate::StorageError> {
        // `free` holds one bitmap per order, `0..=max_order`, so a larger
        // order names no bitmap and `self.free[order]` panicked:
        //
        //   index out of bounds: the len is 7 but the index is 7
        //
        // The order arrives from a `PageNumber` whose order field was read off
        // disk, and this function recurses on `order + 1` while merging, so it
        // is also its own caller. `record_alloc` already rejects the same
        // condition this way; this is that check where it was missing.
        if order > self.max_order {
            return Err(crate::StorageError::Corrupted(alloc::format!(
                "buddy_allocator: order {order} exceeds max_order {}",
                self.max_order
            )));
        }
        if order == self.max_order {
            let allocator = self.get_order_free_mut(order);
            allocator.clear(page_number)?;
            return Ok(());
        }

        let allocator = self.get_order_free_mut(order);
        let buddy = buddy_page(page_number);
        if buddy >= allocator.len() || allocator.get(buddy)? {
            allocator.clear(page_number)?;
        } else {
            // Merge into higher order page
            allocator.set(buddy)?;
            self.free_inner(next_higher_order(page_number), order + 1)?;
        }
        Ok(())
    }

    fn get_order_free_mut(&mut self, order: u8) -> &mut BtreeBitmap {
        &mut self.free[order as usize]
    }

    fn get_order_free(&self, order: u8) -> &BtreeBitmap {
        &self.free[order as usize]
    }
}

#[cfg(test)]
mod test {
    use crate::tree_store::page_store::buddy_allocator::BuddyAllocator;

    #[test]
    fn record_alloc_buddy() {
        let num_pages = 256;
        let mut allocator = BuddyAllocator::new(num_pages, num_pages);
        assert_eq!(allocator.count_allocated_pages(), 0);

        for page in 0..num_pages {
            allocator.record_alloc(page, 0).unwrap();
        }
        assert_eq!(allocator.count_allocated_pages(), num_pages);

        assert!(allocator.alloc(0).unwrap().is_none());

        for page in 0..num_pages {
            allocator.free(page, 0).unwrap();
        }
        assert_eq!(allocator.count_allocated_pages(), 0);
    }

    #[test]
    fn buddy_merge() {
        let num_pages = 256;
        let mut allocator = BuddyAllocator::new(num_pages, num_pages);
        assert_eq!(allocator.count_allocated_pages(), 0);

        for _ in 0..num_pages {
            allocator.alloc(0).unwrap().unwrap();
        }
        for page in 0..num_pages {
            allocator.free(page, 0).unwrap();
        }
        assert_eq!(allocator.count_allocated_pages(), 0);

        // Test that everything got merged back together, so that we fill order 7 allocations
        for _ in 0..(num_pages / 2u32.pow(7)) {
            allocator.alloc(7).unwrap().unwrap();
        }
    }

    #[test]
    fn alloc_large() {
        let num_pages = 256;
        let max_order = 7;
        let mut allocator = BuddyAllocator::new(num_pages, num_pages);
        assert_eq!(allocator.count_allocated_pages(), 0);

        let mut allocated = vec![];
        for order in 0..=max_order {
            allocated.push((allocator.alloc(order).unwrap().unwrap(), order));
        }
        assert_eq!(allocator.count_allocated_pages(), num_pages - 1);

        for order in 1..=max_order {
            assert!(allocator.alloc(order).unwrap().is_none());
        }

        for (page, order) in allocated {
            allocator.free(page, order).unwrap();
        }
        assert_eq!(allocator.count_allocated_pages(), 0);
    }

    #[test]
    fn serialized_size() {
        // Check that serialized size is as expected for a full region
        let max_region_pages = 1024 * 1024;
        let allocator = BuddyAllocator::new(max_region_pages, max_region_pages);
        let max_region_pages = u64::from(max_region_pages);
        // 2x because that's the integral of 1/2^x to account for all the 21 orders
        let allocated_state_bits = 2 * max_region_pages;
        // + u32 * 21 because of the length field
        let allocated_state_bytes = allocated_state_bits / 8 + 4 * 21;

        // Add 2/64 to account for the intermediate index of the bitmap tree
        let free_state_bits = allocated_state_bits + allocated_state_bits * 2 / 64;
        // Add u32s to account for the stored offsets. Might be a bit of an over estimate
        let free_state_bytes = free_state_bits / 8 + 4 * 21 * 3 + 21 * 4;
        // BuddyAllocator overhead
        let buddy_state_bytes = free_state_bytes + allocated_state_bytes + 21 * 2 * 4 + 8;

        assert!((allocator.to_vec().unwrap().len() as u64) <= buddy_state_bytes);
    }
}

#[cfg(test)]
mod header_validation_test {
    use crate::tree_store::page_store::buddy_allocator::BuddyAllocator;
    use crate::tree_store::page_store::page_manager::MAX_MAX_PAGE_ORDER;

    /// Serialized layout: `[max_order: u8][pad; 3][len: u32][offsets][bitmaps]`.
    fn serialized() -> Vec<u8> {
        BuddyAllocator::new(256, 256).to_vec().unwrap()
    }

    /// A real allocator still round-trips, so the new checks are not
    /// over-broad. This is the assertion that matters most: the whole suite
    /// passing is what shows nothing legitimate is rejected.
    #[test]
    fn a_real_allocator_round_trips() {
        let bytes = serialized();
        let parsed = BuddyAllocator::from_bytes(&bytes).unwrap();
        assert_eq!(parsed.len(), 256);
        assert_eq!(parsed.get_max_order(), MAX_MAX_PAGE_ORDER.min(8));
    }

    /// `max_order` is a u8 read straight off disk. `new()` derives it through
    /// `calculate_usable_order`, which clamps to `MAX_MAX_PAGE_ORDER`, so a
    /// larger value cannot come from this crate -- but nothing rejected one,
    /// and it sizes both the offset table and the `free` vector.
    #[test]
    fn an_out_of_range_max_order_is_rejected() {
        for bogus in [MAX_MAX_PAGE_ORDER + 1, 64, 255] {
            let mut bytes = serialized();
            bytes[0] = bogus;
            assert!(
                BuddyAllocator::from_bytes(&bytes).is_err(),
                "max_order {bogus} must be rejected"
            );
        }
        // A legal `max_order` that disagrees with the rest of the buffer must
        // still be an error, not a panic. The offset table was written for 9
        // orders; claiming 21 makes `from_bytes` read past it and hand garbage
        // lengths to `BtreeBitmap::from_bytes`. That is how the 32-bit
        // multiply overflow in bitmap.rs was found -- on wasm32/WASI `usize`
        // is 32 bits, so `height * 4` wrapped where it cannot on x86-64.
        let mut bytes = serialized();
        bytes[0] = MAX_MAX_PAGE_ORDER;
        assert!(
            BuddyAllocator::from_bytes(&bytes).is_err(),
            "a max_order inconsistent with the offset table must be rejected"
        );
    }

    /// `num_pages` is stored separately from the bitmaps it describes, so a
    /// crafted file can disagree with them. Order 0 must have exactly
    /// `num_pages` entries.
    #[test]
    fn a_num_pages_disagreeing_with_the_bitmaps_is_rejected() {
        for bogus in [0u32, 1, 255, 257, u32::MAX] {
            let mut bytes = serialized();
            bytes[4..8].copy_from_slice(&bogus.to_le_bytes());
            assert!(
                BuddyAllocator::from_bytes(&bytes).is_err(),
                "num_pages {bogus} against a 256-page bitmap must be rejected"
            );
        }
        // The true value is accepted.
        let mut bytes = serialized();
        bytes[4..8].copy_from_slice(&256u32.to_le_bytes());
        assert!(BuddyAllocator::from_bytes(&bytes).is_ok());
    }
}

#[cfg(test)]
mod disjoint_free_test {
    use crate::tree_store::page_store::buddy_allocator::BuddyAllocator;

    // The greedy decomposition in `new()` legitimately leaves blocks free at
    // several different orders at once; only *overlapping* blocks are illegal.
    // Sizes that are not powers of two are the ones that exercise that, since
    // they cannot be covered by a single top-order block.
    #[test]
    fn legal_states_survive_a_round_trip() {
        for num_pages in [1u32, 2, 3, 63, 64, 65, 100, 255, 1000, 4096] {
            let allocator = BuddyAllocator::new(num_pages, num_pages);
            allocator
                .check_free_orders_disjoint()
                .unwrap_or_else(|error| panic!("fresh {num_pages}-page region: {error:?}"));

            let bytes = allocator.to_vec().unwrap();
            let reloaded = BuddyAllocator::from_bytes(&bytes).unwrap();
            reloaded
                .check_free_orders_disjoint()
                .unwrap_or_else(|error| panic!("reloaded {num_pages}-page region: {error:?}"));
        }
    }

    // A partially allocated region splits high-order blocks into lower-order
    // ones, which is the state most of a database's lifetime is spent in.
    #[test]
    fn a_partially_allocated_region_is_still_disjoint() {
        let mut allocator = BuddyAllocator::new(1000, 1000);
        for order in [0u8, 3, 0, 5, 2, 7, 0] {
            allocator.alloc(order).unwrap().unwrap();
        }
        allocator.check_free_orders_disjoint().unwrap();

        let bytes = allocator.to_vec().unwrap();
        BuddyAllocator::from_bytes(&bytes)
            .unwrap()
            .check_free_orders_disjoint()
            .unwrap();
    }

    // The state behind the double-allocation reports: page 0 is free as a
    // single page *and* as part of a larger block. Allocating twice from this
    // hands out two `PageMut` views over the same bytes.
    #[test]
    fn a_page_free_at_two_orders_is_rejected() {
        let mut allocator = BuddyAllocator::new(256, 256);
        // Take the whole region, then hand back page 0 at two different orders.
        let page = allocator.alloc(allocator.get_max_order()).unwrap().unwrap();
        assert_eq!(page, 0);
        allocator.check_free_orders_disjoint().unwrap();

        allocator.free[0].clear(0).unwrap();
        allocator.check_free_orders_disjoint().unwrap();
        allocator.free[4].clear(0).unwrap();

        let error = allocator.check_free_orders_disjoint().unwrap_err();
        assert!(
            format!("{error:?}").contains("already free at another order"),
            "unexpected error: {error:?}"
        );
    }

    // The overlap need not start at the same page: an order-4 block covers
    // sixteen order-0 pages, so a single page free anywhere inside it collides.
    #[test]
    fn an_overlap_inside_a_larger_block_is_rejected() {
        let mut allocator = BuddyAllocator::new(256, 256);
        allocator.alloc(allocator.get_max_order()).unwrap().unwrap();

        allocator.free[4].clear(1).unwrap();
        allocator.check_free_orders_disjoint().unwrap();
        // Page 19 sits inside the order-4 block covering pages 16..32.
        allocator.free[0].clear(19).unwrap();

        let error = allocator.check_free_orders_disjoint().unwrap_err();
        assert!(
            format!("{error:?}").contains("already free at another order"),
            "unexpected error: {error:?}"
        );
    }
}
