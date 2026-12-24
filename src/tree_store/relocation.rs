//! Moves pages towards the beginning of the file, a limited number at a time.
//!
//! A sweep goes through all trees in the order of their keys. It starts at the
//! root of the current tree every time it is continued, and only remembers the
//! name of the table and which child to take on the way down. Page numbers
//! cannot be remembered, since the pages may have been reused, and neither can
//! keys, since the order of a user-defined key type is not known here.
//!
//! If the tree has changed since, the sweep may therefore visit some pages twice
//! or miss some. That never affects the content, and the next sweep finds them.

use crate::compat::{Arc, Mutex};
use crate::multimap_table::{replace_subtree, subtree_of_entry};
use crate::transactions::ALLOCATOR_STATE_TABLE_NAME;
use crate::tree_store::btree::check_tree_depth;
use crate::tree_store::btree_base::{
    BRANCH, BranchAccessor, BranchMutator, BtreeHeader, Checksum, DEFERRED, LEAF, LeafAccessor,
    check_intact,
};
use crate::tree_store::page_store::{Page, PageMut, TransactionalMemory};
use crate::tree_store::table_tree::{TableTreeContents, TableTreeMut};
use crate::tree_store::{InternalTableDefinition, PageNumber, PageTrackerPolicy};
use crate::{Result, StorageError};
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Bound;

/// What one step of a sweep may do, and what it has done. All sizes are in pages
/// of the smallest size.
pub(crate) struct RelocationWork<'a> {
    /// Pages that end after this are moved
    goal: u64,
    max_pages: u64,
    /// Free pages that may be used
    room: u64,
    /// Whether to stop, given the number of pages copied
    stop: &'a dyn Fn(u64) -> bool,
    out_of_room: bool,
    examined: u64,
    copied: u64,
    relocated: u64,
}

impl<'a> RelocationWork<'a> {
    pub(crate) fn new(goal: u64, max_pages: u64, room: u64, stop: &'a dyn Fn(u64) -> bool) -> Self {
        Self {
            goal,
            max_pages,
            room,
            stop,
            out_of_room: false,
            examined: 0,
            copied: 0,
            relocated: 0,
        }
    }

    /// Pages that were read to find those that have to be moved
    pub(crate) fn examined(&self) -> u64 {
        self.examined
    }

    /// Pages that were written, including parents of moved ones
    pub(crate) fn copied(&self) -> u64 {
        self.copied
    }

    /// The number of B-tree pages, of any size, that were too far back and are
    /// now further to the front
    pub(crate) fn relocated(&self) -> u64 {
        self.relocated
    }

    /// Never true before something has been done, so that every step gets ahead.
    fn is_done(&self) -> bool {
        let used = self.examined + self.copied;
        used > 0 && (self.out_of_room || used >= self.max_pages || (self.stop)(self.copied))
    }
}

#[derive(Default)]
enum NextTable {
    #[default]
    First,
    At(String),
    After(String),
    /// The tree that lists the tables
    Catalog,
}

/// Where a sweep continues.
#[derive(Default)]
pub(crate) struct RelocationPosition {
    system: bool,
    table: NextTable,
    place: Place,
}

impl RelocationPosition {
    pub(crate) fn is_in_system_tables(&self) -> bool {
        self.system
    }

    pub(crate) fn start_system_tables(&mut self) {
        *self = Self {
            system: true,
            ..Self::default()
        };
    }
}

/// A place in a tree, which is only valid as long as the tree has the same height.
#[derive(Default)]
struct Place {
    /// Which child to take at each level. In a multimap table, it continues with
    /// the entry of the leaf and the path in its subtree. Empty at the beginning.
    path: Vec<usize>,
    levels: u32,
    subtree_levels: Option<u32>,
}

#[derive(Clone, Copy)]
enum Leaves {
    /// With the size of the values, if it is fixed
    Values(Option<usize>),
    /// Leaves of a multimap table, which may refer to subtrees. With the size of
    /// the keys of these, if it is fixed.
    Subtrees(Option<usize>),
}

#[derive(Clone, Copy)]
struct Shape {
    key_width: Option<usize>,
    leaves: Leaves,
}

struct Walked {
    /// The page that replaces the one visited, if it had to change
    replacement: Option<PageNumber>,
    /// Where to continue, from the bottom to the top, if this is unfinished
    stopped: Option<Vec<usize>>,
}

enum Moved {
    To(PageNumber),
    Kept,
    NoRoom,
}

struct Walker<'a, 'work> {
    mem: &'a TransactionalMemory,
    freed_pages: &'a Mutex<Vec<PageNumber>>,
    work: &'a mut RelocationWork<'work>,
    /// The height of the subtree that `resume` leads into
    resume_subtree_levels: Option<u32>,
    /// The height of the subtree in which the walk has stopped
    stopped_subtree_levels: Option<u32>,
}

impl Walker<'_, '_> {
    /// The number of levels below the root. All leaves have the same depth.
    fn levels(&self, root: PageNumber, key_width: Option<usize>) -> Result<u32> {
        let mut number = root;
        let mut levels = 0;
        loop {
            check_tree_depth(levels)?;
            let page = self.mem.get_page(number)?;
            match page.memory()[0] {
                LEAF => return Ok(levels),
                BRANCH => {
                    number = BranchAccessor::new(&page, key_width)?
                        .child_page(0)
                        .ok_or_else(|| StorageError::invalid_child_pointer(number, 0))?;
                    levels += 1;
                }
                x => return Err(StorageError::invalid_page_type(number, x)),
            }
        }
    }

    /// Copies a page into `new` and releases it.
    fn replace(
        &mut self,
        old: PageNumber,
        checksum: Checksum,
        shape: Shape,
        new: &mut PageMut,
    ) -> Result {
        let page = self.mem.get_page(old)?;
        let value_width = match shape.leaves {
            Leaves::Values(width) => width,
            Leaves::Subtrees(_) => None,
        };
        check_intact(&page, shape.key_width, value_width, checksum, self.mem)?;
        let target = new.memory_mut()?;
        if target.len() != page.memory().len() {
            return Err(StorageError::page_corrupted(
                old,
                "its replacement has a different size",
            ));
        }
        target.copy_from_slice(page.memory());
        drop(page);

        let pages = 1 << old.page_order;
        self.work.copied += pages;
        self.work.room = self.work.room.saturating_sub(pages);
        if self.mem.page_end(old) > self.work.goal
            && self.mem.page_end(new.get_page_number()) < self.mem.page_end(old)
        {
            self.work.relocated += 1;
        }
        // There are no savepoints that would have to know about this
        if !self
            .mem
            .free_if_uncommitted(old, &mut PageTrackerPolicy::Ignore)?
        {
            self.freed_pages.lock().push(old);
        }
        Ok(())
    }

    /// Moves a page to the front if it is beyond the goal.
    fn move_page(&mut self, number: PageNumber, checksum: Checksum, shape: Shape) -> Result<Moved> {
        if self.mem.page_end(number) <= self.work.goal {
            return Ok(Moved::Kept);
        }
        if self.work.room < 1 << number.page_order {
            return Ok(Moved::NoRoom);
        }
        let Some(mut new) = self.mem.allocate_free(number.page_order, Some(number))? else {
            self.work.examined += 1;
            return Ok(Moved::Kept);
        };
        self.replace(number, checksum, shape, &mut new)?;
        Ok(Moved::To(new.get_page_number()))
    }

    /// The page itself if this transaction has allocated it, or else a copy.
    fn writable(
        &mut self,
        number: PageNumber,
        checksum: Checksum,
        shape: Shape,
    ) -> Result<PageMut> {
        if self.mem.uncommitted(number) {
            return self.mem.get_page_mut(number);
        }
        let mut new = match self.mem.allocate_free(number.page_order, None)? {
            Some(new) => new,
            // Only if a page is larger than what has been reserved for parents
            None => self
                .mem
                .allocate_lowest(self.mem.get_page_size() << number.page_order)?,
        };
        self.replace(number, checksum, shape, &mut new)?;
        Ok(new)
    }

    /// Goes through a tree, starting at the path `resume`.
    fn walk(
        &mut self,
        number: PageNumber,
        checksum: Checksum,
        shape: Shape,
        levels: u32,
        resume: &[usize],
        depth: u32,
    ) -> Result<Walked> {
        check_tree_depth(depth)?;
        if levels == 0 && matches!(shape.leaves, Leaves::Values(_)) {
            // Its place is known without reading it
            let (replacement, stopped) = match self.move_page(number, checksum, shape)? {
                Moved::To(new) => (Some(new), None),
                Moved::Kept => (None, None),
                // The pages released by this step make room for the next one
                Moved::NoRoom if self.work.copied > 0 => {
                    self.work.out_of_room = true;
                    (None, Some(vec![]))
                }
                Moved::NoRoom => {
                    self.work.examined += 1;
                    (None, None)
                }
            };
            return Ok(Walked {
                replacement,
                stopped,
            });
        }

        if resume.is_empty() {
            self.work.examined += 1 << number.page_order;
        }
        let page = self.mem.get_page(number)?;
        let first = resume.first().copied().unwrap_or(0);
        let mut stopped = None;
        let replacement = match (page.memory()[0], levels, shape.leaves) {
            (BRANCH, 1.., _) => {
                let accessor = BranchAccessor::new(&page, shape.key_width)?;
                let mut changes = vec![];
                for i in first..accessor.count_children() {
                    if self.work.is_done() {
                        stopped = Some(vec![i]);
                        break;
                    }
                    let child = accessor
                        .child_page(i)
                        .ok_or_else(|| StorageError::invalid_child_pointer(number, i))?;
                    let child_checksum = accessor
                        .child_checksum(i)
                        .ok_or_else(|| StorageError::invalid_child_checksum(number, i))?;
                    let resume = if i == first {
                        resume.get(1..).unwrap_or_default()
                    } else {
                        &[]
                    };
                    let walked =
                        self.walk(child, child_checksum, shape, levels - 1, resume, depth + 1)?;
                    if let Some(new) = walked.replacement {
                        changes.push((i, new));
                    }
                    if let Some(mut path) = walked.stopped {
                        path.push(i);
                        stopped = Some(path);
                        break;
                    }
                }
                drop(page);
                if changes.is_empty() {
                    None
                } else {
                    let mut page = self.writable(number, checksum, shape)?;
                    let mut mutator = BranchMutator::new(page.memory_mut()?);
                    for (i, child) in changes {
                        mutator.write_child_page(i, child, DEFERRED);
                    }
                    Some(page.get_page_number())
                }
            }
            (LEAF, 0, Leaves::Subtrees(subtree_key_width)) => {
                let accessor = LeafAccessor::new(page.memory(), shape.key_width, None)?;
                let mut changes = vec![];
                for i in first..accessor.num_pairs() {
                    let entry = accessor
                        .entry(i)
                        .ok_or_else(|| StorageError::invalid_entry_index(number, i))?;
                    let Some(header) = subtree_of_entry(self.mem, entry.value())? else {
                        continue;
                    };
                    if self.work.is_done() {
                        stopped = Some(vec![i]);
                        break;
                    }
                    let subtree = Shape {
                        key_width: subtree_key_width,
                        leaves: Leaves::Values(Some(0)),
                    };
                    let levels = self.levels(header.root, subtree_key_width)?;
                    let resume = if i == first && self.resume_subtree_levels == Some(levels) {
                        resume.get(1..).unwrap_or_default()
                    } else {
                        &[]
                    };
                    if resume.is_empty() {
                        self.work.examined += 1;
                    }
                    let walked =
                        self.walk(header.root, header.checksum, subtree, levels, resume, 0)?;
                    if let Some(new) = walked.replacement {
                        changes.push((i, BtreeHeader::new(new, DEFERRED, header.length)));
                    }
                    if let Some(mut path) = walked.stopped {
                        self.stopped_subtree_levels = Some(levels);
                        path.push(i);
                        stopped = Some(path);
                        break;
                    }
                }
                drop(page);
                if changes.is_empty() {
                    None
                } else {
                    let mut page = self.writable(number, checksum, shape)?;
                    for (i, header) in changes {
                        replace_subtree(self.mem, page.memory_mut()?, shape.key_width, i, header)?;
                    }
                    Some(page.get_page_number())
                }
            }
            (x, _, _) => return Err(StorageError::invalid_page_type(number, x)),
        };

        let replacement = if replacement.is_none() && stopped.is_none() {
            // All below it is done. If there is no room, the next sweep moves it.
            match self.move_page(number, checksum, shape)? {
                Moved::To(new) => Some(new),
                Moved::Kept | Moved::NoRoom => None,
            }
        } else {
            replacement
        };
        Ok(Walked {
            replacement,
            stopped,
        })
    }
}

/// Continues in one tree. Returns its new root, if that has changed, and where to
/// go on, if it is unfinished.
fn relocate_in_tree(
    mem: &TransactionalMemory,
    freed_pages: &Mutex<Vec<PageNumber>>,
    root: BtreeHeader,
    shape: Shape,
    place: &Place,
    work: &mut RelocationWork<'_>,
) -> Result<(Option<BtreeHeader>, Option<Place>)> {
    let mut walker = Walker {
        mem,
        freed_pages,
        work,
        resume_subtree_levels: place.subtree_levels,
        stopped_subtree_levels: None,
    };
    let levels = walker.levels(root.root, shape.key_width)?;
    let resume = if place.levels == levels {
        place.path.as_slice()
    } else {
        &[]
    };
    if resume.is_empty() {
        walker.work.examined += 1;
    }
    let walked = walker.walk(root.root, root.checksum, shape, levels, resume, 0)?;
    let subtree_levels = walker.stopped_subtree_levels;
    let new_root = walked
        .replacement
        .map(|new| BtreeHeader::new(new, DEFERRED, root.length));
    let place = walked.stopped.map(|mut path| {
        path.reverse();
        Place {
            path,
            levels,
            subtree_levels,
        }
    });
    Ok((new_root, place))
}

impl TableTreeMut<'_> {
    fn first_table_from(
        &self,
        start: Bound<&str>,
    ) -> Result<Option<(String, InternalTableDefinition)>> {
        let range = (start, Bound::Unbounded);
        let Some(entry) = self
            .tree
            .range::<(Bound<&str>, Bound<&str>), &str>(&range)?
            .next()
        else {
            return Ok(None);
        };
        let entry = entry?;
        let name = entry.key().to_string();
        let mut definition = entry.value_checked()?;
        if let Some((root, length)) = self.pending_table_updates.get(&name) {
            definition.set_header(*root, *length);
        }
        Ok(Some((name, definition)))
    }

    /// Continues a sweep over these tables and the tree that lists them. Returns
    /// whether it is finished. No table may be open.
    pub(crate) fn relocate_some(
        &mut self,
        position: &mut RelocationPosition,
        work: &mut RelocationWork<'_>,
    ) -> Result<bool> {
        let mem = Arc::clone(&self.mem);
        let freed_pages = Arc::clone(&self.freed_pages);
        loop {
            let start = match &position.table {
                NextTable::First => Bound::Unbounded,
                NextTable::At(name) => Bound::Included(name.as_str()),
                NextTable::After(name) => Bound::Excluded(name.as_str()),
                NextTable::Catalog => {
                    let Some(root) = self.tree.get_root() else {
                        return Ok(true);
                    };
                    let shape = Shape {
                        key_width: None,
                        leaves: Leaves::Values(None),
                    };
                    let (new_root, place) =
                        relocate_in_tree(&mem, &freed_pages, root, shape, &position.place, work)?;
                    if new_root.is_some() {
                        self.tree.set_root(new_root);
                    }
                    let finished = place.is_none();
                    position.place = place.unwrap_or_default();
                    return Ok(finished);
                }
            };
            if work.is_done() {
                return Ok(false);
            }
            let Some((name, definition)) = self.first_table_from(start)? else {
                position.table = NextTable::Catalog;
                position.place = Place::default();
                continue;
            };
            if !matches!(&position.table, NextTable::At(current) if *current == name) {
                position.place = Place::default();
                // Not when continuing, or the smallest steps would only do this
                work.examined += 1;
            }

            let (root, shape) = match &definition {
                InternalTableDefinition::Normal {
                    table_root,
                    fixed_key_size,
                    fixed_value_size,
                    ..
                } => (
                    *table_root,
                    Shape {
                        key_width: *fixed_key_size,
                        leaves: Leaves::Values(
                            self.contents.stored_value_size(&mem, *fixed_value_size),
                        ),
                    },
                ),
                InternalTableDefinition::Multimap {
                    table_root,
                    fixed_key_size,
                    fixed_value_size,
                    ..
                } => (
                    *table_root,
                    Shape {
                        key_width: *fixed_key_size,
                        leaves: Leaves::Subtrees(*fixed_value_size),
                    },
                ),
            };
            // The next commit deletes the saved allocator state
            let skipped =
                self.contents == TableTreeContents::System && name == ALLOCATOR_STATE_TABLE_NAME;
            if let Some(root) = root.filter(|_| !skipped) {
                let (new_root, place) =
                    relocate_in_tree(&mem, &freed_pages, root, shape, &position.place, work)?;
                if new_root.is_some() {
                    self.stage_update_table_root(&name, new_root, definition.get_length());
                }
                if let Some(place) = place {
                    position.table = NextTable::At(name);
                    position.place = place;
                    return Ok(false);
                }
            }
            position.table = NextTable::After(name);
            position.place = Place::default();
        }
    }
}
