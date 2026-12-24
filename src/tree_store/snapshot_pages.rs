//! Finds and verifies all pages that belong to one commit.

use crate::db::TableHandle;
use crate::multimap_table::parse_subtree_roots;
use crate::transactions::{HISTORY_TABLE, HistorySnapshot, SAVEPOINT_TABLE};
use crate::tree_store::btree_base::{
    BRANCH, BranchAccessor, BtreeHeader, Checksum, LEAF, LeafAccessor, branch_checksum,
    is_leaf_intact_with,
};
use crate::tree_store::table_tree::TableTreeContents;
use crate::tree_store::table_tree_base::InternalTableDefinition;
use crate::tree_store::{Page, PageNumber, SerializedSavepoint, SnapshotHeader};
use crate::{Result, StorageError, Value};
use alloc::vec;
use alloc::vec::Vec;

/// Adjacent pages are read together, up to this size.
const MAX_READ: u64 = 1024 * 1024;

/// What the entries of a tree refer to.
#[derive(Clone, Copy)]
enum References {
    Nothing,
    /// It is a list of tables
    Tables(TableTreeContents),
    /// It is a multimap, whose values are in trees of their own
    Values {
        value_size: Option<usize>,
    },
    /// The user tables at the time of each savepoint
    Savepoints,
    /// The user tables after each commit of the history
    History,
}

#[derive(Clone, Copy)]
struct Tree {
    key_size: Option<usize>,
    value_size: Option<usize>,
    references: References,
}

/// Pages of the same tree, that have not been visited yet.
struct Batch {
    tree: Tree,
    pages: Vec<(PageNumber, Checksum)>,
}

impl Batch {
    fn root(tree: Tree, root: BtreeHeader) -> Self {
        Self {
            tree,
            pages: vec![(root.root, root.checksum)],
        }
    }

    fn table_list(contents: TableTreeContents, root: Option<BtreeHeader>) -> Option<Self> {
        let tree = Tree {
            key_size: None,
            value_size: None,
            references: References::Tables(contents),
        };
        root.map(|root| Self::root(tree, root))
    }
}

struct PageBytes<'a> {
    page_number: PageNumber,
    memory: &'a [u8],
}

impl Page for PageBytes<'_> {
    fn memory(&self) -> &[u8] {
        self.memory
    }

    fn get_page_number(&self) -> PageNumber {
        self.page_number
    }
}

/// One bit for each page of the file. The trees of savepoints share most of
/// their pages, so without it they would be read many times.
struct VisitedPages {
    bits: Vec<u64>,
    page_size: u64,
}

impl VisitedPages {
    fn new(snapshot: &SnapshotHeader) -> Result<Self> {
        let page_size = u64::from(snapshot.page_size());
        let words = (snapshot.mirror_offset() / page_size).div_ceil(64);
        let words = usize::try_from(words).map_err(|_| StorageError::OutOfSpace)?;
        Ok(Self {
            bits: vec![0; words],
            page_size,
        })
    }

    /// Returns false if the page was visited before.
    fn insert(&mut self, offset: u64) -> Result<bool> {
        let page = offset / self.page_size;
        let word = usize::try_from(page / 64)
            .ok()
            .and_then(|i| self.bits.get_mut(i))
            .ok_or_else(|| StorageError::Internal("page is outside of the file".into()))?;
        let bit = 1 << (page % 64);
        let is_new = *word & bit == 0;
        *word |= bit;
        Ok(is_new)
    }
}

/// Reads every page that belongs to the commit, including those that only its
/// persistent savepoints and its history need, verifies its checksum, and calls
/// `visit` with its offset and content. `visit` may get several adjacent pages
/// at once, but never the same page twice.
///
/// Nothing may modify these pages in the meantime.
pub(crate) fn visit_snapshot_pages(
    snapshot: &SnapshotHeader,
    mut read: impl FnMut(u64, &mut [u8]) -> Result,
    mut visit: impl FnMut(u64, &[u8]) -> Result,
) -> Result {
    let mut visited = VisitedPages::new(snapshot)?;
    let mut buffer = vec![];
    // Holds at most the children of the pages on the way to the current one
    let mut pending: Vec<Batch> = [
        Batch::table_list(TableTreeContents::System, snapshot.system_root()),
        Batch::table_list(TableTreeContents::User, snapshot.user_root()),
    ]
    .into_iter()
    .flatten()
    .collect();

    while let Some(batch) = pending.pop() {
        let mut pages = Vec::with_capacity(batch.pages.len());
        for (page_number, checksum) in batch.pages {
            let range = snapshot.page_range(page_number)?;
            if visited.insert(range.start)? {
                pages.push((range, page_number, checksum));
            }
        }
        pages.sort_unstable_by_key(|(range, ..)| range.start);

        let mut rest = pages.as_slice();
        while let Some((first, ..)) = rest.first() {
            let start = first.start;
            let mut end = first.end;
            let mut count = 1;
            while let Some((next, ..)) = rest.get(count)
                && next.start == end
                && next.end - start <= MAX_READ
            {
                end = next.end;
                count += 1;
            }
            let (run, remaining) = rest.split_at(count);
            rest = remaining;

            let len = usize::try_from(end - start).map_err(|_| StorageError::OutOfSpace)?;
            buffer.resize(len, 0);
            read(start, &mut buffer)?;
            let mut unread = buffer.as_slice();
            for (range, page_number, checksum) in run {
                #[allow(clippy::cast_possible_truncation)]
                let (memory, after) = unread.split_at((range.end - range.start) as usize);
                unread = after;
                let page = PageBytes {
                    page_number: *page_number,
                    memory,
                };
                add_children(
                    &page,
                    *checksum,
                    batch.tree,
                    snapshot.is_compressed(),
                    &mut pending,
                )?;
            }
            visit(start, &buffer)?;
        }
    }

    Ok(())
}

/// Verifies the page and adds what it refers to.
fn add_children(
    page: &PageBytes,
    checksum: Checksum,
    tree: Tree,
    compressed: bool,
    pending: &mut Vec<Batch>,
) -> Result {
    let page_number = page.page_number;
    let is_intact = match page.memory[0] {
        LEAF => is_leaf_intact_with(page, tree.key_size, tree.value_size, checksum, compressed)?,
        BRANCH => branch_checksum(page, tree.key_size)? == checksum,
        other => return Err(StorageError::invalid_page_type(page_number, other)),
    };
    if !is_intact {
        return Err(StorageError::page_corrupted(
            page_number,
            "checksum mismatch",
        ));
    }

    if page.memory[0] == BRANCH {
        let accessor = BranchAccessor::new(page, tree.key_size)?;
        let mut pages = Vec::with_capacity(accessor.count_children());
        for i in 0..accessor.count_children() {
            let child = accessor
                .child_page(i)
                .ok_or_else(|| StorageError::invalid_child_pointer(page_number, i))?;
            let checksum = accessor
                .child_checksum(i)
                .ok_or_else(|| StorageError::invalid_child_checksum(page_number, i))?;
            pages.push((child, checksum));
        }
        pending.push(Batch { tree, pages });
        return Ok(());
    }

    if let References::Nothing = tree.references {
        return Ok(());
    }
    if let References::Values { value_size } = tree.references {
        let subtree = Tree {
            key_size: value_size,
            value_size: <() as Value>::fixed_width(),
            references: References::Nothing,
        };
        for root in parse_subtree_roots(compressed, page, tree.key_size, value_size)? {
            pending.push(Batch::root(subtree, root));
        }
        return Ok(());
    }
    let accessor = LeafAccessor::new(page.memory, tree.key_size, tree.value_size)?;
    for i in 0..accessor.num_pairs() {
        let entry = accessor
            .entry(i)
            .ok_or_else(|| StorageError::invalid_entry_index(page_number, i))?;
        let batch = match tree.references {
            References::Nothing | References::Values { .. } => None,
            References::Tables(contents) => {
                let definition = InternalTableDefinition::from_bytes(entry.value());
                if !definition.is_valid() {
                    return Err(StorageError::page_corrupted(
                        page_number,
                        "invalid table definition",
                    ));
                }
                table_root(entry.key(), definition, contents, compressed)
            }
            References::Savepoints => Batch::table_list(
                TableTreeContents::User,
                SerializedSavepoint::from_bytes(entry.value()).user_root()?,
            ),
            References::History => {
                if Some(entry.value().len()) != HistorySnapshot::fixed_width() {
                    return Err(StorageError::page_corrupted(
                        page_number,
                        "history entry has a wrong length",
                    ));
                }
                Batch::table_list(
                    TableTreeContents::User,
                    HistorySnapshot::from_bytes(entry.value()).user_root(),
                )
            }
        };
        pending.extend(batch);
    }
    Ok(())
}

fn table_root(
    name: &[u8],
    definition: InternalTableDefinition,
    contents: TableTreeContents,
    compressed: bool,
) -> Option<Batch> {
    let is_system_table =
        |table: &str| contents == TableTreeContents::System && name == table.as_bytes();
    match definition {
        InternalTableDefinition::Normal {
            table_root,
            fixed_key_size,
            fixed_value_size,
            ..
        } => {
            let tree = Tree {
                key_size: fixed_key_size,
                value_size: contents.stored_value_size_with(compressed, fixed_value_size),
                references: if is_system_table(SAVEPOINT_TABLE.name()) {
                    References::Savepoints
                } else if is_system_table(HISTORY_TABLE.name()) {
                    References::History
                } else {
                    References::Nothing
                },
            };
            table_root.map(|root| Batch::root(tree, root))
        }
        InternalTableDefinition::Multimap {
            table_root,
            fixed_key_size,
            fixed_value_size,
            ..
        } => {
            let tree = Tree {
                key_size: fixed_key_size,
                // The values of a key are a collection, which has no fixed size
                value_size: None,
                references: References::Values {
                    value_size: fixed_value_size,
                },
            };
            table_root.map(|root| Batch::root(tree, root))
        }
    }
}
