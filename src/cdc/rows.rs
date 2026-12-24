//! What changes in the rows of a table when it is replaced as a whole: when it is
//! deleted or renamed, or when a savepoint is restored. The types of the table are not
//! known then, so rows are compared as bytes.

use crate::cdc::types::{CdcEvent, ChangeOp};
use crate::compat::HashSet;
use crate::multimap_table::UntypedValues;
use crate::tree_store::{
    BRANCH, BranchAccessor, InternalTableDefinition, LEAF, LeafAccessor, MAX_TREE_DEPTH, Page,
    PageNumber, TransactionalMemory, decompress_value,
};
use crate::{Result, StorageError};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;

type Rows = BTreeMap<Vec<u8>, Vec<u8>>;

/// How the rows of a table are stored.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Layout {
    is_multimap: bool,
    key_size: Option<usize>,
    value_size: Option<usize>,
}

fn layout_and_root(table: &InternalTableDefinition) -> (Layout, Option<PageNumber>) {
    let (is_multimap, root, key_size, value_size) = match table {
        InternalTableDefinition::Normal {
            table_root,
            fixed_key_size,
            fixed_value_size,
            ..
        } => (false, table_root, fixed_key_size, fixed_value_size),
        InternalTableDefinition::Multimap {
            table_root,
            fixed_key_size,
            fixed_value_size,
            ..
        } => (true, table_root, fixed_key_size, fixed_value_size),
    };
    let layout = Layout {
        is_multimap,
        key_size: *key_size,
        value_size: *value_size,
    };
    (layout, root.map(|header| header.root))
}

/// Returns the changes that make `after` out of `before`. `None` is a table that does
/// not exist.
///
/// Pages that are part of both are skipped, so this only takes long if much is different.
/// None of the pages of either may have been changed or freed since the other was
/// current.
pub(crate) fn changes(
    mem: &TransactionalMemory,
    name: &str,
    before: Option<&InternalTableDefinition>,
    after: Option<&InternalTableDefinition>,
) -> Result<Vec<CdcEvent>> {
    let before = before.map(layout_and_root);
    let after = after.map(layout_and_root);
    if let (Some((old, _)), Some((new, _))) = (before, after)
        && old != new
    {
        // Another table with the same name
        let mut events = changes_with_layout(mem, name, old, [before.and_then(|x| x.1), None])?;
        events.extend(changes_with_layout(
            mem,
            name,
            new,
            [None, after.and_then(|x| x.1)],
        )?);
        return Ok(events);
    }
    let Some((layout, _)) = before.or(after) else {
        return Ok(vec![]);
    };
    let roots = [before, after].map(|table| table.and_then(|(_, root)| root));
    changes_with_layout(mem, name, layout, roots)
}

fn changes_with_layout(
    mem: &TransactionalMemory,
    name: &str,
    layout: Layout,
    roots: [Option<PageNumber>; 2],
) -> Result<Vec<CdcEvent>> {
    let compressed = mem.compression().is_enabled();
    // The size of a compressed value depends on its content
    let value_size = if compressed || layout.is_multimap {
        None
    } else {
        layout.value_size
    };
    let [before, after] = different_rows(mem, roots, layout.key_size, value_size, compressed)?;
    let event = |key: &[u8], old_value: Option<Vec<u8>>, new_value: Option<Vec<u8>>| CdcEvent {
        table_name: name.to_string(),
        op: match (&old_value, &new_value) {
            (Some(_), Some(_)) => ChangeOp::Update,
            (Some(_), None) => ChangeOp::Delete,
            (None, _) => ChangeOp::Insert,
        },
        key: key.to_vec(),
        new_value,
        old_value,
    };

    let mut events = vec![];
    for (key, before, after) in pairs(before, after) {
        if !layout.is_multimap {
            events.push(event(&key, before, after));
            continue;
        }
        // Each value of a multimap is a row of its own
        let [before, after] = different_values(mem, [before, after], layout.value_size)?;
        for (value, before, _) in pairs(before, after) {
            events.push(if before.is_some() {
                event(&key, Some(value), None)
            } else {
                event(&key, None, Some(value))
            });
        }
    }
    Ok(events)
}

/// Returns each key whose value differs, and its values.
#[allow(clippy::type_complexity)]
fn pairs(before: Rows, mut after: Rows) -> Vec<(Vec<u8>, Option<Vec<u8>>, Option<Vec<u8>>)> {
    let mut result = vec![];
    for (key, old) in before {
        let new = after.remove(&key);
        if new.as_ref() != Some(&old) {
            result.push((key, Some(old), new));
        }
    }
    result.extend(after.into_iter().map(|(key, new)| (key, None, Some(new))));
    result
}

/// Returns the values of a key of a multimap that are only on one of the sides, and
/// maybe others that are on both.
fn different_values(
    mem: &TransactionalMemory,
    collections: [Option<Vec<u8>>; 2],
    value_size: Option<usize>,
) -> Result<[Rows; 2]> {
    let mut roots = [None; 2];
    let mut inline = [Rows::new(), Rows::new()];
    for (i, collection) in collections.iter().enumerate() {
        let Some(bytes) = collection else {
            continue;
        };
        match UntypedValues::parse(bytes)? {
            UntypedValues::Subtree(root) => roots[i] = Some(root),
            UntypedValues::Inline(leaf) => {
                read_rows(leaf, value_size, Some(0), false, &mut inline[i])?;
            }
        }
    }
    let mut rows = different_rows(mem, roots, value_size, Some(0), false)?;
    for (rows, inline) in rows.iter_mut().zip(inline) {
        rows.extend(inline);
    }
    Ok(rows)
}

/// Returns the rows of the leaves that are only part of one of the trees.
fn different_rows(
    mem: &TransactionalMemory,
    roots: [Option<PageNumber>; 2],
    key_size: Option<usize>,
    value_size: Option<usize>,
    compressed: bool,
) -> Result<[Rows; 2]> {
    let mut result = [Rows::new(), Rows::new()];
    let leaves = different_leaves(mem, roots, key_size)?;
    for (rows, leaves) in result.iter_mut().zip(leaves) {
        for leaf in leaves {
            let page = mem.get_page(leaf)?;
            read_rows(page.memory(), key_size, value_size, compressed, rows)?;
        }
    }
    Ok(result)
}

fn read_rows(
    leaf: &[u8],
    key_size: Option<usize>,
    value_size: Option<usize>,
    compressed: bool,
    rows: &mut Rows,
) -> Result {
    let accessor = LeafAccessor::new(leaf, key_size, value_size)?;
    for i in 0..accessor.num_pairs() {
        let entry = accessor.entry(i).ok_or_else(|| {
            StorageError::Corrupted(format!("entry {i} of a leaf lies outside the page"))
        })?;
        let value = if compressed {
            decompress_value(entry.value())?.into_owned()
        } else {
            entry.value().to_vec()
        };
        rows.insert(entry.key().to_vec(), value);
    }
    Ok(())
}

/// Returns the leaves of two trees, without most of those that are part of both.
///
/// All leaves of a tree have the same depth, so pages that are part of both have the same
/// distance from the leaves. If it were different, they would only not be skipped.
fn different_leaves(
    mem: &TransactionalMemory,
    roots: [Option<PageNumber>; 2],
    key_size: Option<usize>,
) -> Result<[Vec<PageNumber>; 2]> {
    let mut leaves = [vec![], vec![]];
    if roots[0] == roots[1] {
        return Ok(leaves);
    }
    let mut heights = [0; 2];
    for (height, root) in heights.iter_mut().zip(roots) {
        let mut next = root;
        while let Some(page) = next {
            next = children(mem, page, key_size)?.and_then(|pages| pages.first().copied());
            if next.is_some() {
                *height += 1;
                check_depth(*height)?;
            }
        }
    }

    // Pages of the current level of each tree
    let mut pages = roots.map(|root| root.into_iter().collect::<HashSet<PageNumber>>());
    let mut depth = 0;
    while pages.iter().any(|x| !x.is_empty()) {
        check_depth(depth)?;
        depth += 1;
        if heights[0] == heights[1] {
            let both: Vec<PageNumber> = pages[0].intersection(&pages[1]).copied().collect();
            for page in both {
                pages[0].remove(&page);
                pages[1].remove(&page);
            }
        }
        let highest = heights[0].max(heights[1]);
        for i in 0..2 {
            if heights[i] < highest {
                continue;
            }
            for page in core::mem::take(&mut pages[i]) {
                match children(mem, page, key_size)? {
                    Some(children) => pages[i].extend(children),
                    None => leaves[i].push(page),
                }
            }
            heights[i] = heights[i].saturating_sub(1);
        }
    }
    Ok(leaves)
}

fn check_depth(depth: u32) -> Result {
    // One tree can wait for the other
    if depth > 2 * MAX_TREE_DEPTH {
        return Err(StorageError::Corrupted("a tree is too deep".to_string()));
    }
    Ok(())
}

/// Returns `None` for a leaf.
fn children(
    mem: &TransactionalMemory,
    page_number: PageNumber,
    key_size: Option<usize>,
) -> Result<Option<Vec<PageNumber>>> {
    let page = mem.get_page(page_number)?;
    match page.memory()[0] {
        LEAF => Ok(None),
        BRANCH => {
            let accessor = BranchAccessor::new(&page, key_size)?;
            (0..accessor.count_children())
                .map(|i| {
                    accessor
                        .child_page(i)
                        .ok_or_else(|| StorageError::invalid_child_pointer(page_number, i))
                })
                .collect::<Result<Vec<_>>>()
                .map(Some)
        }
        other => Err(StorageError::invalid_page_type(page_number, other)),
    }
}
