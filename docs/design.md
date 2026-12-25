# redb design

--------------------------------------------------------------------------------------------------

redb is a simple, portable, high-performance, ACID, embedded key-value store.

Each redb database contains a collection of tables, and supports a single writer and multiple
concurrent readers. redb uses MVCC to provide isolation, and provides a single isolation level:
serializable, in which all writes are applied sequentially.

Each table is a key-value mapping providing an interface similar to `BTreeMap`.

# File format
Logically, a redb database file consists of some metadata, and several B-trees:
* pending free tree: mapping from transaction ids to the list of pages they freed
* table tree: name -> table definition mapping of table names to their definitions
* data tree(s) (per one table): key -> value mapping for table

Except for the database metadata, all other data structures are copy-on-write.

All multi-byte integers are stored in little-endian order.

The database file begins with the database header, and is followed by one or more regions. Each region contains a
header, and a data section which is split into many pages. These regions allow for efficient, dynamic, growth of the
database file.

```
<-------------------------------------------- 8 bytes ------------------------------------------->
========================================== Super header ==========================================
---------------------------------------- Header (64 bytes) ---------------------------------------
| magic number                                                                                   |
| magic con.| god byte  | padding               | page size                                      |
| region header pages                           | region max data pages                          |
| number of full regions                        | data pages in trailing region                  |
| padding                                                                                        |
| padding                                                                                        |
| padding                                                                                        |
| padding                                                                                        |
------------------------------------ Commit slot 0 (128 bytes) -----------------------------------
| version   | user nn   | sys nn    | f-root nn | padding                                        |
| user root page number                                                                          |
| user root checksum                                                                             |
| user root checksum (cont.)                                                                     |
| user root length                                                                               |
| system root page number                                                                        |
| system root checksum                                                                           |
| system root checksum (cont.)                                                                   |
| system root length                                                                             |
| padding                                                                                        |
| padding                                                                                        |
| padding                                                                                        |
| padding                                                                                        |
| transaction id                                                                                 |
| slot checksum                                                                                  |
| slot checksum (cont.)                                                                          |
----------------------------------------- Commit slot 1 ------------------------------------------
|                                 Same layout as commit slot 0                                   |
---------------------------------- footer padding (192+ bytes) -----------------------------------
==================================================================================================
| Region header (unused as of v3)                                                                |
--------------------------------------------------------------------------------------------------
| Region data                                                                                    |
==================================================================================================
| ...more regions                                                                                |
==================================================================================================
```

## Database super-header

The database super-header is 512 bytes (rounded up to the nearest page) long, and consists of a header and two "commit slots".

### Database header (64 bytes)
The database header contains several immutable fields, such as the database page size, region size, and a magic number.
Transaction data is stored in a double buffered field, and the primary copy is managed by updating a single byte that
controls which transaction pointer is the primary.

* 9 bytes: magic number
* 1 byte: god byte
* 2 byte: padding
* 4 bytes: page size
* 4 bytes: region header pages
* 4 bytes: region max data pages
* 4 bytes: number of full regions
* 4 bytes: data pages in partial trailing region
* 32 bytes: padding to 64 bytes

`magic number` must be set to the ASCII letters 'redb' followed by 0x1A, 0x0A, 0xA9, 0x0D, 0x0A. This sequence is
inspired by the PNG magic number.

`god byte`, so named because this byte controls the state of the entire database, is a bitfield containing three flags:
* first bit: `primary_bit` flag which indicates whether transaction slot 0 or transaction slot 1 contains the latest commit.
* second bit: `recovery_required` flag, if set then the recovery process must be run when opening the database. This can be
  a full repair, in which the region tracker and regional allocator states -- described below -- are reconstructed by walking
  the btree from all active roots, or a quick-repair, in which the state is simply loaded from the allocator state table.
* third bit: `two_phase_commit` flag, which indicates whether the transaction in the primary slot was written using 2-phase
  commit. If so, the primary slot is guaranteed to be valid, and repair won't look at the secondary slot. This flag is always
  updated atomically along with the primary bit.

redb relies on the fact that this is a single byte to perform atomic commits.

`page size` is the size of a redb page in bytes

`region header pages` is the number of pages in each region's header

`region max data pages` is the maximum number of data pages in each region

`number of full regions` stores the number of full regions in the database. This can change during a transaction if the database
grows or shrinks. This field is only valid when the database does not need recovery. Otherwise it must be recalculated from the file length and verified

`pages in partial trailing region` all regions except the last must be full. This stores the number of pages in the last region.
This field is only valid when the database does not need recovery. Otherwise it must be recalculated from the file length and verified

### Transaction slot 0 (128 bytes):
* 1 byte: file format version number
* 1 byte: boolean indicating that user root page is non-null
* 1 byte: boolean indicating that system root page is non-null
* 1 byte: boolean indicating that freed table root page is non-null
* 4 bytes: padding to 64-bit aligned
* 8 bytes: user root page
* 16 bytes: user root checksum
* 8 bytes: user root length
* 8 bytes: system root page
* 16 bytes: system root checksum
* 8 bytes: system root length
* 40 bytes: padding
* 8 bytes: last committed transaction id
* 16 bytes: slot checksum

`version` the file format version of the database. This is stored in the transaction data, so that it can be atomically
changed during an upgrade.

`user root page` is the page number of the root of the user table tree.

`user root checksum` stores the XXH3_128bit checksum of the user root page, which in turn stores the checksum of its child pages.

`user root length` is the number of tables in the user table tree. This field is new in file format v2.

`system root page` is the page number of the root of the system table tree.

`system root checksum` stores the XXH3_128bit checksum of the system root page, which in turn stores the checksum of its child pages.

`system root length` is the number of tables in the system table tree. This field is new in file format v2.

`slot checksum` is the XXH3_128bit checksum of all the preceding fields in the transaction slot.

### Transaction slot 1 (128 bytes):
* Same layout as slot 0

### Region tracker
The region tracker is an array of `BtreeBitmap`s that tracks the page orders which are free in each region.
There are two different places it can be stored: on shutdown, it's written to a page in the data section of
a region, and when making a commit with quick-repair enabled, it's written to an entry in the allocator state
table. The former is valid only after a clean shutdown; the latter is usable even after a crash.
```
<-------------------------------------------- 8 bytes ------------------------------------------->
==================================================================================================
| num_allocators                                | sub_allocator_len                              |
| BtreeBitmap data...                                                                            |
==================================================================================================
```

A `BtreeBitmap` is a 64-way tree, where each node is a single value indicating whether any descendant is free.
These nodes are stored as single bits, packed into `u64` values. Every height of the tree is fully populated, except
the leaf layer.

* 4 bytes: tree height
* 4 bytes (repeating): ending offset of layers. Does not include the root layer
* n bytes: tree data

```
<-------------------------------------------- 8 bytes ------------------------------------------->
==================================================================================================
| height                                        | end offset...                                  |
==================================================================================================
| Tree data                                                                                      |
==================================================================================================
```

## Region layout
* 1 byte: region format version
* 3 bytes: padding
* 4 bytes: length of the allocator state in bytes
* n bytes: the allocator state

Each region consists of a header containing metadata -- primarily the allocation state of the region's pages -- and a
data section containing pages. Pages have a base size, which defaults to the OS page size, and are
variably sized in higher orders in power of 2 multiples of the base size. The format of pages is
described in the [following section](#b-tree-pages)

```
<-------------------------------------------- 8 bytes ------------------------------------------->
==================================================================================================
| version  | padding                            | allocator state length                         |
--------------------------------------------------------------------------------------------------
| Regional allocator state                                                                       |
==================================================================================================
| Region pages                                                                                   |
==================================================================================================
```

### Regional allocator state
The regional allocator is a buddy allocator and allocates pages within the region. Its buddy allocator implementation relies
on the `BtreeBitmap` described above and the `U64GroupedBitmap`. The btree map is used to track the
pages which are free, and the grouped bitmap is used to track the order at which a even address
range has been allocated
* 1 byte: max order
* 3 byte: padding to 32bits aligned
* 4 bytes: number of pages
* 4 byte (repeating): end offset of order allocator free state
* 4 byte (repeating): end offset of order allocator allocated page state
* n bytes: free index data
* n bytes: allocated data

Like the region tracker, there are two different places where the regional allocator state can be
stored. On shutdown, it's written to the region header as described above, and when making a commit
with quick-repair enabled, it's written to an entry in the allocator state table. The former is valid
only after a clean shutdown; the latter is usable even after a crash.

```
<-------------------------------------------- 8 bytes ------------------------------------------->
==================================================================================================
| max order | padding                           | number of pages                                |
--------------------------------------------------------------------------------------------------
| Order end offsets...                                                                           |
==================================================================================================
| Order allocator state...                                                                       |
==================================================================================================
```

## B-tree pages

Allocated pages may be of two types: b-tree branch pages, or b-tree leaf pages. The format of each is described below:

### Branch page:
* 1 byte: type
* 1 byte: padding to 16bit alignment
* 2 bytes: num_keys (number of keys)
* 4 byte: padding to 64bit alignment
* repeating (num_keys + 1 times):
* * 16 bytes: child page checksum
* repeating (num_keys + 1 times):
* * 8 bytes: page number
* (optional) repeating (num_keys times):
* * 4 bytes: key end. Ending offset of the key, exclusive
* repeating (num_keys times):
* * n bytes: key data
```
<-------------------------------------------- 8 bytes ------------------------------------------->
==================================================================================================
| type     | padding   | number of keys        | padding                                         |
--------------------------------------------------------------------------------------------------
| child page checksum (repeated num_keys + 1 times)                                              |
|                                                                                                |
--------------------------------------------------------------------------------------------------
| child page number (repeated num_keys + 1 times)                                                |
--------------------------------------------------------------------------------------------------
| (optional) key end (repeated num_keys times) | alignment padding                               |
==================================================================================================
| Key data                                                                                       |
==================================================================================================
```
`type` is `2` for a branch page

`num_keys` specifies the number of key in the page

`child page checksum` is an array of checksums of the child pages in the `page number` array

`page number` is an array of child page numbers

`key_end` is an array of ending offsets for the keys. It is optional, MUST NOT be stored for fixed width key types

`alignment padding` optional padding so that the key data begins at a multiple of the key type's required alignment

### Leaf page:
* 1 byte: type
* 1 byte: reserved (padding to 16bits aligned)
* 2 bytes: num_entries (number of pairs)
* (optional) repeating (num_entries times):
* * 4 bytes: key_end
* (optional) repeating (num_entries times):
* * 4 bytes: value_end
* repeating (num_entries times):
* * n bytes: key data
* repeating (num_entries times):
* * n bytes: value data
```
<-------------------------------------------- 8 bytes ------------------------------------------->
==================================================================================================
| type     | padding   | number of entries      | (optional) key end (repeated entries times)    |
--------------------------------------------------------------------------------------------------
| (optional) value end (repeated entries times) | (optional) key alignment padding               |
==================================================================================================
| Key data                                      | (optional) value alignment padding             |
==================================================================================================
| Value data                                                                                     |
==================================================================================================
```

`type` is `1` for a leaf page

`num_entries` specifies the number of key-value pairs in the leaf

`key_end` is an array of ending offsets for the keys. It is optional, MUST NOT be stored for fixed width key types

`value_end` is an array of ending offsets for the values. It is optional, MUST NOT be stored for fixed width value types

`key alignment padding` optional padding so that the key data begins at a multiple of the key type's required alignment

`value alignment padding` optional padding so that the value data begins at a multiple of the value type's required alignment

# Compression of values

Compression operates at the value level: each value is compressed *before* entering the B-tree. A compressed value carries a self-describing 5-byte envelope (1-byte flags + 4-byte original size). A value that does not shrink -- or that falls below the 64-byte minimum compression size -- is stored raw behind a 1-byte flags byte of `0x00`. When compression is enabled, every non-empty value carries that flags byte; it is what lets a reader distinguish the two cases without ambiguity, so it is stripped on read rather than being absent. The chosen algorithm is recorded in the database header and validated on open -- a database written with `compression_zstd` will refuse to open without that feature.

# Vector index (IVF-PQ)
An index `<name>` consists of tables in the user table tree. Applications cannot open them, since table names that
begin with `__ivfpq:` are reserved. Integers in values are little-endian.

| Table `__ivfpq:<name>:...` | Key | Value |
|---|---|---|
| `meta` | `"config"` | Settings, 48 bytes, see below |
| | `"model"` | Only in the states 2, 3, 5 and 6: hash of centroids and codebooks, 8 bytes |
| `centroids` | cluster (u32) | `dim` f32 |
| `codebooks` | subvector (u32) | 256 codewords of `dim / subvectors` f32 |
| `clusters` | cluster (u32) | The ids of the vectors in the cluster, sorted, followed by their PQ codes ("blob") |
| `recent` | cluster (u32), id (u64), both big-endian | PQ codes, or empty |
| | cluster + 2^31, section (u64), both big-endian | Which vectors of the blob are removed, one bit for each, see below |
| `assignments` | id (u64) | cluster (u32) |
| `vectors` | id (u64) | `dim` f32 |
| `vector_meta` | id (u64) | Metadata |

## Recent changes
A blob is always written as a whole. With 1000 vectors of 48 codes that is 64 KiB, so small changes go into the
table `recent` instead:

* A vector that comes into a cluster, or is replaced there, gets a row with its codes.
* A vector that leaves a cluster gets a row with an empty value. This does not depend on whether the blob contains it,
  which is not looked up.

The row decides: what the blob says about a vector that has a row in the same cluster does not count. So no vector is
found twice, or in an earlier version. Searches read the blob and the rows side by side, both in the order of the ids,
and get exactly the results that they would get from a merged blob.

A change of a cluster merges the rows into the blob, and deletes them, if there would be more rows than a 32nd of the
vectors in the blob (but at least 16 and at most 1024), or if the new blob has at most 2 KiB. A larger batch is
therefore written directly.

A storage of fixed capacity keeps some pages for deleting, and inserting fails when only those are left. Removing a
vector also has to write something, and may use them for this (`WriteTable::st_insert_for_removal`). It then merges the
cluster at once: the new blob takes more pages than a row, but the commit frees those of the old one, so that the kept
pages are not used up. If the blob does not fit into these pages, the removal gets a row after all. A row takes more
space than removing the vector frees at once, so several of them are replaced by bits as soon as these take less space.
The key is (cluster + 2^31, section), and a section is about up to 8192 vectors, by their position in the blob. The
first bit of a byte is the lowest one, and it is set if the vector is not in the cluster any more. Once so many vectors
are gone that the blob fits, or there is more space again, the next removal merges everything.

## State and format version
Byte 20 of the settings is the state:

| State | Meaning |
|---|---|
| 0 | Not trained. All vectors are in `vectors` |
| 1 | Trained. All vectors are in `clusters` |
| 2 | Being converted. Vectors without a row in `assignments` are only in `vectors` |
| 3 | Being converted. `vectors` still has rows that are not needed |
| 4, 5, 6 | Like 1, 2, 3, and `recent` may contain changes of the clusters |

In the states 0 to 3, the content of `recent` means nothing, and the table may be missing. It is emptied before a row is
written and the state changes to 4, 5 or 6. Only training again leads back from these.

Byte 33 is 1 if `recent` may contain rows for sections.

Bytes 40 to 48 are a hash of the centroids and codebooks. An application can have several handles for an index, and
each compares it before it uses those that it has in memory. It is 0 if the index was trained by an earlier version.

Byte 32 is the format version: 1, and in the states 2 to 6 it is 0. Versions before 0.7 do not know the states from 2
on. They do not search such an index. But they check only the format version when they open an index for writing, and
would remove vectors from it incorrectly. They refuse a trained index with format version 0, which was that of an
earlier format. Files with version 1 in the states 2 and 3 are read as well.

# Commit strategies

All data is checksumed when written, using a non-cryptographic Merkle tree with XXH3_128. This
allows a partially committed transaction to be detected and rolled back, after a crash.

All redb transactions are atomic, and use one of the following commit strategies.

## Non-durable commits
redb supports "non-durable" commits, meaning that there is no guarantee of durability. However, in the event of a crash
the database is still guaranteed to be consistent, and will return to either the last non-durable commit or the last
full commit that was made.
Non-durable commits are implemented with an in-memory flag that directs readers to read from the secondary page,
even though it is not yet promoted to the primary.
In the event of a crash, the database will simply rollback to the primary page and the allocator state can be safely
rebuilt via the normal repair process.
Note that freeing pages during a non-durable commit is not permitted, because it could be rolled back at anytime.

## 1-phase + checksum durable commits (1PC+C)
A reduced latency commit strategy is used by default. A commit is performed with a single `fsync`.
First, all data and checksums are written, along with a monotonically incrementing transaction
id, then the primary is flipped and `fsync` called. If a crash occurs, we must verify that the primary has a larger
transaction id and that all of its checksums are valid. If this check fails, then the database will replace the partially
updated primary with the secondary.

Below we give a brief correctness analysis of this 1-phase commit approach, and consider the different failure cases that could
occur during the fsync:

1. If all or none of the data for the transaction is written to disk, this strategy clearly works
2. If some, but not all the data is written, then there are a few cases to consider:
   1. If the bit controlling the primary page is not updated, then the transaction has no effect and this approach is safe
   2. If it is updated, then we must verify that the transaction was completely written, or roll it back:
      1. If none of the transaction data was written, we will detect that the transaction id is older, and roll it back
      2. If some, but not all was written, then the checksum verification will fail, and it will be rolled back.

## 2-phase durable commits (2PC)
A 2-phase commit strategy can also be used which mitigates a theoretical attack when handling malicious data
and when the attacker has high degree of control over the redb process (see below).
First, data is written to a new copy of the btree, second an `fsync` is performed,
finally the byte controlling which copy of the btree is the primary is flipped and a second `fsync` is performed.

### Security of 1PC+C
Given that the 1PC+C commit strategy relies on a non-cyptographic checksum (XXH3) there is, at least in theory, a way to attack it.
Users who need to accept malicious input are encouraged to use 2PC instead.

An attacker, could make a partially committed transaction appear as if it were completely committed.
The scenario would be something like:
```
table.insert(malicious_key, malicious_value);
table.insert(good_key, good_value);
txn.commit();
```
and the attacker wants the transaction to appear as:
```
table.insert(malicious_key, malicious_value);
txn.commit();
```
To do this they need to:
1) control the order in which pages are flushed to disk, so that the ones related to `good_key` are never written
2) introduce a crash during, or immediately before, the fsync() operation of the commit
3) ensure that the checksums for the partially written data are valid

With complete control over the workload, or read access to the database file (3) is possible, since XXH3 is not collision resistant.
However, it requires the attacker to have knowledge of the database contents, because the input to the checksum includes
many other values (all the other keys in the b-tree root, along with their child node numbers)

# MVCC (multi-version concurrency control)

redb uses MVCC to isolate transactions from one another. This is implemented on top of the copy-on-write
b-tree data structure which underlies most of redb. Read transactions make a private copy of the root
of the b-tree, and are registered in the database so that no pages that root references are freed.
When a write transaction frees a page it is pushed into a queue, and only reused after all read transactions
that could reference it have completed.

## Savepoints

Savepoints and rollback are implemented on the same MVCC structures. When a savepoint is created it
registers as a read transaction to preserve a snapshot of the database. Additionally, it saves a copy
of the page allocator state -- this is about 64kB per 1GB of values (assuming 4kb pages). To rollback
the database to a savepoint the root of the b-tree is restored, and the snapshot of the page allocator
is diff'ed against the currently allocated pages to determine which have been allocated since the savepoint
was created. These pages are then queued to be freed, completing the rollback.

Savepoints come in two varieties:
1. Ephemeral. These savepoints are immediately deallocated when they are dropped
2. Persistent. These savepoints are persisted in the database file and therefore across restarts.
   They are stored in a table inside the system table tree. They must be explicitly deallocated.

## Epoch based reclamation
As described above transactions and savepoints rely on epoch based reclamation of pages to ensure
that pages are only freed after they are no longer referenced. Care must be taken to ensure that a
page which is still referenced is never freed. The high level design is described below:

### Definitions
* Transaction states:
  * Uncommitted. An in-progress write transaction
  * Committed. A committed write transaction
  * Aborted. An aborted write transaction
  * Orphaned. A read or write transaction which is no longer referenced
  * Reclaimed. A write transaction which became orphaned and all of its pending free pages have
    been reclaimed
* Dirty page: a page that is allocated and the transaction in which it was allocated has not committed yet
* Committed page: a page that is allocated and the transaction in which it was allocated has committed
* Pending free page: a page that is allocated that is no longer reachable from the data tree or system
  tree roots, as of the associated transaction. These are stored in the freed tree.

### Invariants
The following invariants must be maintained
* Committed pages are never modified in-place
* Committed pages may only be freed by transitioning into the "pending free page" state, and after
  the associated transaction and all prior transactions have reached the Orphaned state
* Pages will only contain page pointers to pages in the same, or an earlier, transaction. This follows
  from the fact that committed pages are never modified, and transaction ids being monotonically increasing
* Freed tree must only contain pages in the pending free page state

### Key operations
#### Modification during write transactions
Write transactions uphold the required invariants through a very simple mechanism. All modifications
to commited pages are performed copy-on-write. That is a new page is allocated, modifications are
made in the new page, and a new b-tree is constructed to reference the new page. Dirty pages are
allowed to be modified in-place -- usually accomplished by freeing them.
The normal tables, system tables, and also the freed tree use this approach.
When a transaction aborts, all pages it allocated are immediately freed.

#### Savepoint restore
Restoring a savepoint brings all normal tables back to the state they were in when the savepoint was
captured. The savepoint system tables are unaffected, and the freed trees need to be put into a
consistent state.
Restoring the normal tables is trivial, since the savepoint captures the data root.

The freed table needs to be updated in two ways:
1) the restored data root from the savepoint must reference only committed pages, so we remove all
   pending free pages from future transactions that are in the data freed tree.
2) all pages that become unreachable by restoring the savepoint data root must be added to the freed
   table. This is done by adding all pages in the allocated pages table from the data tree to the
   data freed tree.

#### Database repair
To repair the database after an unclean shutdown we must:
1) Update the super header to reference the last fully committed transaction
2) Update the allocator state, so that it is consistent with all the database roots in the above
   transaction

If the last commit before the crash had quick-repair enabled, then these are both trivial. The
primary commit slot is guaranteed to be valid, because it was written using 2-phase commit, and
the corresponding allocator state is stored in the allocator state table.

Otherwise, we need to perform a full repair:

For (1), if the primary commit slot is invalid we switch to the secondary slot.

For (2), we rebuild the allocator state by walking the following trees and marking all referenced
pages as allocated:
* data tree
* system tree
* freed tree, and all pending free pages contained within
All pages referenced by a savepoint must be contained in the above, because it is either:
a) referenced directly by the data, system, or freed tree -- i.e. it's a committed page
b) it is not referenced, in which case it is in the pending free state and is contained in the freed tree

# Version changes
## v1
Initial file format

## v2
Added a length field to both btrees and tables. This allows for constant time `len()`

## v3
* Removed the freed tree. Instead, these pages are stored in two system tables, one for the data tree
and one for the system tree.
* Added an "allocated pages" system table which tracks the pages allocated by each transaction when
  a savepoint exists
* Removed the allocator state. Instead, the "quick repair" code path is used.

## v4
* Added the compression algorithm of the values to the database header

## v5
* Added the blob store. Its fields are in the commit slots, in space that was unused

Which of the versions 3 to 5 a file has depends on the features that it uses. All of them are
current.

# Compatibility promise
**Every release opens the files of all earlier releases, starting with 0.4.0, without losing data.**
If something has to be converted, this happens when the database is opened for writing, and a power
cut during the conversion does no harm. `tests/old_version_tests.rs` checks this with files that the
published releases wrote, with every kind of data in them.

What it does not cover:
* **Going back.** An older release may be unable to use a file after a newer one has opened it for
  writing. Make a backup before updating if you may have to go back.
* Encodings that an application defines itself, by implementing `Key` or `Value`.
* Data that a bug in an old release has already destroyed.

From 0.7.0 on, a release refuses to open a file in a format that it does not know. Earlier releases
can mistake a commit in a newer format for one that a power cut has damaged, and go back to the
commit before it.

Rules for changing the format, which keep this promise:
* New kinds of data go into new tables, with a version number if their layout may change.
* Any other change gets a new version number in the commit slot. The size of the slots, and the
  places of the version and the checksum in them, never change, because older releases have to
  recognize a newer format.
* Code that reads an old format is not removed.
* Each release adds a file that it wrote to `tests/data`, and a test that opens it.

# Graph vector index
A graph index consists of ordinary tables, so it needs nothing from the file format. `<name>` is the name
of the index. All numbers are little-endian.

| Table | Key | Value |
|---|---|---|
| `__graph:<name>:meta` | `"config"` | settings and state |
| `__graph:<name>:nodes` | `u64`: level (from bit 48), node number (47 bits) | record of the node on this level |
| `__graph:<name>:ids` | `u64`: id of the vector | `u64`: node number |
| `__graph:<name>:vmeta` | `u64`: id of the vector | metadata, encoded as for the IVF-PQ index |

`config` has 72 bytes, and begins with the version of the layout. Other versions than 1 are rejected.
* 1 byte: layout version
* 1 byte: metric. 0 is cosine, 1 Euclidean, 2 dot product
* 1 byte: highest level that has nodes
* 1 byte: zero
* 4 bytes: dimensions
* 2 bytes: how many nodes a new one is linked to
* 2 bytes: how many links a node may have
* 4 bytes: how many nodes an insert reads
* 4 bytes: how many nodes a search reads by default
* 4 bytes: zero
* 8 bytes: seed
* 8 bytes: number of vectors
* 8 bytes: next node number
* 8 bytes: node where searches begin, on the highest level
* 8 bytes: `f64`, mean of the sixth powers of the lengths of the last vectors inserted, about 1024 of them, of which
  each counts at most 300 times the mean. Only for the dot product
* 8 bytes: zero

The record of a node:
* 8 bytes: id of the vector
* 1 byte: highest level of the node. It has a record on each level up to this one
* 1 byte: 1 if the vector was removed, and the node only stays for its links
* 6 bytes: zero
* 4 bytes per dimension: the vector, `f32`. Normalized for the cosine distance
* repeating for each link:
* * 6 bytes: node number. The highest bit is 1 if the link is kept
* * 8 bytes: id of the vector it leads to
* * 4 bytes: `f32`, factor
* * 4 bytes: `f32`, offset
* * 1 bit per dimension: signs. At least 128 bits, and a multiple of 64

**Links.** Let `P` be the rotation given by the seed, and `v = P(b - a)` for a link from `a` to `b`. The signs are
those of `v`, `factor = |v|^2 / sum(|v_i|)`, and `offset = |v|^2 + 2 * factor * <signs, P(a)>`. This estimates the
distance of a query `q` from `b`, without reading `b`: `|q - a|^2 + offset - 2 * factor * <signs, P(q)>`, or
`<q, a> + factor * <signs, P(q)>` for the dot product. The rotation is described in `src/graph_index/quantize.rs`.
Changing it, or how the seed is used, needs a new layout version.

**Invariants**, which `verify` checks:
* A link from `a` to `b` exists if and only if one from `b` to `a` does, or `b` was deleted while there was little
  space. Such a link is not kept. It leads nowhere, because node numbers are not used again.
* On both sides, it is either kept or not. The kept links of a level are a tree of all its nodes, so there is a way
  between any two of them.
* A node that is marked as removed belongs to no vector. On the highest level that it still has, it has at least three
  kept links.
* All node numbers are below the next one in the settings.

A new vector for an existing id gets a new node with the next number, so no code is ever outdated. Only after `clear()`,
which removes all nodes, the numbers begin at 0 again.

**Every node can be reached.** A node that nothing leads to would never be found, and with only local rules this
happens: a node with too many links gives one up that was the last one of another node, or a group of nodes is cut off
as a whole. So one link of each new node is kept, which makes a tree. Only links that are not kept are ever given up.
If a node is removed, the parts of the tree around it are connected again: by links that exist already, or else by the
shortest new ones, for which a full node gives up a link that is not kept. If all links of a node are kept already,
another node of its part has room: following kept links without turning back ends at a node with only one.

**Removing on a full storage.** Removing a node changes the records of all nodes around it, up to 40 by default, and
each can be on another page. A full storage of fixed capacity keeps fewer pages than that for deleting. If they do not
fit without this reserve, a removal changes as little as possible, and makes no record longer:
* The node is marked as removed. Searches still go through it, but do not return it.
* If it has one kept link, it is deleted. If it has two, it is deleted, and the nodes they lead to get a kept link to
  each other instead. This changes few records. Links to it that are not kept stay.
* If it has more, it stays. Each further removal looks at the removed nodes around the deleted ones again. In a tree
  whose inner nodes have three links or more, more than half of the nodes are ends. So on the highest level there are
  always fewer nodes left over than vectors. On a lower level, a node with fewer links stays only while it is also on
  the level above. Without vectors, none is left on any level.

An insert or a removal that finds a removed node next to it deletes it completely if there is enough space again.

**Filters.** A link has the id of the vector it leads to, so a search with a filter reads all vectors near the query
that match, but of the others only the nearest ones and then one in four (one in two for the dot product), to see where to go on. It compares all that
match instead as soon as that seems to need fewer reads.

The number of nodes such a search may read is limited, and with it the number of seen nodes it can still get to. It
forgets the ones that are farther away, so its memory does not depend on the size of the index. It would not have read
them anyway. If another link leads to one of them and estimates it to be nearer, it is seen again.
A search without a filter only has to remember the nodes it has read, so that it reads none twice, and those it may still
read. Once it has seen many more, it forgets the others.

**Changes that fail.** An insert changes several tables. If one of these changes fails, the transaction can no longer
be committed.

**One record per node.** The vector and the codes of its neighbours share a record, so a step of a search reads one
record, and gets the exact distance of one node and estimates for all its neighbours. A record that changes is
written with the vector, which has not changed. The alternatives read more for the same recall. See
"Graph index" in `BENCHMARKS.md` for the measurements.

# Assumptions about underlying media
redb is designed to be safe even in the event of power failure or on poorly behaved media.
Therefore, we make only a few assumptions about the guarantees provided by the underlying filesystem:
1. single byte writes are atomic: i.e., each byte will be written completely or not at all,
   even in the event of a power failure
2. following an `fsync` operation writes are durable
3. ["powersafe overwrite"](https://www.sqlite.org/psow.html): When an application writes
   a range of bytes in a file, no bytes outside of that range will change,
   even if the write occurs just before a crash or power failure. sqlite makes this same
   assumption, by default, in all modern versions.
