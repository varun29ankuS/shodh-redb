//! Scans by prefix, and reading many keys at once, compared to a `BTreeMap`.

#![cfg(not(target_os = "wasi"))]

use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::{Index, select};
use shodh_redb::backends::InMemoryBackend;
use shodh_redb::{
    AccessGuard, Builder, CdcConfig, ChangeOp, Database, Key, KeyPrefix, MultimapTableDefinition,
    Range, ReadVerification, ReadableDatabase, ReadableMultimapTable, ReadableTable,
    ReadableTableMetadata, TableDefinition, TableStats, TtlTableDefinition, Value,
};
use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::ops::RangeBounds;
use std::time::Duration;

const BYTES: TableDefinition<&[u8], &[u8]> = TableDefinition::new("bytes");
const STRINGS: TableDefinition<&str, u64> = TableDefinition::new("strings");
const OWNED_STRINGS: TableDefinition<String, u64> = TableDefinition::new("owned strings");
const NUMBERS: TableDefinition<u64, &[u8]> = TableDefinition::new("numbers");

fn database(compress: bool) -> Database {
    let mut builder = Builder::new();
    builder.set_read_verification(ReadVerification::Full);
    if compress {
        #[cfg(feature = "compression_lz4")]
        builder.set_compression(shodh_redb::CompressionConfig::Lz4);
    }
    builder.create_with_backend(InMemoryBackend::new()).unwrap()
}

/// Mostly bytes at which prefixes are difficult, and few enough of them that keys
/// often have common prefixes. Some keys are long, so that branches have few
/// children and trees are high.
fn key() -> impl Strategy<Value = Vec<u8>> {
    let byte = || select(vec![0x00u8, 0x01, 0x61, 0xFE, 0xFF, 0xFF, 0x00]);
    (
        vec(byte(), 0..6),
        byte(),
        prop_oneof![Just(0usize), 0..400usize],
    )
        .prop_map(|(mut key, filler, len)| {
            key.resize(key.len() + len, filler);
            key
        })
}

fn value() -> impl Strategy<Value = Vec<u8>> {
    prop_oneof![
        vec(any::<u8>(), 0..20),
        (any::<u8>(), 0..1500usize).prop_map(|(byte, len)| vec![byte; len]),
    ]
}

type Model = BTreeMap<Vec<u8>, Vec<u8>>;
type Entry = (Vec<u8>, Vec<u8>);

type Guard<'a> = AccessGuard<'a, &'static [u8]>;

fn entry(x: shodh_redb::Result<(Guard, Guard)>) -> Entry {
    let (key, value) = x.unwrap();
    (key.value().to_vec(), value.value().to_vec())
}

fn check_prefix(
    table: &impl ReadableTable<&'static [u8], &'static [u8]>,
    model: &Model,
    prefix: &[u8],
) {
    let expected: Vec<Entry> = model
        .iter()
        .filter(|(key, _)| key.starts_with(prefix))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let forwards: Vec<Entry> = table.prefix(prefix).unwrap().map(entry).collect();
    assert_eq!(forwards, expected, "{prefix:x?}");
    let mut backwards: Vec<Entry> = table.prefix(prefix).unwrap().rev().map(entry).collect();
    backwards.reverse();
    assert_eq!(backwards, expected, "{prefix:x?} backwards");

    // From both ends, until they meet
    let mut iter = table.prefix(prefix).unwrap();
    let (mut front, mut back) = (vec![], vec![]);
    for i in 0.. {
        let next = if i % 3 == 0 {
            iter.next_back()
        } else {
            iter.next()
        };
        match next {
            None => break,
            Some(x) if i % 3 == 0 => back.push(entry(x)),
            Some(x) => front.push(entry(x)),
        }
    }
    assert!(iter.next().is_none() && iter.next_back().is_none());
    front.extend(back.into_iter().rev());
    assert_eq!(front, expected, "{prefix:x?} from both ends");
}

fn check_get_many(
    table: &impl ReadableTable<&'static [u8], &'static [u8]>,
    model: &Model,
    keys: &[Vec<u8>],
) {
    let slices: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let values = table.get_many(&slices).unwrap();
    assert_eq!(values.len(), keys.len());
    for (key, value) in keys.iter().zip(&values) {
        assert_eq!(
            value.as_ref().map(AccessGuard::value),
            model.get(key).map(Vec::as_slice),
            "{key:x?}"
        );
    }
}

#[derive(Clone, Debug)]
enum Op {
    Insert(Vec<u8>, Vec<u8>),
    Remove(Index),
}

fn ops(count: usize) -> impl Strategy<Value = Vec<Op>> {
    vec(
        prop_oneof![
            3 => (key(), value()).prop_map(|(key, value)| Op::Insert(key, value)),
            1 => any::<Index>().prop_map(Op::Remove),
        ],
        0..count,
    )
}

fn apply(txn: &shodh_redb::WriteTransaction, model: &mut Model, ops: &[Op]) {
    let mut table = txn.open_table(BYTES).unwrap();
    for op in ops {
        match op {
            Op::Insert(key, value) => {
                table.insert(key.as_slice(), value.as_slice()).unwrap();
                model.insert(key.clone(), value.clone());
            }
            Op::Remove(index) if !model.is_empty() => {
                let key = index
                    .get(&model.keys().cloned().collect::<Vec<_>>())
                    .clone();
                table.remove(key.as_slice()).unwrap();
                model.remove(&key);
            }
            Op::Remove(_) => {}
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(150))]

    #[test]
    fn matches_btreemap(
        committed in ops(300),
        uncommitted in ops(60),
        random in vec(key(), 0..12),
        cuts in vec((any::<Index>(), 0..8usize), 0..12),
        existing in vec(any::<Index>(), 0..80),
        drained in any::<Index>(),
        compress in any::<bool>(),
    ) {
        let db = database(compress);
        let mut model = Model::new();
        let txn = db.begin_write().unwrap();
        apply(&txn, &mut model, &committed);
        txn.commit().unwrap();
        let before = model.clone();
        let txn = db.begin_write().unwrap();
        apply(&txn, &mut model, &uncommitted);

        // Prefixes of keys, keys, and more than a key
        let all: Vec<Vec<u8>> = before.keys().chain(model.keys()).cloned().collect();
        let mut prefixes = random.clone();
        prefixes.extend([vec![], vec![0xFF], vec![0xFF; 3], vec![0xFF; 500], vec![0]]);
        let mut keys = random;
        if !all.is_empty() {
            for (index, len) in &cuts {
                let key = index.get(&all);
                prefixes.push(key[..key.len().min(*len)].to_vec());
                prefixes.push(key.clone());
                prefixes.push([key.as_slice(), &[0]].concat());
            }
            keys.extend(existing.iter().map(|index| index.get(&all).clone()));
        }

        {
            let mut table = txn.open_table(BYTES).unwrap();
            for prefix in &prefixes {
                check_prefix(&table, &model, prefix);
            }
            check_get_many(&table, &model, &keys);

            let prefix = drained.get(&prefixes);
            let removed = table.drain_prefix(prefix.as_slice()).unwrap();
            let len = model.len();
            model.retain(|key, _| !key.starts_with(prefix));
            prop_assert_eq!(removed, (len - model.len()) as u64);
            check_prefix(&table, &model, &[]);
            check_get_many(&table, &model, &keys);
        }
        // The previous transaction is not affected
        let check = |model: &Model| {
            let txn = db.begin_read().unwrap();
            let table = txn.open_table(BYTES).unwrap();
            for prefix in &prefixes {
                check_prefix(&table, model, prefix);
            }
            check_get_many(&table, model, &keys);
        };
        check(&before);
        txn.commit().unwrap();
        check(&model);
    }

    #[test]
    fn strings_match_btreemap(
        // The first and last characters of every encoded length, of which most have no successor
        // that is valid UTF-8 when their last byte is incremented
        keys in vec(vec(select(vec![
            '\0', 'a', '\u{7f}', '\u{80}', '\u{7ff}', '\u{800}', '\u{d7ff}', '\u{e000}',
            '\u{ffff}', '\u{10000}', '\u{10ffff}',
        ]), 0..4), 1..200),
        cut in 0..4usize,
    ) {
        let db = database(false);
        let txn = db.begin_write().unwrap();
        let mut table = txn.open_table(STRINGS).unwrap();
        let mut owned = txn.open_table(OWNED_STRINGS).unwrap();
        let mut model = BTreeMap::new();
        for (key, i) in keys.iter().zip(0..) {
            let key: String = key.iter().collect();
            table.insert(key.as_str(), i).unwrap();
            owned.insert(&key, i).unwrap();
            model.insert(key, i);
        }
        for key in &keys {
            let prefix: String = key.iter().take(cut).collect();
            let expected: Vec<(String, u64)> = model
                .iter()
                .filter(|(key, _)| key.starts_with(&prefix))
                .map(|(key, value)| (key.clone(), *value))
                .collect();
            let found: Vec<(String, u64)> = table
                .prefix(&prefix)
                .unwrap()
                .map(|x| x.map(|(key, value)| (key.value().to_string(), value.value())).unwrap())
                .collect();
            prop_assert_eq!(&found, &expected);
            let mut found: Vec<(String, u64)> = owned
                .prefix(prefix.as_str())
                .unwrap()
                .rev()
                .map(|x| x.map(|(key, value)| (key.value(), value.value())).unwrap())
                .collect();
            found.reverse();
            prop_assert_eq!(&found, &expected);
        }
    }

    // Integers are not compared byte by byte
    #[test]
    fn many_numbers_match_btreemap(
        stored in vec(0..70_000u64, 0..600),
        wanted in vec(0..70_000u64, 0..300),
        compress in any::<bool>(),
    ) {
        let db = database(compress);
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(NUMBERS).unwrap();
            for key in &stored {
                table.insert(key, [*key as u8; 100].as_slice()).unwrap();
            }
        }
        txn.commit().unwrap();
        let mut wanted = wanted;
        wanted.extend(stored.iter().rev().step_by(2));
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(NUMBERS).unwrap();
        for (key, value) in wanted.iter().zip(table.get_many(&wanted).unwrap()) {
            let expected = stored.contains(key).then_some([*key as u8; 100]);
            prop_assert_eq!(value.as_ref().map(|x| x.value()), expected.as_ref().map(|x| x.as_slice()));
        }
    }
}

/// Compares a scan to the keys for which `matches` is true.
fn check_tuples<K, P>(
    keys: &[K::SelfType<'_>],
    prefix: P,
    matches: impl Fn(&K::SelfType<'_>) -> bool,
) -> usize
where
    K: Key + 'static,
    P: KeyPrefix<K>,
{
    let db = database(false);
    let txn = db.begin_write().unwrap();
    let mut table = txn
        .open_table(TableDefinition::<K, u64>::new("tuples"))
        .unwrap();
    for (key, i) in keys.iter().zip(0..) {
        table.insert(key, i).unwrap();
    }
    let bytes = |key: &K::SelfType<'_>| K::as_bytes(key).as_ref().to_vec();
    let expected: Vec<Vec<u8>> = table
        .iter()
        .unwrap()
        .map(|x| x.unwrap().0)
        .filter(|key| matches(&key.value()))
        .map(|key| bytes(&key.value()))
        .collect();
    let found: Vec<Vec<u8>> = table
        .prefix(prefix)
        .unwrap()
        .map(|x| bytes(&x.unwrap().0.value()))
        .collect();
    assert_eq!(found, expected);
    found.len()
}

#[test]
fn tuples() {
    // Numbers for which the order of the bytes is not the order of the values
    let numbers = [0u64, 1, 2, 255, 256, 257, 511, 512, 65_536, u64::MAX];
    let mut fixed = vec![];
    for a in numbers {
        for b in 0..200u32 {
            fixed.push((a, b * 7));
        }
    }
    for a in numbers {
        assert_eq!(
            check_tuples::<(u64, u32), _>(&fixed, (a,), |x| x.0 == a),
            200
        );
    }
    check_tuples::<(u64, u32), _>(&fixed, (3,), |x| x.0 == 3);

    // The lengths of all but the last element are stored first, in one to five bytes
    let long = "x".repeat(300);
    let strings = ["", "a", "aa", "ab", "b", "\u{10ffff}", &long];
    let mut variable = vec![];
    for a in strings {
        for b in numbers {
            for c in strings {
                variable.push((a, b, c, 1i32));
                variable.push((a, b, c, -1i32));
            }
        }
    }
    type Variable = (&'static str, u64, &'static str, i32);
    for a in strings {
        assert_eq!(
            check_tuples::<Variable, _>(&variable, (a,), |x| x.0 == a),
            140
        );
        assert_eq!(
            check_tuples::<Variable, _>(&variable, (a, 256), |x| x.0 == a && x.1 == 256),
            14
        );
        assert_eq!(
            check_tuples::<Variable, _>(&variable, (a, 256, "a"), |x| (x.0, x.1, x.2)
                == (a, 256, "a")),
            2
        );
    }
    check_tuples::<Variable, _>(&variable, ("aaa",), |x| x.0 == "aaa");

    let nested: Vec<((u8, &str), &[u8])> = vec![
        ((1, "a"), b"1"),
        ((1, "a"), b""),
        ((1, "ab"), b"1"),
        ((2, "a"), b"1"),
    ];
    assert_eq!(
        check_tuples::<((u8, &'static str), &'static [u8]), _>(&nested, ((1, "a"),), |x| x.0
            == (1, "a")),
        2
    );
}

#[test]
fn byte_arrays() {
    const ARRAYS: TableDefinition<[u8; 2], ()> = TableDefinition::new("arrays");
    const REFERENCES: TableDefinition<&[u8; 2], ()> = TableDefinition::new("references");
    let db = database(false);
    let txn = db.begin_write().unwrap();
    let mut arrays = txn.open_table(ARRAYS).unwrap();
    let mut references = txn.open_table(REFERENCES).unwrap();
    for i in 0..=u16::MAX {
        let [low, high] = i.to_le_bytes();
        arrays.insert([high, low], ()).unwrap();
        references.insert(&[high, low], ()).unwrap();
    }
    assert!(arrays.stats().unwrap().tree_height() > 1);
    for first in [0, 1, 0x7F, 0x80, 0xFE, 0xFF] {
        let expected: Vec<[u8; 2]> = (0..=255).map(|second| [first, second]).collect();
        let found = arrays.prefix(&[first]).unwrap();
        assert_eq!(
            found.map(|x| x.unwrap().0.value()).collect::<Vec<_>>(),
            expected
        );
        let found = references.prefix(&[first]).unwrap();
        assert_eq!(
            found.map(|x| *x.unwrap().0.value()).collect::<Vec<_>>(),
            expected
        );
    }
    assert_eq!(arrays.prefix(&[0xFF, 0xFF]).unwrap().count(), 1);
    assert_eq!(arrays.prefix(&[0xFF; 3]).unwrap().count(), 0);
    assert_eq!(arrays.prefix(&[]).unwrap().count(), 65_536);
}

#[test]
fn high_tree() {
    for compress in [false, true] {
        let db = database(compress);
        let mut model = Model::new();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(BYTES).unwrap();
            for user in 0..100u64 {
                for item in 0..40u64 {
                    let mut key = format!("user:{user}:{item}:").into_bytes();
                    key.resize(300, 0xFF);
                    let value = (user * 100 + item).to_le_bytes().repeat(40);
                    table.insert(key.as_slice(), value.as_slice()).unwrap();
                    model.insert(key, value);
                }
            }
            assert!(table.stats().unwrap().tree_height() >= 4);
            // Branches keep the keys that separated their children
            for user in (0..100).step_by(3) {
                let prefix = format!("user:{user}:");
                assert_eq!(table.drain_prefix(prefix.as_bytes()).unwrap(), 40);
                model.retain(|key, _| !key.starts_with(prefix.as_bytes()));
            }
            assert!(table.stats().unwrap().tree_height() >= 4);
        }
        txn.commit().unwrap();
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(BYTES).unwrap();
        for user in 0..101 {
            for prefix in [
                format!("user:{user}"),
                format!("user:{user}:"),
                format!("user:{user}:1"),
            ] {
                check_prefix(&table, &model, prefix.as_bytes());
            }
        }
        for prefix in ["", "u", "user:", "user;", "t", "v"] {
            check_prefix(&table, &model, prefix.as_bytes());
        }
        let mut keys: Vec<Vec<u8>> = model.keys().rev().cloned().collect();
        keys.push(b"user:3:1:".to_vec());
        keys.extend_from_within(100..200);
        check_get_many(&table, &model, &keys);
    }
}

#[test]
fn empty_table_and_no_keys() {
    let db = database(false);
    let txn = db.begin_write().unwrap();
    let mut table = txn.open_table(BYTES).unwrap();
    let none: [&[u8]; 0] = [];
    assert!(table.get_many(&none).unwrap().is_empty());
    assert!(
        table
            .get_many(&[b"a".as_slice(), b""])
            .unwrap()
            .iter()
            .all(Option::is_none)
    );
    assert_eq!(table.prefix(b"").unwrap().count(), 0);
    assert_eq!(table.drain_prefix(b"").unwrap(), 0);
    table.insert(b"".as_slice(), b"1".as_slice()).unwrap();
    assert!(table.get_many(&none).unwrap().is_empty());
    assert_eq!(table.prefix(b"").unwrap().count(), 1);
    assert_eq!(table.prefix(b"\0").unwrap().count(), 0);
}

/// A table that only has the methods which existed before these.
struct Wrapper<K, V, T>(T, PhantomData<(K, V)>);

impl<K: Key + 'static, V: Value + 'static, T: ReadableTable<K, V>> ReadableTable<K, V>
    for Wrapper<K, V, T>
{
    fn get<'a>(
        &self,
        key: impl Borrow<K::SelfType<'a>>,
    ) -> shodh_redb::Result<Option<AccessGuard<'_, V>>> {
        self.0.get(key)
    }

    fn range<'a, KR>(&self, range: impl RangeBounds<KR> + 'a) -> shodh_redb::Result<Range<'_, K, V>>
    where
        KR: Borrow<K::SelfType<'a>> + 'a,
    {
        self.0.range(range)
    }

    fn first(&self) -> shodh_redb::Result<Option<(AccessGuard<'_, K>, AccessGuard<'_, V>)>> {
        self.0.first()
    }

    fn last(&self) -> shodh_redb::Result<Option<(AccessGuard<'_, K>, AccessGuard<'_, V>)>> {
        self.0.last()
    }
}

impl<K: Key + 'static, V: Value + 'static, T: ReadableTable<K, V>> ReadableTableMetadata
    for Wrapper<K, V, T>
{
    fn stats(&self) -> shodh_redb::Result<TableStats> {
        self.0.stats()
    }

    fn len(&self) -> shodh_redb::Result<u64> {
        self.0.len()
    }
}

#[test]
fn default_methods() {
    let db = database(false);
    let mut model = Model::new();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(BYTES).unwrap();
        for i in 0..2000u32 {
            let key = format!("{}:{i}", i % 7).into_bytes();
            table.insert(key.as_slice(), [1; 50].as_slice()).unwrap();
            model.insert(key, vec![1; 50]);
        }
    }
    txn.commit().unwrap();
    let txn = db.begin_read().unwrap();
    let table = Wrapper(txn.open_table(BYTES).unwrap(), PhantomData);
    for prefix in ["", "3:", "3:1", "6:", "7:"] {
        check_prefix(&table, &model, prefix.as_bytes());
    }
    let keys: Vec<Vec<u8>> = model
        .keys()
        .rev()
        .step_by(3)
        .cloned()
        .chain([vec![]])
        .collect();
    check_get_many(&table, &model, &keys);
}

#[test]
fn guards_keep_the_transaction() {
    let db = database(false);
    let txn = db.begin_write().unwrap();
    txn.open_table(STRINGS).unwrap().insert("a:1", 1).unwrap();
    txn.commit().unwrap();
    let (mut range, values) = {
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(STRINGS).unwrap();
        (
            table.prefix("a:").unwrap(),
            table.get_many(&["a:1"]).unwrap(),
        )
    };
    for i in 0..50 {
        let txn = db.begin_write().unwrap();
        txn.open_table(STRINGS)
            .unwrap()
            .insert("a:1", i + 2)
            .unwrap();
        txn.commit().unwrap();
    }
    assert_eq!(range.next().unwrap().unwrap().1.value(), 1);
    assert_eq!(values[0].as_ref().unwrap().value(), 1);
}

#[test]
fn multimap() {
    const TABLE: MultimapTableDefinition<&str, u64> = MultimapTableDefinition::new("multimap");
    let scan = |table: &dyn Fn(&str) -> Vec<(String, u64)>, users: &[u64]| {
        for user in 0..10 {
            // The first key has so many values that they have a tree of their own
            let expected = if users.contains(&user) { 1000 + 30 } else { 0 };
            let found = table(&format!("user:{user}:"));
            assert_eq!(found.len(), expected);
            assert!(found.is_sorted());
        }
    };
    for compress in [false, true] {
        let db = database(compress);
        let all: Vec<u64> = (0..10).collect();
        let kept: Vec<u64> = (0..10).filter(|user| *user != 2).collect();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_multimap_table(TABLE).unwrap();
            for user in 0..10 {
                for i in 0..1000 {
                    table.insert(format!("user:{user}:").as_str(), i).unwrap();
                }
                for i in 0..30 {
                    table
                        .insert(format!("user:{user}:{i}").as_str(), i)
                        .unwrap();
                }
            }
            let collect = |range: shodh_redb::MultimapRange<'_, &'static str, u64>| {
                range
                    .flat_map(|x| {
                        let (key, values) = x.unwrap();
                        let key = key.value().to_string();
                        values.map(move |value| (key.clone(), value.unwrap().value()))
                    })
                    .collect::<Vec<_>>()
            };
            scan(&|prefix| collect(table.prefix(prefix).unwrap()), &all);
            assert_eq!(table.drain_prefix("user:2:").unwrap(), 31);
            assert_eq!(table.len().unwrap(), 9 * 1030);
            scan(&|prefix| collect(table.prefix(prefix).unwrap()), &kept);
        }
        txn.commit().unwrap();
        let txn = db.begin_read().unwrap();
        let table = txn.open_multimap_table(TABLE).unwrap();
        let keys = |prefix: &str| -> Vec<String> {
            let range = table.prefix(prefix).unwrap().rev();
            range.map(|x| x.unwrap().0.value().to_string()).collect()
        };
        assert_eq!(keys("user:2:"), [""; 0]);
        assert_eq!(keys("user:3:").len(), 31);
        assert_eq!(keys("user:3:").last().unwrap(), "user:3:");
    }
}

#[test]
fn ttl() {
    const TABLE: TtlTableDefinition<&str, u64> = TtlTableDefinition::new("ttl");
    let db = database(false);
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_ttl_table(TABLE).unwrap();
        table.insert("a:1", 1).unwrap();
        table.insert_with_ttl("a:2", 2, Duration::ZERO).unwrap();
        table
            .insert_with_ttl("a:3", 3, Duration::from_secs(3600))
            .unwrap();
        table.insert("b:1", 4).unwrap();
    }
    txn.commit().unwrap();
    {
        let txn = db.begin_read().unwrap();
        let table = txn.open_ttl_table(TABLE).unwrap();
        let found: Vec<u64> = table
            .prefix("a:")
            .unwrap()
            .map(|x| x.unwrap().1.value())
            .collect();
        assert_eq!(found, [1, 3]);
        let found: Vec<u64> = table
            .prefix("a:")
            .unwrap()
            .rev()
            .map(|x| x.unwrap().1.value())
            .collect();
        assert_eq!(found, [3, 1]);
        let values = table.get_many(&["b:1", "a:2", "a:3", "c"]).unwrap();
        let values: Vec<Option<u64>> = values
            .iter()
            .map(|x| x.as_ref().map(|x| x.value()))
            .collect();
        assert_eq!(values, [Some(4), None, Some(3), None]);
    }
    let txn = db.begin_write().unwrap();
    let mut table = txn.open_ttl_table(TABLE).unwrap();
    // Also the one that has expired
    assert_eq!(table.drain_prefix("a:").unwrap(), 3);
    assert_eq!(table.len_with_expired().unwrap(), 1);
}

#[test]
fn change_data_capture() {
    const MULTIMAP: MultimapTableDefinition<&str, u64> = MultimapTableDefinition::new("multimap");
    let mut builder = Builder::new();
    builder.set_cdc(CdcConfig {
        enabled: true,
        retention_max_txns: 0,
    });
    let db = builder.create_with_backend(InMemoryBackend::new()).unwrap();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(STRINGS).unwrap();
        for i in 0..600 {
            table.insert(format!("a:{i:03}").as_str(), i).unwrap();
        }
        table.insert("b:1", 1).unwrap();
        table.insert("c:1", 1).unwrap();
        table.insert("c:2", 2).unwrap();
        table.insert("c:3", 3).unwrap();
        let mut multimap = txn.open_multimap_table(MULTIMAP).unwrap();
        multimap.insert("a:1", 1).unwrap();
        multimap.insert("a:1", 2).unwrap();
        multimap.insert("b:1", 3).unwrap();
    }
    txn.commit().unwrap();
    let before = db
        .begin_read()
        .unwrap()
        .latest_cdc_transaction_id()
        .unwrap()
        .unwrap();

    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(STRINGS).unwrap();
        assert_eq!(table.drain_prefix("a:").unwrap(), 600);
        // Only what is read from the iterator is removed
        let mut extracted = table
            .extract_prefix_if("c:", |_, value| value != 2)
            .unwrap();
        assert_eq!(extracted.next_back().unwrap().unwrap().0.value(), "c:3");
        drop(extracted);
        assert_eq!(table.len().unwrap(), 3);
        let mut multimap = txn.open_multimap_table(MULTIMAP).unwrap();
        assert_eq!(multimap.drain_prefix("a:").unwrap(), 1);
    }
    txn.commit().unwrap();

    let changes = db.begin_read().unwrap().read_cdc_since(before).unwrap();
    let mut expected: Vec<(&str, String, u64)> = (0..600)
        .map(|i| ("strings", format!("a:{i:03}"), i))
        .collect();
    expected.push(("strings", "c:3".to_string(), 3));
    expected.push(("multimap", "a:1".to_string(), 1));
    expected.push(("multimap", "a:1".to_string(), 2));
    assert_eq!(changes.len(), expected.len());
    for (change, (table, key, value)) in changes.iter().zip(expected) {
        assert_eq!(change.op, ChangeOp::Delete);
        assert_eq!(change.table_name, table);
        assert_eq!(change.key, key.as_bytes());
        assert_eq!(
            change.old_value.as_deref(),
            Some(value.to_le_bytes().as_slice())
        );
        assert_eq!(change.new_value, None);
    }
}

type BulkDelete = fn(&mut shodh_redb::Table<&str, u64>) -> u64;

/// Every entry that is removed replaces the pages on its path. These have to be
/// reused before all entries are removed, or the file grows by several pages for
/// each entry.
#[test]
fn bulk_deletes_do_not_grow_the_file() {
    let deletes: [(&str, BulkDelete); 6] = [
        ("drain_prefix", |t| t.drain_prefix("1:").unwrap()),
        ("drain", |t| t.drain("1:".."2").unwrap()),
        ("retain", |t| {
            let before = t.len().unwrap();
            t.retain(|key, _| !key.starts_with("1:")).unwrap();
            before - t.len().unwrap()
        }),
        ("extract_if", |t| {
            let removed = t.extract_if(|key, _| key.starts_with("1:")).unwrap();
            removed.collect::<Result<Vec<_>, _>>().unwrap().len() as u64
        }),
        ("extract_if from the back", |t| {
            let removed = t.extract_if(|key, _| key.starts_with("1:")).unwrap();
            removed.rev().collect::<Result<Vec<_>, _>>().unwrap().len() as u64
        }),
        ("extract_prefix_if", |t| {
            let removed = t.extract_prefix_if("1:", |_, _| true).unwrap();
            removed.collect::<Result<Vec<_>, _>>().unwrap().len() as u64
        }),
    ];
    for (name, delete) in deletes {
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut builder = Builder::new();
        builder.set_region_size(1024 * 1024);
        let mut db = builder.create(file.path()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(STRINGS).unwrap();
            for i in 0..40_000 {
                table.insert(format!("{}:{i}", i % 2).as_str(), i).unwrap();
            }
        }
        txn.commit().unwrap();
        let before = file.as_file().metadata().unwrap().len();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(STRINGS).unwrap();
            assert_eq!(delete(&mut table), 20_000, "{name}");
            assert_eq!(table.prefix("1:").unwrap().count(), 0, "{name}");
            assert_eq!(table.prefix("0:").unwrap().count(), 20_000, "{name}");
        }
        txn.commit().unwrap();
        let after = file.as_file().metadata().unwrap().len();
        assert!(
            after <= before + 2 * 1024 * 1024,
            "{name}: {before} to {after}"
        );
        assert!(db.check_integrity().unwrap(), "{name}");
    }
}

/// `purge_expired()` is what a device runs again and again
#[test]
fn purging_expired_entries_does_not_grow_the_file() {
    const TTL: shodh_redb::TtlTableDefinition<u64, u64> =
        shodh_redb::TtlTableDefinition::new("expiring");
    let file = tempfile::NamedTempFile::new().unwrap();
    let mut builder = Builder::new();
    builder.set_region_size(1024 * 1024);
    let mut db = builder.create(file.path()).unwrap();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_ttl_table(TTL).unwrap();
        for i in 0..40_000 {
            if i % 2 == 0 {
                table.insert(i, i).unwrap();
            } else {
                table
                    .insert_with_ttl(i, i, Duration::from_millis(1))
                    .unwrap();
            }
        }
    }
    txn.commit().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    let before = file.as_file().metadata().unwrap().len();
    let txn = db.begin_write().unwrap();
    assert_eq!(
        txn.open_ttl_table(TTL).unwrap().purge_expired().unwrap(),
        20_000
    );
    txn.commit().unwrap();
    let after = file.as_file().metadata().unwrap().len();
    assert!(after <= before + 2 * 1024 * 1024, "{before} to {after}");
    assert!(db.check_integrity().unwrap());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(150))]

    /// Entries are removed while the tree they are read from still has to exist,
    /// next to pages that this transaction has already changed.
    #[test]
    fn bulk_deletes_match_btreemap(
        committed in ops(400),
        uncommitted in ops(100),
        steps in vec(any::<bool>(), 0..300),
        modulus in 1..5usize,
        savepoint in any::<bool>(),
        compress in any::<bool>(),
    ) {
        let mut db = database(compress);
        let mut model = Model::new();
        let txn = db.begin_write().unwrap();
        apply(&txn, &mut model, &committed);
        txn.commit().unwrap();

        let mut txn = db.begin_write().unwrap();
        let start = savepoint.then(|| (txn.ephemeral_savepoint().unwrap(), model.clone()));
        apply(&txn, &mut model, &uncommitted);
        let selected = |key: &[u8]| key.iter().map(|x| *x as usize).sum::<usize>() % modulus == 0;
        {
            let mut table = txn.open_table(BYTES).unwrap();
            let mut expected: std::collections::VecDeque<_> = model
                .iter()
                .filter(|(key, _)| selected(key))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            let mut removed = vec![];
            let mut iter = table.extract_if(|key, _| selected(key)).unwrap();
            for front in steps {
                let (found, expected) = if front {
                    (iter.next(), expected.pop_front())
                } else {
                    (iter.next_back(), expected.pop_back())
                };
                // The entries stay readable while more of them are removed
                let found = found.map(|x| x.unwrap());
                prop_assert_eq!(found.is_some(), expected.is_some());
                removed.extend(found.zip(expected));
            }
            drop(iter);
            for ((key, value), expected) in &removed {
                prop_assert_eq!(key.value(), expected.0.as_slice());
                prop_assert_eq!(value.value(), expected.1.as_slice());
                model.remove(&expected.0);
            }
            drop(removed);
            // Once more, on the changed tree
            table.retain(|key, _| key.len() % 3 != 0).unwrap();
            model.retain(|key, _| key.len() % 3 != 0);
            let all: Model = table
                .iter()
                .unwrap()
                .map(|x| x.unwrap())
                .map(|(key, value)| (key.value().to_vec(), value.value().to_vec()))
                .collect();
            prop_assert_eq!(&all, &model);
        }
        if let Some((savepoint, before)) = start {
            txn.restore_savepoint(&savepoint).unwrap();
            model = before;
        }
        txn.commit().unwrap();
        prop_assert!(db.check_integrity().unwrap());
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(BYTES);
        let all: Model = match &table {
            Ok(table) => table
                .iter()
                .unwrap()
                .map(|x| x.unwrap())
                .map(|(key, value)| (key.value().to_vec(), value.value().to_vec()))
                .collect(),
            Err(_) => Model::new(),
        };
        prop_assert_eq!(all, model);
    }
}
