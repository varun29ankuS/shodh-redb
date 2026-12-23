use crate::tuple_types::parse_lens;
use crate::types::Key;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;

pub(crate) mod private {
    use crate::types::Key;
    use core::cmp::Ordering;

    /// Where the keys with a prefix are, relative to a stored key: `Greater` if all
    /// of them come after it, `Equal` if it is one of them.
    pub type Position<'p> = dyn Fn(&[u8]) -> Ordering + 'p;

    pub trait Sealed<K: Key + 'static> {
        /// Calls `search` with a function that compares the prefix to the bytes of a
        /// stored key. It has to be monotonic in the order of the keys.
        ///
        /// There is no first key after a prefix that could be used as a bound: for
        /// `"\u{7f}"` it is not valid UTF-8, for `[0xFF]` and most tuples it does
        /// not exist.
        fn with_position<R>(&self, search: impl FnOnce(&Position<'_>) -> R) -> R;
    }
}

/// A prefix of the keys of type `K`, for [`ReadableTable::prefix`](crate::ReadableTable::prefix)
///
/// It is only implemented where the keys with the same prefix follow each other in a table:
///
/// | Keys | Prefix |
/// |------|--------|
/// | `&[u8]`, `&[u8; N]`, `[u8; N]` | `&[u8]`, `&[u8; M]`, `&Vec<u8>` |
/// | `&str`, `String` | `&str`, `&String` |
/// | a tuple with at least two elements | a tuple of its first elements, such as `(1,)` or `(1, "a")` for `(u64, &str, u32)` |
///
/// The elements of a tuple have to be equal to those of the prefix: `("a",)` does not find
/// `("ab", 1)`.
///
/// Integers have no prefixes. They are stored in little-endian order and compared by value, so
/// that the keys which begin with the same bytes are scattered all over the table:
///
/// ```compile_fail,E0277
/// use shodh_redb::{ReadOnlyTable, ReadableTable};
/// fn scan(table: &ReadOnlyTable<u64, u64>) {
///     table.prefix(b"a").unwrap();
/// }
/// ```
///
/// ```
/// use shodh_redb::{ReadOnlyTable, ReadableTable};
/// fn scan(table: &ReadOnlyTable<&[u8], u64>) {
///     table.prefix(b"a").unwrap();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a prefix of keys of type `{K}`",
    note = "byte strings, strings and tuples have prefixes; the prefix of a tuple is a tuple of its first elements"
)]
pub trait KeyPrefix<K: Key + 'static>: private::Sealed<K> {}

fn position_of_bytes(prefix: &[u8], key: &[u8]) -> Ordering {
    if key.starts_with(prefix) {
        Ordering::Equal
    } else {
        prefix.cmp(key)
    }
}

macro_rules! byte_prefix {
    ( [$($generics:tt)*] $key:ty, $prefix:ty, $as_bytes:expr ) => {
        impl<$($generics)*> private::Sealed<$key> for $prefix {
            fn with_position<R>(&self, search: impl FnOnce(&private::Position<'_>) -> R) -> R {
                let as_bytes: fn(&Self) -> &[u8] = $as_bytes;
                let prefix = as_bytes(self);
                search(&|key| position_of_bytes(prefix, key))
            }
        }

        impl<$($generics)*> KeyPrefix<$key> for $prefix {}
    };
}

byte_prefix!([] &'static [u8], &[u8], |x| x);
byte_prefix!([const M: usize] &'static [u8], &[u8; M], |x| x.as_slice());
byte_prefix!([] &'static [u8], &Vec<u8>, |x| x.as_slice());
byte_prefix!([const N: usize] &'static [u8; N], &[u8], |x| x);
byte_prefix!([const N: usize, const M: usize] &'static [u8; N], &[u8; M], |x| x.as_slice());
byte_prefix!([const N: usize] &'static [u8; N], &Vec<u8>, |x| x.as_slice());
byte_prefix!([const N: usize] [u8; N], &[u8], |x| x);
byte_prefix!([const N: usize, const M: usize] [u8; N], &[u8; M], |x| x.as_slice());
byte_prefix!([const N: usize] [u8; N], &Vec<u8>, |x| x.as_slice());
byte_prefix!([] &'static str, &str, |x| x.as_bytes());
byte_prefix!([] &'static str, &String, |x| x.as_bytes());
byte_prefix!([] String, &str, |x| x.as_bytes());
byte_prefix!([] String, &String, |x| x.as_bytes());

macro_rules! tuple_prefix {
    // One implementation for every number of leading elements, but not for all elements
    ( [$($p:ident $i:tt),+] [] $last:ident ) => {
        tuple_prefix!(@one [$($p $i),+] [] $last);
    };
    ( [$($p:ident $i:tt),+] [$next:ident $ni:tt $(, $m:ident $mi:tt)*] $last:ident ) => {
        tuple_prefix!(@one [$($p $i),+] [$next $(, $m)*] $last);
        tuple_prefix!([$($p $i,)+ $next $ni] [$($m $mi),*] $last);
    };
    ( @one [$($p:ident $i:tt),+] [$($m:ident),*] $last:ident ) => {
        impl<'a, $($p: Key + 'static,)+ $($m: Key + 'static,)* $last: Key + 'static>
            private::Sealed<($($p,)+ $($m,)* $last,)> for ($($p::SelfType<'a>,)+)
        {
            fn with_position<R>(&self, search: impl FnOnce(&private::Position<'_>) -> R) -> R {
                let prefix = ($($p::as_bytes(&self.$i),)+);
                search(&|key| {
                    // The last element has no stored length. It is never part of a prefix.
                    let (mut offset, lens) =
                        parse_lens([$($p::fixed_width(),)+ $($m::fixed_width(),)*], key);
                    $(
                        // The offsets of a damaged key can be anywhere
                        let end = offset.saturating_add(lens[$i]);
                        let element = key.get(offset..end).unwrap_or(&[]);
                        let order = $p::compare(prefix.$i.as_ref(), element);
                        if order.is_ne() {
                            return order;
                        }
                        offset = end;
                    )+
                    let _ = offset;
                    Ordering::Equal
                })
            }
        }

        impl<'a, $($p: Key + 'static,)+ $($m: Key + 'static,)* $last: Key + 'static>
            KeyPrefix<($($p,)+ $($m,)* $last,)> for ($($p::SelfType<'a>,)+)
        {
        }
    };
}

tuple_prefix!([A 0] [] B);
tuple_prefix!([A 0] [B 1] C);
tuple_prefix!([A 0] [B 1, C 2] D);
tuple_prefix!([A 0] [B 1, C 2, D 3] E);
tuple_prefix!([A 0] [B 1, C 2, D 3, E 4] F);
tuple_prefix!([A 0] [B 1, C 2, D 3, E 4, F 5] G);
tuple_prefix!([A 0] [B 1, C 2, D 3, E 4, F 5, G 6] H);
tuple_prefix!([A 0] [B 1, C 2, D 3, E 4, F 5, G 6, H 7] I);
tuple_prefix!([A 0] [B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8] J);
tuple_prefix!([A 0] [B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9] K);
tuple_prefix!([A 0] [B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10] L);
