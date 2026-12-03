//! Validity bitmaps, which tell the encoders which values to keep.

/// A bitmap with one bit per value: a set bit marks a valid value, a clear bit marks a null.
///
/// The encoders ignore the value under a null. They do not sample it, they do not store it as an
/// exception, and they write a placeholder in its slot.
///
/// Bit `i` is bit `(offset + i) % 8` of byte `(offset + i) / 8`, least significant bit first. This
/// is the Apache Arrow layout, so a bitmap from Arrow or Vortex can be used without a copy.
#[derive(Debug, Clone, Copy)]
pub struct ValidityBitmap<'a> {
    bits: &'a [u8],
    offset: usize,
    len: usize,
}

impl<'a> ValidityBitmap<'a> {
    /// Makes a bitmap of `len` bits that starts at bit `offset` of `bits`.
    ///
    /// # Panics
    ///
    /// Panics if `bits` holds fewer than `offset + len` bits.
    #[inline]
    pub fn new(bits: &'a [u8], offset: usize, len: usize) -> Self {
        assert!(
            offset
                .checked_add(len)
                .is_some_and(|end| end <= bits.len().saturating_mul(8)),
            "ValidityBitmap: {len} bits at offset {offset} do not fit in {} bytes",
            bits.len()
        );

        Self { bits, offset, len }
    }

    /// Returns the number of values the bitmap covers.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the bitmap covers no values.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of valid values.
    #[inline]
    pub(crate) fn true_count(&self) -> usize {
        self.words()
            .map(|(word, _, _)| word.count_ones() as usize)
            .sum()
    }

    /// Returns the bits for the values `start..start + 64`, value `start` in the lowest bit.
    ///
    /// Bits past the end of the bitmap are clear.
    #[inline]
    pub(crate) fn word(&self, start: usize) -> u64 {
        debug_assert!(start < self.len);

        let count = (self.len - start).min(64);
        let first_bit = self.offset + start;
        let first_byte = first_bit / 8;
        let shift = first_bit % 8;
        let byte_count = (shift + count).div_ceil(8);

        // 64 bits that start inside a byte can touch nine bytes.
        let mut bytes = [0u8; 16];
        bytes[..byte_count].copy_from_slice(&self.bits[first_byte..first_byte + byte_count]);
        let word = (u128::from_le_bytes(bytes) >> shift) as u64;

        word & low_bits(count)
    }

    /// Returns each 64-value word of the bitmap as `(bits, start, count)`, in order.
    ///
    /// `bits` holds value `start` in its lowest bit. Only the last word can have `count < 64`.
    #[inline]
    pub(crate) fn words(&self) -> impl Iterator<Item = (u64, usize, usize)> + '_ {
        (0..self.len)
            .step_by(64)
            .map(|start| (self.word(start), start, (self.len - start).min(64)))
    }
}

/// Returns a word with the low `count` bits set.
#[inline]
pub(crate) fn low_bits(count: usize) -> u64 {
    debug_assert!(count <= 64);

    if count == 64 {
        u64::MAX
    } else {
        (1u64 << count) - 1
    }
}

/// Packs `flags` into bitmap bytes, starting at bit `offset`. The bits before `offset` are set.
#[cfg(test)]
pub(crate) fn bitmap_bytes(flags: &[bool], offset: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; (offset + flags.len()).div_ceil(8)];
    let all = std::iter::repeat_n(true, offset).chain(flags.iter().copied());
    for (index, valid) in all.enumerate() {
        bytes[index / 8] |= u8::from(valid) << (index % 8);
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::ValidityBitmap;

    fn bit(bytes: &[u8], index: usize) -> bool {
        bytes[index / 8] & (1 << (index % 8)) != 0
    }

    #[test]
    fn test_words_match_single_bits() {
        let bytes: Vec<u8> = (0..40u32)
            .map(|i| (i.wrapping_mul(97) ^ 0x5a) as u8)
            .collect();

        for offset in [0, 1, 7, 8, 13, 63, 64, 65] {
            for len in [0, 1, 63, 64, 65, 130, 40 * 8 - offset] {
                let bitmap = ValidityBitmap::new(&bytes, offset, len);
                let mut seen = 0;

                for (word, start, count) in bitmap.words() {
                    assert_eq!(start, seen);
                    for i in 0..64 {
                        let expected = i < count && bit(&bytes, offset + start + i);
                        assert_eq!(
                            word >> i & 1 == 1,
                            expected,
                            "offset {offset} bit {start}+{i}"
                        );
                    }
                    seen += count;
                }

                assert_eq!(seen, len);
                let expected_count = (0..len).filter(|&i| bit(&bytes, offset + i)).count();
                assert_eq!(bitmap.true_count(), expected_count);
            }
        }
    }

    #[test]
    #[should_panic(expected = "do not fit")]
    fn test_new_rejects_short_buffer() {
        let _ = ValidityBitmap::new(&[0xff], 1, 8);
    }
}
