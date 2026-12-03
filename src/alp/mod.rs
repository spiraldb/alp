use crate::ValidityBitmap;
use crate::sample::SamplePlan;
use crate::validity::low_bits;
use itertools::Itertools;
use num_traits::{CheckedSub, Float, PrimInt, ToPrimitive, Zero};
use std::fmt::{Display, Formatter};
use std::mem::{MaybeUninit, size_of, transmute, transmute_copy};

/// Maximum number of values examined per candidate exponent pair.
const SAMPLE_SIZE: usize = 64;
const SAMPLE_BLOCK: usize = 8;

/// The number of values encoded per chunk.
///
/// [`ALPFloat::encode`] processes its input in chunks of this size and emits one entry per chunk
/// into the returned chunk offsets, allowing consumers to find the patches belonging to a chunk
/// without scanning the whole patch index.
pub const ENCODE_CHUNK_SIZE: usize = 1024;

/// The pair of powers of ten a value is scaled by.
///
/// Encoding computes `round(v * 10^e / 10^f)` and decoding undoes it, so the encoded integer keeps
/// `e - f` decimal digits of the original value. Splitting the scale in two is what lets ALP hold
/// values that need a large `10^e` to become integral without inflating the integers it emits.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct Exponents {
    /// Power of ten the value is multiplied by before it is rounded to an integer.
    pub e: u8,
    /// Power of ten the value is divided by before it is rounded, undoing part of `e`.
    pub f: u8,
}

impl Display for Exponents {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "e: {}, f: {}", self.e, self.f)
    }
}

mod private {
    pub trait Sealed {}

    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Encodes an array of floating-point values, finding the best exponents if they are not provided.
///
/// Returns the exponents, the encoded values, the positions and values of the exceptions, and the
/// offset into the exception positions at which each [`ENCODE_CHUNK_SIZE`] chunk begins.
#[inline]
#[allow(clippy::type_complexity)]
pub fn encode<F: ALPFloat>(
    values: &[F],
    exponents: Option<Exponents>,
) -> (Exponents, Vec<F::ALPInt>, Vec<u64>, Vec<F>, Vec<u64>) {
    F::encode(values, exponents)
}

/// Encodes an array of floating-point values into a buffer owned by the caller.
///
/// See [`ALPFloat::encode_into`]. Prefer this over [`encode`] when the encoded values should live
/// in your own buffer, for instance because you intend to decode them in place later.
#[inline]
pub fn encode_into<F: ALPFloat>(
    values: &[F],
    exponents: Option<Exponents>,
    encoded: &mut [MaybeUninit<F::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<F>,
    chunk_offsets: &mut Vec<u64>,
) -> Exponents {
    F::encode_into(
        values,
        exponents,
        encoded,
        patch_indices,
        patch_values,
        chunk_offsets,
    )
}

/// Encodes the valid values of an array into a buffer owned by the caller, returning the
/// exponents used.
///
/// This is [`encode_into`] for an array with nulls. A clear bit in `validity` marks a null, whose
/// value can hold any bits. Nulls do not change the result:
///
/// - The exponent search samples only valid values.
/// - A null never becomes an exception, so the patches hold only valid values.
/// - The slot of a null holds the fill value, as the slot of an exception does, so it does not
///   widen the range of the encoded integers.
///
/// The fill value is the first valid value that is not an exception, in array order. If there is
/// none, nulls hold zero and exceptions keep their raw encoding. When every value is valid, the
/// result is the same as the result of [`encode_into`].
///
/// If no value is valid and `exponents` is `None`, the exponents are `e = 0, f = 0`.
///
/// # Panics
///
/// Panics if `encoded` or `validity` is not the same length as `values`, or if any of
/// `patch_indices`, `patch_values` or `chunk_offsets` is non-empty.
#[inline]
pub fn encode_masked_into<F: ALPFloat>(
    values: &[F],
    validity: ValidityBitmap,
    exponents: Option<Exponents>,
    encoded: &mut [MaybeUninit<F::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<F>,
    chunk_offsets: &mut Vec<u64>,
) -> Exponents {
    assert_eq!(
        encoded.len(),
        values.len(),
        "encode_masked_into: output buffer must hold exactly one element per value"
    );
    assert_eq!(
        validity.len(),
        values.len(),
        "encode_masked_into: validity must hold exactly one bit per value"
    );
    assert!(
        patch_indices.is_empty() && patch_values.is_empty() && chunk_offsets.is_empty(),
        "encode_masked_into: patch and chunk offset outputs must start empty"
    );

    let exp = exponents.unwrap_or_else(|| find_best_exponents_masked(values, validity));
    encode_masked_chunks(
        values,
        validity,
        exp,
        encoded,
        patch_indices,
        patch_values,
        chunk_offsets,
    );

    exp
}

/// Finds the best exponents for the valid values, sampled as [`ALPFloat::find_best_exponents`]
/// samples all values.
#[inline]
fn find_best_exponents_masked<F: ALPFloat>(values: &[F], validity: ValidityBitmap) -> Exponents {
    let plan = SamplePlan::subsample(validity.true_count(), SAMPLE_SIZE, SAMPLE_BLOCK);
    let sample = plan.gather_valid(values, validity);

    if sample.is_empty() {
        return Exponents { e: 0, f: 0 };
    }

    F::find_best_exponents(&sample)
}

/// Encodes `values` chunk by chunk, recording exceptions only for valid values.
#[inline]
fn encode_masked_chunks<T: ALPFloat>(
    values: &[T],
    validity: ValidityBitmap,
    exp: Exponents,
    encoded: &mut [MaybeUninit<T::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<T>,
    chunk_offsets: &mut Vec<u64>,
) {
    let mut fill_value: Option<T::ALPInt> = None;

    // Slots before this position were encoded before a fill value was known.
    let mut unfilled_end = values.len();

    for (chunk_idx, chunk) in values.chunks(ENCODE_CHUNK_SIZE).enumerate() {
        let chunk_start = chunk_idx * ENCODE_CHUNK_SIZE;
        chunk_offsets.push(patch_indices.len() as u64);

        let output = &mut encoded[chunk_start..chunk_start + chunk.len()];

        // Pass 1 is branchless over the whole chunk, nulls included, so that it vectorizes as the
        // loop in `encode_chunk_unchecked` does.
        let mut chunk_patch_count = 0;
        for (output, &v) in output.iter_mut().zip(chunk) {
            let encoded = T::encode_single_unchecked(v, exp);
            let decoded = T::decode_single(encoded, exp);
            chunk_patch_count += !decoded.is_eq(v) as usize;
            output.write(encoded);
        }

        // SAFETY: pass 1 initialized every element of `output`.
        let output: &mut [T::ALPInt] = unsafe {
            std::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<T::ALPInt>(), chunk.len())
        };

        // Unused flags stay zero for a partial final chunk.
        let mut is_exception = [0u8; ENCODE_CHUNK_SIZE];
        if chunk_patch_count > 0 {
            for ((&encoded, &value), exception) in output.iter().zip(chunk).zip(&mut is_exception) {
                *exception = u8::from(!T::decode_single(encoded, exp).is_eq(value));
            }
        }

        // Pass 2 goes one validity word at a time, so null lanes never become exceptions.
        for word_start in (0..chunk.len()).step_by(64) {
            let word_len = (chunk.len() - word_start).min(64);
            let valid = validity.word(chunk_start + word_start);
            let failed = flags_to_bits(&is_exception[word_start..word_start + word_len]);
            let valid_failures = failed & valid;

            if fill_value.is_none() {
                let valid_successes = valid & !failed;
                if valid_successes != 0 {
                    let index = word_start + valid_successes.trailing_zeros() as usize;
                    fill_value = Some(output[index]);
                    unfilled_end = chunk_start + word_start;
                }
            }

            let mut failures = valid_failures;
            while failures != 0 {
                let index = word_start + failures.trailing_zeros() as usize;
                patch_indices.push((chunk_start + index) as u64);
                patch_values.push(chunk[index]);
                failures &= failures - 1;
            }

            if let Some(fill) = fill_value {
                let mut holes = (!valid & low_bits(word_len)) | valid_failures;
                while holes != 0 {
                    output[word_start + holes.trailing_zeros() as usize] = fill;
                    holes &= holes - 1;
                }
            }
        }
    }

    // Fill the slots that were encoded before the fill value was known. Without a fill value,
    // exceptions keep their raw encoding, as `encode_into` leaves them.
    if let Some(fill) = fill_value {
        for &index in patch_indices.iter() {
            if index as usize >= unfilled_end {
                break;
            }
            encoded[index as usize].write(fill);
        }
    }

    let null_fill = fill_value.unwrap_or_else(T::ALPInt::zero);
    for word_start in (0..unfilled_end).step_by(64) {
        let word_len = (values.len() - word_start).min(64);
        let mut nulls = !validity.word(word_start) & low_bits(word_len);
        while nulls != 0 {
            encoded[word_start + nulls.trailing_zeros() as usize].write(null_fill);
            nulls &= nulls - 1;
        }
    }
}

/// Packs one-byte flags, each 0 or 1, into a word: flag `i` goes to bit `i`.
#[inline]
fn flags_to_bits(flags: &[u8]) -> u64 {
    debug_assert!(flags.len() <= 64);

    let (blocks, rest) = flags.as_chunks::<8>();
    let mut bits = 0u64;

    for (block_idx, &block) in blocks.iter().enumerate() {
        // Each byte is 0 or 1. The multiply moves byte `i` to bit `56 + i`, and no two partial
        // products add into the same bit.
        let packed = u64::from_le_bytes(block).wrapping_mul(0x0102_0408_1020_4080) >> 56;
        bits |= packed << (block_idx * 8);
    }

    let rest_start = blocks.len() * 8;
    for (offset, &flag) in rest.iter().enumerate() {
        bits |= u64::from(flag) << (rest_start + offset);
    }

    bits
}

/// Finds the best exponent pair for a given set of values, trying to minimize the number of
/// exceptions.
#[inline]
pub fn find_best_exponents<F: ALPFloat>(values: &[F]) -> Exponents {
    F::find_best_exponents(values)
}

/// Encodes a single value, returning `None` if it does not round-trip under `exponents`.
#[inline]
pub fn encode_single<F: ALPFloat>(value: F, exponents: Exponents) -> Option<F::ALPInt> {
    F::encode_single(value, exponents)
}

/// Decodes an integer value to its matching floating-point representation given the same exponents.
#[inline]
pub fn decode_single<F: ALPFloat>(encoded: F::ALPInt, exponents: Exponents) -> F {
    F::decode_single(encoded, exponents)
}

/// Decodes a slice of encoded values into a newly allocated vector.
#[inline]
pub fn decode<F: ALPFloat>(encoded: &[F::ALPInt], exponents: Exponents) -> Vec<F> {
    F::decode(encoded, exponents)
}

/// Decodes a slice of encoded values into the provided output slice.
///
/// # Panics
///
/// Panics if `encoded` and `output` have different lengths.
#[inline]
pub fn decode_into<F: ALPFloat>(encoded: &[F::ALPInt], exponents: Exponents, output: &mut [F]) {
    F::decode_into(encoded, exponents, output)
}

/// Decodes a slice of encoded values in-place, reinterpreting it as a slice of floats.
#[inline]
pub fn decode_slice_inplace<F: ALPFloat>(encoded: &mut [F::ALPInt], exponents: Exponents) {
    F::decode_slice_inplace(encoded, exponents)
}

/// Encodes a single value without checking that it round-trips.
///
/// The returned value might decode to a different value than the one passed in. Use
/// [`encode_single`] for the checked version.
#[inline]
pub fn encode_single_unchecked<F: ALPFloat>(value: F, exponents: Exponents) -> F::ALPInt {
    F::encode_single_unchecked(value, exponents)
}

/// Widens a running `(min, max)` bound to include `value`, seeding it on the first value.
#[inline]
fn update_bounds<I: Ord + Copy>(bounds: &mut Option<(I, I)>, value: I) {
    *bounds = Some(bounds.map_or((value, value), |(min, max)| {
        (min.min(value), max.max(value))
    }));
}

/// Main trait for classic-ALP encodable floating-point numbers.
///
/// We limit this to the IEEE 754 single-precision (`f32`) and double-precision
/// (`f64`) floating-point types.
pub trait ALPFloat: private::Sealed + Float + Display + 'static {
    /// The signed integer type of the same width, which values of this type encode to.
    type ALPInt: PrimInt + Display + ToPrimitive;

    /// Number of fractional (mantissa) bits the type holds.
    const FRACTIONAL_BITS: u8;
    /// Exclusive upper bound on the exponents [`Self::find_best_exponents`] tries, set by the
    /// largest power of ten [`Self::ALPInt`] can hold.
    const MAX_EXPONENT: u8;
    /// The value [`Self::fast_round`] adds and subtracts to round without branching: the smallest
    /// magnitude above which the type holds no fractional part at all.
    const SWEET: Self;
    /// Powers of ten, `10^i` at index `i`.
    const F10: &'static [Self];
    /// Inverse powers of ten, `10^-i` at index `i`.
    const IF10: &'static [Self];

    /// Rounds to the nearest floating integer by shifting in and out of the low precision range.
    #[inline]
    fn fast_round(self) -> Self {
        (self + Self::SWEET) - Self::SWEET
    }

    /// Casts the primitive float to the target integer type, equivalent to calling `as`.
    fn as_int(self) -> Self::ALPInt;

    /// Converts from the integer type back to the float type using `as`.
    fn from_int(n: Self::ALPInt) -> Self;

    /// Compares bit-wise, so that `NaN`s and signed zeros are distinct values.
    fn is_eq(self, other: Self) -> bool;

    /// Finds the exponent pair with the smallest estimated encoded size.
    ///
    /// Large inputs are sampled in evenly spread contiguous runs to bound search cost.
    #[inline]
    fn find_best_exponents(values: &[Self]) -> Exponents {
        let plan = SamplePlan::subsample(values.len(), SAMPLE_SIZE, SAMPLE_BLOCK);
        let sample: Vec<Self> = plan.iter(values).copied().collect();

        let mut best_exp = Exponents { e: 0, f: 0 };
        let mut best_nbytes = Self::estimate_encoded_size_for_exponents(&sample, best_exp);

        let mut consider = |exp: Exponents| {
            let Some(size) = estimate_encoded_size_within(&sample, exp, best_nbytes) else {
                return;
            };
            let digits = exp.e - exp.f;
            let best_digits = best_exp.e - best_exp.f;
            // Break size ties by fewer retained decimal digits, then the identity
            // candidate (e=f=0), otherwise the largest exponent.
            if size < best_nbytes
                || (size == best_nbytes
                    && (digits < best_digits
                        || (digits == best_digits && best_exp.e != 0 && exp.e > best_exp.e)))
            {
                best_nbytes = size;
                best_exp = exp;
            }
        };

        // Common decimal data often works with f=0 and a small exponent. Score these
        // first to establish a useful bound before visiting the rest of the same space.
        for e in 1..Self::MAX_EXPONENT {
            consider(Exponents { e, f: 0 });
        }
        for e in (1..Self::MAX_EXPONENT).rev() {
            for f in 1..=e {
                consider(Exponents { e, f });
            }
        }

        best_exp
    }

    /// Estimates the encoded size of `values` under `exponents`, matching a full
    /// [`Self::encode`] plus [`Self::estimate_encoded_size`] but without the per-candidate
    /// allocations.
    fn estimate_encoded_size_for_exponents(values: &[Self], exponents: Exponents) -> usize {
        estimate_encoded_size_within(values, exponents, usize::MAX)
            .expect("an unbounded estimate always completes")
    }

    /// Estimates the bytes `encoded` and `patches` occupy once cascaded, assuming the encoded
    /// values get a frame of reference and are bit-packed, and the patches are stored as they are.
    #[inline]
    fn estimate_encoded_size(encoded: &[Self::ALPInt], patches: &[Self]) -> usize {
        let bits_per_encoded = encoded
            .iter()
            .minmax()
            .into_option()
            // Estimate the bits per encoded value, assuming frame-of-reference plus
            // bit-packing without patches.
            .and_then(|(min, max)| max.checked_sub(min))
            .and_then(|range_size: <Self as ALPFloat>::ALPInt| range_size.to_u64())
            .and_then(|range_size| {
                range_size
                    .checked_ilog2()
                    .map(|bits| (bits + 1) as usize)
                    .or(Some(0))
            })
            .unwrap_or(size_of::<Self::ALPInt>() * 8);

        let encoded_bytes = (encoded.len() * bits_per_encoded).div_ceil(8);
        encoded_bytes + patches.len() * patch_bytes::<Self>()
    }

    /// Encodes `values`, finding the best exponents if they are not provided.
    ///
    /// Returns the exponents, the encoded values, the positions and values of the exceptions, and
    /// the offset into the exception positions at which each [`ENCODE_CHUNK_SIZE`] chunk begins.
    ///
    /// Use [`Self::encode_into`] if the encoded values should land in a buffer you own, which is
    /// what you want if you intend to decode them in place later.
    #[allow(clippy::type_complexity)]
    fn encode(
        values: &[Self],
        exponents: Option<Exponents>,
    ) -> (Exponents, Vec<Self::ALPInt>, Vec<u64>, Vec<Self>, Vec<u64>) {
        let mut encoded_output = Vec::with_capacity(values.len());

        // Estimate capacity to be one patch per 32 values.
        let mut patch_indices = Vec::with_capacity(values.len() / 32);
        let mut patch_values = Vec::with_capacity(values.len() / 32);

        // There's exactly one offset per chunk.
        let mut chunk_offsets = Vec::with_capacity(values.len().div_ceil(ENCODE_CHUNK_SIZE));

        let exp = Self::encode_into(
            values,
            exponents,
            &mut encoded_output.spare_capacity_mut()[..values.len()],
            &mut patch_indices,
            &mut patch_values,
            &mut chunk_offsets,
        );

        // SAFETY: `encode_into` initializes exactly `values.len()` elements.
        unsafe { encoded_output.set_len(values.len()) };

        (
            exp,
            encoded_output,
            patch_indices,
            patch_values,
            chunk_offsets,
        )
    }

    /// Encodes `values` into an output buffer owned by the caller, returning the exponents used.
    ///
    /// `encoded` must hold exactly `values.len()` elements, all of which are initialized on
    /// return. The exception positions and values, plus one offset into the exception positions
    /// per [`ENCODE_CHUNK_SIZE`] chunk, are appended to the three vectors, which must start empty.
    ///
    /// This exists so that the encoded values can be written straight into a buffer the caller
    /// controls (an arena, an aligned buffer, or anything else it will later decode in place),
    /// rather than into a `Vec` that has to be adopted or copied afterwards.
    ///
    /// # Panics
    ///
    /// Panics if `encoded` is not the same length as `values`, or if any of `patch_indices`,
    /// `patch_values` or `chunk_offsets` is non-empty.
    #[inline]
    fn encode_into(
        values: &[Self],
        exponents: Option<Exponents>,
        encoded: &mut [MaybeUninit<Self::ALPInt>],
        patch_indices: &mut Vec<u64>,
        patch_values: &mut Vec<Self>,
        chunk_offsets: &mut Vec<u64>,
    ) -> Exponents {
        assert_eq!(
            encoded.len(),
            values.len(),
            "encode_into: output buffer must hold exactly one element per value"
        );
        assert!(
            patch_indices.is_empty() && patch_values.is_empty() && chunk_offsets.is_empty(),
            "encode_into: patch and chunk offset outputs must start empty"
        );

        let exp = exponents.unwrap_or_else(|| Self::find_best_exponents(values));
        let mut fill_value: Option<Self::ALPInt> = None;

        // This is intentionally branchless.
        for (chunk_idx, chunk) in values.chunks(ENCODE_CHUNK_SIZE).enumerate() {
            chunk_offsets.push(patch_indices.len() as u64);
            encode_chunk_unchecked(
                chunk,
                chunk_idx * ENCODE_CHUNK_SIZE,
                exp,
                encoded,
                patch_indices,
                patch_values,
                &mut fill_value,
            );
        }

        exp
    }

    /// Encodes a single value, rounding up instead of to the nearest integer.
    #[inline]
    fn encode_above(value: Self, exponents: Exponents) -> Self::ALPInt {
        (value * Self::F10[exponents.e as usize] * Self::IF10[exponents.f as usize])
            .ceil()
            .as_int()
    }

    /// Encodes a single value, rounding down instead of to the nearest integer.
    #[inline]
    fn encode_below(value: Self, exponents: Exponents) -> Self::ALPInt {
        (value * Self::F10[exponents.e as usize] * Self::IF10[exponents.f as usize])
            .floor()
            .as_int()
    }

    /// Encodes a single value, returning `None` if it does not round-trip under `exponents`.
    #[inline]
    fn encode_single(value: Self, exponents: Exponents) -> Option<Self::ALPInt> {
        let encoded = Self::encode_single_unchecked(value, exponents);
        let decoded = Self::decode_single(encoded, exponents);
        if decoded.is_eq(value) {
            return Some(encoded);
        }
        None
    }

    /// Decodes `encoded` into a newly allocated vector.
    #[inline]
    fn decode(encoded: &[Self::ALPInt], exponents: Exponents) -> Vec<Self> {
        encoded
            .iter()
            .map(move |encoded| Self::decode_single(*encoded, exponents))
            .collect()
    }

    /// Decodes `encoded` into `output`.
    ///
    /// # Panics
    ///
    /// Panics if `encoded` and `output` have different lengths.
    #[inline]
    fn decode_into(encoded: &[Self::ALPInt], exponents: Exponents, output: &mut [Self]) {
        assert_eq!(encoded.len(), output.len());

        for i in 0..encoded.len() {
            output[i] = Self::decode_single(encoded[i], exponents)
        }
    }

    /// Decodes `encoded` in-place, reinterpreting the slice as floats of the same width.
    #[inline]
    fn decode_slice_inplace(encoded: &mut [Self::ALPInt], exponents: Exponents) {
        // SAFETY: `Self` and `Self::ALPInt` have the same size and alignment (f32/i32, f64/i64),
        // and every bit pattern is valid for both.
        let decoded: &mut [Self] = unsafe { transmute(encoded) };
        decoded.iter_mut().for_each(|v| {
            // SAFETY: as above, we're reading back the integer we have not yet overwritten.
            *v = Self::decode_single(
                unsafe { transmute_copy::<Self, Self::ALPInt>(v) },
                exponents,
            )
        })
    }

    /// Decodes a single value, undoing the scaling `exponents` applied.
    #[inline]
    fn decode_single(encoded: Self::ALPInt, exponents: Exponents) -> Self {
        Self::from_int(encoded) * Self::F10[exponents.f as usize] * Self::IF10[exponents.e as usize]
    }

    /// Encodes a single value without checking that it round-trips.
    ///
    /// The returned value might decode to a different value than the one passed in. Use
    /// [`Self::encode_single`] for the checked version.
    #[inline]
    fn encode_single_unchecked(value: Self, exponents: Exponents) -> Self::ALPInt {
        (value * Self::F10[exponents.e as usize] * Self::IF10[exponents.f as usize])
            .fast_round()
            .as_int()
    }
}

// Chunking keeps patch positions within `u16`.
const fn patch_bytes<T>() -> usize {
    size_of::<T>() + size_of::<u16>()
}

/// Bytes needed for a frame-of-reference encoded range, before exceptions.
#[inline]
fn encoded_bytes_for_range<I: PrimInt + ToPrimitive>(len: usize, bounds: Option<(I, I)>) -> usize {
    let bits = bounds
        .and_then(|(min, max)| max.checked_sub(&min))
        .and_then(|range| range.to_u64())
        .and_then(|range| {
            range
                .checked_ilog2()
                .map(|bits| bits as usize + 1)
                .or(Some(0))
        })
        .unwrap_or(size_of::<I>() * 8);
    (len * bits).div_ceil(8)
}

/// Returns the exact estimate, or `None` once a lower bound exceeds `limit`.
/// Candidates that could tie the limit must still be scored for exponent tie-breaking.
#[inline]
fn estimate_encoded_size_within<T: ALPFloat>(
    values: &[T],
    exponents: Exponents,
    limit: usize,
) -> Option<usize> {
    // `encode` fills patched slots within the kept range, unless every value is patched.
    let mut kept: Option<(T::ALPInt, T::ALPInt)> = None;
    let mut all: Option<(T::ALPInt, T::ALPInt)> = None;
    let mut patch_count = 0usize;

    let (chunks, remainder) = values.as_chunks::<8>();
    for chunk in chunks {
        for &value in chunk {
            let encoded = T::encode_single_unchecked(value, exponents);
            update_bounds(&mut all, encoded);
            if T::decode_single(encoded, exponents).is_eq(value) {
                update_bounds(&mut kept, encoded);
            } else {
                patch_count += 1;
                if patch_count * patch_bytes::<T>() > limit {
                    return None;
                }
            }
        }
        // Once any value round-trips, the final range includes all kept values seen so far.
        // Its bit width and the patch count can only grow. Check after each full chunk to
        // avoid paying for range scoring at every sample, and never reject a possible tie.
        if limit != usize::MAX
            && kept.is_some()
            && encoded_bytes_for_range(values.len(), kept) + patch_count * patch_bytes::<T>()
                > limit
        {
            return None;
        }
    }

    for &value in remainder {
        let encoded = T::encode_single_unchecked(value, exponents);
        update_bounds(&mut all, encoded);
        if T::decode_single(encoded, exponents).is_eq(value) {
            update_bounds(&mut kept, encoded);
        } else {
            patch_count += 1;
            if patch_count * patch_bytes::<T>() > limit {
                return None;
            }
        }
    }

    let range = if patch_count == values.len() {
        all
    } else {
        kept
    };

    let encoded_bytes = encoded_bytes_for_range(values.len(), range);
    Some(encoded_bytes + patch_count * patch_bytes::<T>())
}

/// Encodes one chunk into `encoded_output`, which covers the whole array: elements before
/// `num_prev_encoded` are already initialized, this chunk initializes the next `chunk.len()`.
#[inline]
fn encode_chunk_unchecked<T: ALPFloat>(
    chunk: &[T],
    num_prev_encoded: usize,
    exp: Exponents,
    encoded_output: &mut [MaybeUninit<T::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<T>,
    fill_value: &mut Option<T::ALPInt>,
) {
    let num_prev_patches = patch_indices.len();
    assert_eq!(patch_indices.len(), patch_values.len());
    let has_filled = fill_value.is_some();

    // Encode the chunk, counting the number of patches.
    let mut chunk_patch_count = 0;
    for (output, &v) in encoded_output[num_prev_encoded..][..chunk.len()]
        .iter_mut()
        .zip(chunk)
    {
        let encoded = T::encode_single_unchecked(v, exp);
        let decoded = T::decode_single(encoded, exp);
        let neq = !decoded.is_eq(v) as usize;
        chunk_patch_count += neq;
        output.write(encoded);
    }
    let chunk_patch_count = chunk_patch_count; // immutable hereafter

    let encoded_len = num_prev_encoded + chunk.len();
    // SAFETY: every element below `encoded_len` has been initialized, by this call for the values
    // of this chunk and by the preceding calls for everything before it.
    let encoded_output: &mut [T::ALPInt] = unsafe {
        std::slice::from_raw_parts_mut(encoded_output.as_mut_ptr().cast::<T::ALPInt>(), encoded_len)
    };

    if chunk_patch_count > 0 {
        patch_indices.reserve(chunk_patch_count);
        patch_values.reserve(chunk_patch_count);

        // Record the patches in this chunk.
        let patch_indices_mut = patch_indices.spare_capacity_mut();
        let patch_values_mut = patch_values.spare_capacity_mut();
        let chunk_patch_index = if chunk_patch_count == chunk.len() {
            // No need to decode or scan flags when every value is an exception.
            for (offset, ((position, patch), &value)) in patch_indices_mut
                .iter_mut()
                .zip(patch_values_mut.iter_mut())
                .zip(chunk)
                .enumerate()
            {
                position.write((num_prev_encoded + offset) as u64);
                patch.write(value);
            }
            chunk.len()
        } else {
            // Keep float conversion/comparison separate from compaction so LLVM can
            // vectorize it. Unused flags remain zero for a partial final chunk.
            let mut is_exception = [0u8; ENCODE_CHUNK_SIZE];
            for ((&encoded, &value), exception) in encoded_output[num_prev_encoded..encoded_len]
                .iter()
                .zip(chunk)
                .zip(&mut is_exception)
            {
                *exception = u8::from(!T::decode_single(encoded, exp).is_eq(value));
            }
            let mut count = 0;
            let words = &is_exception.as_chunks::<8>().0[..chunk.len().div_ceil(8)];
            for (block, &flags) in words.iter().enumerate() {
                // Each byte is 0 or 1. Treating eight bytes as a word lets us skip
                // clean groups and visit only set bits, in increasing position order.
                let mut mask = u64::from_le_bytes(flags);
                while mask != 0 {
                    let offset = block * 8 + mask.trailing_zeros() as usize / 8;
                    patch_indices_mut[count].write((num_prev_encoded + offset) as u64);
                    patch_values_mut[count].write(chunk[offset]);
                    count += 1;
                    mask &= mask - 1;
                }
            }
            count
        };
        assert_eq!(chunk_patch_index, chunk_patch_count);
        // SAFETY: we just initialized `chunk_patch_count` elements in the spare capacity of both
        // vectors, which we reserved above.
        unsafe {
            patch_indices.set_len(num_prev_patches + chunk_patch_count);
            patch_values.set_len(num_prev_patches + chunk_patch_count);
        }
    }

    // Find the first successfully encoded value, i.e. one that is not patched. This is our fill
    // value for missing values.
    if fill_value.is_none() && (num_prev_encoded + chunk_patch_count < encoded_len) {
        assert_eq!(num_prev_encoded, num_prev_patches);
        for i in num_prev_encoded..encoded_len {
            if i >= patch_indices.len() || patch_indices[i] != i as u64 {
                *fill_value = Some(encoded_output[i]);
                break;
            }
        }
    }

    // Replace the patched values in the encoded array with the fill value, for better downstream
    // compression.
    if let Some(fill_value) = fill_value {
        // Handle the edge case where the first N >= 1 chunks are all patches.
        let start_patch = if !has_filled { 0 } else { num_prev_patches };
        for patch_idx in &patch_indices[start_patch..] {
            encoded_output[*patch_idx as usize] = *fill_value;
        }
    }
}

impl ALPFloat for f32 {
    type ALPInt = i32;
    const FRACTIONAL_BITS: u8 = 23;
    const MAX_EXPONENT: u8 = 10;
    const SWEET: Self =
        (1 << Self::FRACTIONAL_BITS) as Self + (1 << (Self::FRACTIONAL_BITS - 1)) as Self;

    const F10: &'static [Self] = &[
        1.0,
        10.0,
        100.0,
        1000.0,
        10000.0,
        100000.0,
        1000000.0,
        10000000.0,
        100000000.0,
        1000000000.0,
        10000000000.0, // 10^10
    ];
    const IF10: &'static [Self] = &[
        1.0,
        0.1,
        0.01,
        0.001,
        0.0001,
        0.00001,
        0.000001,
        0.0000001,
        0.00000001,
        0.000000001,
        0.0000000001, // 10^-10
    ];

    #[inline]
    fn as_int(self) -> Self::ALPInt {
        self as _
    }

    #[inline]
    fn from_int(n: Self::ALPInt) -> Self {
        n as _
    }

    #[inline]
    fn is_eq(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl ALPFloat for f64 {
    type ALPInt = i64;
    const FRACTIONAL_BITS: u8 = 52;
    const MAX_EXPONENT: u8 = 18; // 10^18 is the maximum i64
    const SWEET: Self =
        (1u64 << Self::FRACTIONAL_BITS) as Self + (1u64 << (Self::FRACTIONAL_BITS - 1)) as Self;
    const F10: &'static [Self] = &[
        1.0,
        10.0,
        100.0,
        1000.0,
        10000.0,
        100000.0,
        1000000.0,
        10000000.0,
        100000000.0,
        1000000000.0,
        10000000000.0,
        100000000000.0,
        1000000000000.0,
        10000000000000.0,
        100000000000000.0,
        1000000000000000.0,
        10000000000000000.0,
        100000000000000000.0,
        1000000000000000000.0,
        10000000000000000000.0,
        100000000000000000000.0,
        1000000000000000000000.0,
        10000000000000000000000.0,
        100000000000000000000000.0, // 10^23
    ];

    const IF10: &'static [Self] = &[
        1.0,
        0.1,
        0.01,
        0.001,
        0.0001,
        0.00001,
        0.000001,
        0.0000001,
        0.00000001,
        0.000000001,
        0.0000000001,
        0.00000000001,
        0.000000000001,
        0.0000000000001,
        0.00000000000001,
        0.000000000000001,
        0.0000000000000001,
        0.00000000000000001,
        0.000000000000000001,
        0.0000000000000000001,
        0.00000000000000000001,
        0.000000000000000000001,
        0.0000000000000000000001,
        0.00000000000000000000001, // 10^-23
    ];

    #[inline]
    fn as_int(self) -> Self::ALPInt {
        self as _
    }

    #[inline]
    fn from_int(n: Self::ALPInt) -> Self {
        n as _
    }

    #[inline]
    fn is_eq(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Each candidate's allocation-free size estimate must match a full encode plus estimate.
    fn check_estimate_matches<T: ALPFloat>(values: &[T]) {
        for e in 0..T::MAX_EXPONENT {
            for f in 0..=e {
                let exp = Exponents { e, f };
                let lightweight = T::estimate_encoded_size_for_exponents(values, exp);
                let (_, encoded, _, patches, _) = T::encode(values, Some(exp));
                let full = T::estimate_encoded_size(&encoded, &patches);
                assert_eq!(
                    lightweight,
                    full,
                    "mismatch at e={e}, f={f}, len={}",
                    values.len()
                );
            }
        }
    }

    #[test]
    fn estimate_for_exponents_matches_full_encode() {
        // Clean 2-decimal values (mostly kept), repeating decimals (many patches), large
        // magnitudes, constants, and a single element.
        let mut f64s: Vec<f64> = (0..200).map(|i| i as f64 / 100.0).collect();
        f64s.extend((0..60).map(|i| i as f64 / 7.0));
        f64s.extend([1e17, -1e17, 0.0, 123.0]);
        check_estimate_matches(&f64s);
        check_estimate_matches::<f64>(&[123.456; 5]);
        check_estimate_matches::<f64>(&[42.0]);
        // Every value patches at every exponent -> exercises the all-patched branch.
        check_estimate_matches::<f64>(&[1.0 / 3.0; 8]);

        let mut f32s: Vec<f32> = (0..200).map(|i| i as f32 / 100.0).collect();
        f32s.extend((0..60).map(|i| i as f32 / 7.0));
        f32s.extend([1e9, -1e9, 0.0, 123.0]);
        check_estimate_matches(&f32s);
        check_estimate_matches::<f32>(&[1.0 / 3.0; 8]);
    }

    struct Lcg(u64);

    impl Lcg {
        fn new() -> Self {
            Self(0x517C_C1B7_2722_0A95)
        }

        /// A value in `[0, 1)`.
        fn next_unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn next_decimal(&mut self, magnitude: f64, digits: i32) -> f64 {
            let scale = 10f64.powi(digits);
            (self.next_unit() * magnitude * scale).round() / scale
        }
    }

    /// Exhaustive search without early pruning.
    fn reference_search<T: ALPFloat>(sample: &[T]) -> Exponents {
        let mut best_exp = Exponents { e: 0, f: 0 };
        let mut best_nbytes = T::estimate_encoded_size_for_exponents(sample, best_exp);
        for e in (0..T::MAX_EXPONENT).rev() {
            for f in 0..=e {
                let exp = Exponents { e, f };
                let size = T::estimate_encoded_size_for_exponents(sample, exp);
                if size < best_nbytes {
                    best_nbytes = size;
                    best_exp = exp;
                } else if size == best_nbytes && e - f < best_exp.e - best_exp.f {
                    best_exp = exp;
                }
            }
        }
        best_exp
    }

    #[test]
    fn bounded_search_matches_unbounded_search() {
        let mut rng = Lcg::new();
        let shapes: [Vec<f64>; 6] = [
            (0..SAMPLE_SIZE)
                .map(|_| rng.next_decimal(1000.0, 2))
                .collect(),
            (0..SAMPLE_SIZE).map(|_| rng.next_decimal(1.0, 6)).collect(),
            (0..SAMPLE_SIZE).map(|_| rng.next_unit()).collect(),
            (0..SAMPLE_SIZE)
                .map(|i| rng.next_decimal(100.0, if i % 2 == 0 { 1 } else { 5 }))
                .collect(),
            vec![1.0 / 3.0; SAMPLE_SIZE],
            vec![std::f64::consts::PI, 0.5, -0.0, f64::NAN, 1e17, 2.25],
        ];
        for sample in &shapes {
            assert_eq!(find_best_exponents(sample), reference_search(sample));
            let f32s: Vec<f32> = sample.iter().map(|&v| v as f32).collect();
            assert_eq!(find_best_exponents(&f32s), reference_search(&f32s));
        }
    }

    #[test]
    fn bounded_estimate_matches_unbounded_estimate() {
        let mut rng = Lcg::new();
        let sample: Vec<f64> = (0..SAMPLE_SIZE)
            .map(|i| rng.next_decimal(100.0, if i % 4 == 0 { 8 } else { 2 }))
            .collect();
        for e in 0..f64::MAX_EXPONENT {
            for f in 0..=e {
                let exp = Exponents { e, f };
                let size = f64::estimate_encoded_size_for_exponents(&sample, exp);
                assert_eq!(estimate_encoded_size_within(&sample, exp, size), Some(size));
                assert_eq!(
                    estimate_encoded_size_within(&sample, exp, usize::MAX),
                    Some(size)
                );
                let patches = (size - {
                    let (_, encoded, ..) = f64::encode(&sample, Some(exp));
                    f64::estimate_encoded_size(&encoded, &[])
                }) / patch_bytes::<f64>();
                if patches > 0 {
                    assert_eq!(
                        estimate_encoded_size_within(
                            &sample,
                            exp,
                            patches * patch_bytes::<f64>() - 1
                        ),
                        None
                    );
                }
            }
        }
    }

    // A strided sample would see only integers and miss the five-decimal values.
    #[test]
    fn sampling_is_robust_to_periodic_input() {
        let mut rng = Lcg::new();
        for len in [SAMPLE_SIZE * 64, 65_536, 100_003] {
            let period = len / SAMPLE_SIZE;
            let values: Vec<f64> = (0..len)
                .map(|i| {
                    if i % period == 0 {
                        rng.next_decimal(1000.0, 0)
                    } else {
                        rng.next_decimal(1000.0, 5)
                    }
                })
                .collect();

            let exponents = find_best_exponents(&values);
            assert_eq!(exponents.e - exponents.f, 5, "len {len}: {exponents}");
        }
    }

    #[test]
    fn sampled_search_matches_full_scan_on_uniform_data() {
        let mut rng = Lcg::new();
        for digits in [0, 2, 6] {
            let values: Vec<f64> = (0..20_000)
                .map(|_| rng.next_decimal(1000.0, digits))
                .collect();
            let sampled = find_best_exponents(&values);
            let full = reference_search(&values);
            assert_eq!(
                sampled.e - sampled.f,
                full.e - full.f,
                "{digits} digits: sampled {sampled}, full scan {full}"
            );
            // Rounding can still produce exceptions, so compare against the full scan.
            let (_, _, sampled_patches, ..) = encode(&values, Some(sampled));
            let (_, _, full_patches, ..) = encode(&values, Some(full));
            assert!(
                sampled_patches.len() <= full_patches.len(),
                "{digits} digits: {} exceptions sampled, {} with a full scan",
                sampled_patches.len(),
                full_patches.len()
            );
        }
    }

    #[test]
    fn integer_values_use_identity_exponents() {
        let f32s = [0.0_f32, 1.0, 42.0, 65_536.0];
        assert_eq!(find_best_exponents(&f32s), Exponents { e: 0, f: 0 });

        let f64s = [0.0_f64, 1.0, 42.0, 65_536.0];
        assert_eq!(find_best_exponents(&f64s), Exponents { e: 0, f: 0 });
    }

    #[test]
    fn equal_exponents_are_considered() {
        let values = [3.0000000000000004_f64; 8];
        let exponents = find_best_exponents(&values);

        assert_eq!(exponents.e, exponents.f);
        assert_ne!(exponents, Exponents { e: 0, f: 0 });
    }

    #[test]
    fn non_finite_numbers() {
        let original = vec![0.0f32, -0.0, f32::NAN, f32::NEG_INFINITY, f32::INFINITY];
        let (_, encoded, patch_idx, _, chunk_offsets) = encode(&original, None);

        assert_eq!(patch_idx, vec![1, 2, 3, 4]);
        assert_eq!(encoded, vec![0, 0, 0, 0, 0]);
        assert_eq!(chunk_offsets, vec![0]);
    }

    #[test]
    fn round_trip() {
        let original = vec![1.234f64; 1025];
        let (exponents, encoded, patch_idx, patch_values, chunk_offsets) = encode(&original, None);

        assert_eq!(exponents.e - exponents.f, 3);
        assert_eq!(encoded, vec![1234i64; 1025]);
        assert!(patch_idx.is_empty());
        assert!(patch_values.is_empty());
        assert_eq!(chunk_offsets, vec![0, 0]);

        assert_eq!(decode::<f64>(&encoded, exponents), original);
    }

    #[test]
    fn decode_matches_decode_single() {
        let original = vec![1.234f32, 5.678, -9.0, 0.001];
        let (exponents, encoded, ..) = encode(&original, None);

        let decoded = decode::<f32>(&encoded, exponents);
        assert_eq!(decoded, original);

        let mut into = vec![0f32; encoded.len()];
        decode_into::<f32>(&encoded, exponents, &mut into);
        assert_eq!(into, original);

        let mut inplace = encoded;
        decode_slice_inplace::<f32>(&mut inplace, exponents);
        // SAFETY: `i32` and `f32` have the same layout, and the slice now holds decoded floats.
        let inplace: &[f32] = unsafe { transmute(inplace.as_slice()) };
        assert_eq!(inplace, original);
    }

    #[test]
    fn patch_compaction_matches_scalar() {
        fn check<F: ALPFloat>() {
            let exp = Exponents { e: 3, f: 0 };
            let clean = F::from(1.234).expect("finite value fits both float types");
            let exceptions = [F::nan(), F::infinity(), F::neg_infinity(), -F::zero()];
            for len in [0, 1, 7, 8, 9, 1023, 1024, 1025, 2049] {
                for stride in [1, 2, 32, len + 1] {
                    let mut values = vec![clean; len];
                    for (index, value) in values.iter_mut().step_by(stride).enumerate() {
                        *value = exceptions[index % exceptions.len()];
                    }
                    // Also exercises an all-exception prefix followed by the first fill value.
                    if stride == 1 {
                        values.push(clean);
                    }
                    let expected: Vec<u64> = values
                        .iter()
                        .enumerate()
                        .filter(|(_, value)| F::encode_single(**value, exp).is_none())
                        .map(|(index, _)| index as u64)
                        .collect();
                    let (_, encoded, positions, patches, _) = encode(&values, Some(exp));
                    assert_eq!(positions, expected);
                    assert_eq!(encoded.len(), values.len());
                    assert_eq!(patches.len(), positions.len());
                    let mut decoded = decode::<F>(&encoded, exp);
                    for (&position, &patch) in positions.iter().zip(&patches) {
                        assert!(patch.is_eq(values[position as usize]));
                        decoded[position as usize] = patch;
                    }
                    assert!(
                        decoded
                            .iter()
                            .zip(&values)
                            .all(|(&actual, &value)| actual.is_eq(value))
                    );
                }
            }
        }
        check::<f64>();
        check::<f32>();
    }

    #[test]
    fn chunk_offsets_are_per_chunk() {
        let mut values = vec![1.0f64; 3 * ENCODE_CHUNK_SIZE];
        values[1023] = std::f64::consts::PI;
        values[1024] = std::f64::consts::E;
        values[1025] = std::f64::consts::PI;

        let (_, _, patch_idx, _, chunk_offsets) = encode(&values, None);
        assert_eq!(patch_idx, vec![1023, 1024, 1025]);
        assert_eq!(chunk_offsets, vec![0, 1, 3]);
    }

    #[test]
    fn chunk_offsets_with_empty_chunks() {
        let mut values = vec![1.0f64; 3 * ENCODE_CHUNK_SIZE];
        values[0] = std::f64::consts::PI;
        values[2048] = std::f64::consts::E;

        let (_, _, patch_idx, _, chunk_offsets) = encode(&values, None);
        assert_eq!(patch_idx, vec![0, 2048]);
        assert_eq!(chunk_offsets, vec![0, 1, 1]);
    }

    #[test]
    fn encode_into_matches_encode() {
        // Also covers the multi-chunk path, where a chunk writes into the middle of the output.
        let mut values = vec![1.234f64; 2 * ENCODE_CHUNK_SIZE + 3];
        values[7] = std::f64::consts::PI;
        values[1500] = std::f64::consts::E;
        values[2050] = f64::NAN;

        let (exponents, encoded, patch_indices, patch_values, chunk_offsets) =
            encode(&values, None);

        let mut into_encoded: Vec<i64> = Vec::with_capacity(values.len());
        let mut into_patch_indices = Vec::new();
        let mut into_patch_values = Vec::new();
        let mut into_chunk_offsets = Vec::new();
        let into_exponents = encode_into(
            &values,
            None,
            &mut into_encoded.spare_capacity_mut()[..values.len()],
            &mut into_patch_indices,
            &mut into_patch_values,
            &mut into_chunk_offsets,
        );
        // SAFETY: `encode_into` initializes every element of the output.
        unsafe { into_encoded.set_len(values.len()) };

        assert_eq!(into_exponents, exponents);
        assert_eq!(into_encoded, encoded);
        assert_eq!(into_patch_indices, patch_indices);
        assert!(
            into_patch_values
                .iter()
                .zip(&patch_values)
                .all(|(a, b)| a.is_eq(*b))
        );
        assert_eq!(into_chunk_offsets, chunk_offsets);
    }

    #[test]
    #[should_panic(expected = "output buffer must hold exactly one element per value")]
    fn encode_into_rejects_wrong_sized_output() {
        let values = vec![1.234f64; 4];
        let mut encoded: Vec<i64> = Vec::with_capacity(2);
        encode_into(
            &values,
            None,
            &mut encoded.spare_capacity_mut()[..2],
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
        );
    }

    #[test]
    fn encode_single_round_trips() {
        let exponents = Exponents { e: 16, f: 13 };
        assert_eq!(encode_single(1.234f64, exponents), Some(1234));
        assert_eq!(encode_single(std::f64::consts::PI, exponents), None);
        assert_eq!(decode_single::<f64>(1234, exponents), 1.234);
    }

    /// The outputs of one masked or unmasked encode.
    type Encoded<F> = (
        Exponents,
        Vec<<F as ALPFloat>::ALPInt>,
        Vec<u64>,
        Vec<F>,
        Vec<u64>,
    );

    fn encode_masked<F: ALPFloat>(values: &[F], validity: ValidityBitmap) -> Encoded<F> {
        let mut encoded = Vec::with_capacity(values.len());
        let (mut indices, mut patches, mut offsets) = (vec![], vec![], vec![]);
        let exponents = encode_masked_into(
            values,
            validity,
            None,
            &mut encoded.spare_capacity_mut()[..values.len()],
            &mut indices,
            &mut patches,
            &mut offsets,
        );
        // SAFETY: `encode_masked_into` initializes one element per value.
        unsafe { encoded.set_len(values.len()) };
        (exponents, encoded, indices, patches, offsets)
    }

    /// Valid values with decimals, exceptions, and a long run of exceptions at the start.
    fn mixed_values(len: usize) -> Vec<f64> {
        (0..len)
            .map(|i| match i {
                _ if i < 1100 => std::f64::consts::PI * (i + 1) as f64,
                _ if i % 13 == 0 => 1.0 / 3.0,
                _ => 10.0 + (i % 700) as f64 / 100.0,
            })
            .collect()
    }

    #[test]
    fn masked_encode_with_all_valid_matches_encode() {
        for len in [0, 1, 63, 1024, 1100, 2500, 4096] {
            let values = mixed_values(len);
            let bytes = crate::validity::bitmap_bytes(&vec![true; len], 3);
            let masked = encode_masked(&values, ValidityBitmap::new(&bytes, 3, len));
            // The first value is an exception, so the fill value is found late.
            assert!(len == 0 || masked.2[0] == 0, "len {len}");
            assert_eq!(masked, encode(&values, None), "len {len}");
        }

        let all_exceptions = vec![f64::INFINITY; 1500];
        let bytes = vec![0xff; 1500usize.div_ceil(8)];
        let masked = encode_masked(&all_exceptions, ValidityBitmap::new(&bytes, 0, 1500));
        assert_eq!(masked.2.len(), 1500);
        assert_eq!(masked, encode(&all_exceptions, None));
    }

    #[test]
    fn masked_encode_ignores_null_payloads() {
        let len = 2500;
        let offset = 5;
        let valid: Vec<bool> = (0..len)
            .map(|i| i >= 64 && i % 7 != 0 && ![1023, 1024, 2047, 2048].contains(&i))
            .collect();
        let bytes = crate::validity::bitmap_bytes(&valid, offset);
        let validity = ValidityBitmap::new(&bytes, offset, len);

        let clean = mixed_values(len);
        let with_payload = |payload: &dyn Fn(usize) -> f64| -> Vec<f64> {
            (0..len)
                .map(|i| if valid[i] { clean[i] } else { payload(i) })
                .collect()
        };
        let zeros = with_payload(&|_| 0.0);
        let garbage = with_payload(&|i| match i % 5 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => -1e300,
            3 => f64::from_bits(0xdead_beef_cafe_babe),
            _ => std::f64::consts::E * i as f64,
        });

        let (exponents, encoded, indices, patches, offsets) = encode_masked(&zeros, validity);
        assert_eq!(
            encode_masked(&garbage, validity),
            (
                exponents,
                encoded.clone(),
                indices.clone(),
                patches.clone(),
                offsets.clone()
            )
        );

        // The exponents are those of the valid values alone.
        let valid_values: Vec<f64> = (0..len).filter(|&i| valid[i]).map(|i| clean[i]).collect();
        assert_eq!(exponents, encode(&valid_values, None).0);

        // Patches hold only valid values, and nulls hold the fill value of the encoded range.
        assert!(indices.iter().all(|&i| valid[i as usize]));
        assert_eq!(offsets.len(), len.div_ceil(ENCODE_CHUNK_SIZE));
        let fill = encoded[(0..len)
            .find(|&i| valid[i] && !indices.contains(&(i as u64)))
            .expect("a valid value that is not an exception")];
        for i in (0..len).filter(|&i| !valid[i]) {
            assert_eq!(encoded[i], fill, "null at {i}");
        }
        for &i in &indices {
            assert_eq!(encoded[i as usize], fill, "exception at {i}");
        }

        let mut decoded = decode::<f64>(&encoded, exponents);
        for (&index, &value) in indices.iter().zip(&patches) {
            decoded[index as usize] = value;
        }
        for i in (0..len).filter(|&i| valid[i]) {
            assert_eq!(decoded[i].to_bits(), clean[i].to_bits(), "value at {i}");
        }
    }

    #[test]
    fn masked_encode_of_all_nulls() {
        let values = vec![f64::NAN; 1500];
        let bytes = vec![0u8; 1500usize.div_ceil(8)];
        let (exponents, encoded, indices, patches, offsets) =
            encode_masked(&values, ValidityBitmap::new(&bytes, 0, values.len()));

        assert_eq!(exponents, Exponents { e: 0, f: 0 });
        assert_eq!(encoded, vec![0; 1500]);
        assert!(indices.is_empty() && patches.is_empty());
        assert_eq!(offsets, vec![0, 0]);
    }

    #[test]
    fn flags_to_bits_matches_scalar() {
        for len in [0, 1, 7, 8, 9, 63, 64] {
            let flags: Vec<u8> = (0..len).map(|i| u8::from((i * 7 + 3) % 5 < 2)).collect();
            let expected = flags
                .iter()
                .enumerate()
                .fold(0u64, |bits, (i, &flag)| bits | u64::from(flag) << i);
            assert_eq!(flags_to_bits(&flags), expected, "len {len}");
        }
        assert_eq!(flags_to_bits(&[1; 64]), u64::MAX);
    }
}
