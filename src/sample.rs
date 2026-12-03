//! Subsampling shared by the two encoders' parameter searches.

use crate::ValidityBitmap;
use std::ops::Range;

/// Ascending, disjoint ranges reused by every candidate in a parameter search.
#[derive(Debug)]
pub(crate) struct SamplePlan {
    ranges: Vec<Range<usize>>,
    count: usize,
}

impl SamplePlan {
    pub(crate) fn full(len: usize) -> Self {
        let mut ranges = Vec::new();
        if len > 0 {
            ranges.push(0..len);
        }
        Self { ranges, count: len }
    }

    /// A plan covering at most `max_sample` elements of a `len`-element input, as evenly spread
    /// contiguous runs of `block` values.
    ///
    /// A fixed stride can repeatedly sample one phase of periodic input. Runs cover every phase
    /// of periods up to `block` and improve cache locality.
    ///
    /// Falls back to [`Self::full`] for inputs already at or below `max_sample`.
    pub(crate) fn subsample(len: usize, max_sample: usize, block: usize) -> Self {
        let block = block.clamp(1, max_sample.max(1));
        if len <= max_sample {
            return Self::full(len);
        }

        let n_blocks = (max_sample / block).max(1);
        // Spacing keeps runs disjoint and in bounds; dividing before multiplying avoids overflow.
        let spacing = if n_blocks > 1 {
            (len - block) / (n_blocks - 1)
        } else {
            0
        };
        let ranges: Vec<Range<usize>> = (0..n_blocks)
            .map(|i| {
                let start = i * spacing;
                start..start + block
            })
            .collect();

        let count = ranges.iter().map(Range::len).sum();
        Self { ranges, count }
    }

    #[cfg(test)]
    pub(crate) fn ranges(&self) -> &[Range<usize>] {
        &self.ranges
    }

    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// Selected elements in input order. Panics if a sampled range exceeds `values`.
    pub(crate) fn iter<'a, T>(&'a self, values: &'a [T]) -> impl Iterator<Item = &'a T> + 'a {
        self.ranges
            .iter()
            .flat_map(move |range| values[range.start..range.end].iter())
    }

    /// Selected valid elements in input order, for a plan made over the count of valid values.
    ///
    /// The plan counts valid values only, so range `a..b` selects the valid values of rank `a` up
    /// to `b`. Null slots are not read. When every value is valid, this selects the same elements
    /// as [`Self::iter`].
    ///
    /// Panics if `validity` and `values` differ in length.
    pub(crate) fn gather_valid<T: Copy>(&self, values: &[T], validity: ValidityBitmap) -> Vec<T> {
        assert_eq!(validity.len(), values.len());

        let mut sample = Vec::with_capacity(self.count);
        let mut ranges = self.ranges.iter().peekable();
        let mut rank = 0;

        for (word, start, _) in validity.words() {
            let Some(next) = ranges.peek() else {
                break;
            };

            let word_rank = rank;
            rank += word.count_ones() as usize;

            // Skip the whole word when the next range starts after it.
            if next.start >= rank {
                continue;
            }

            let mut bits = word;
            let mut bit_rank = word_rank;
            while bits != 0 {
                let Some(range) = ranges.peek() else {
                    break;
                };

                if bit_rank >= range.end {
                    ranges.next();
                    continue;
                }

                if bit_rank >= range.start {
                    sample.push(values[start + bits.trailing_zeros() as usize]);
                }

                bits &= bits - 1;
                bit_rank += 1;
            }
        }

        sample
    }
}

#[cfg(test)]
mod test {
    use super::SamplePlan;
    use crate::ValidityBitmap;

    const MAX_SAMPLE: usize = 4096;
    const BLOCK: usize = 64;

    #[test]
    fn test_sample_plan_covers_short_inputs_fully() {
        for len in [0usize, 1, 63, 64, 4095, MAX_SAMPLE] {
            let plan = SamplePlan::subsample(len, MAX_SAMPLE, BLOCK);
            assert_eq!(plan.count(), len, "short inputs must be scanned in full");
            let covered: usize = plan.ranges().iter().map(|r| r.len()).sum();
            assert_eq!(covered, len);
        }
    }

    #[test]
    fn test_sample_plan_ranges_are_in_bounds_and_disjoint() {
        for (max_sample, block) in [(MAX_SAMPLE, BLOCK), (64, 8), (32, 8), (8, 8), (7, 8)] {
            for len in [
                max_sample + 1,
                2 * max_sample,
                3 * max_sample + 1,
                100_003,
                1 << 20,
            ] {
                let plan = SamplePlan::subsample(len, max_sample, block);
                assert!(
                    plan.count() <= max_sample,
                    "subsampling must honour the budget of {max_sample} for len {len}"
                );
                assert_eq!(
                    plan.count(),
                    plan.ranges().iter().map(|r| r.len()).sum::<usize>()
                );

                let mut prev_end = 0;
                for range in plan.ranges() {
                    assert!(
                        range.start >= prev_end,
                        "ranges must be ascending, disjoint"
                    );
                    assert!(
                        range.end <= len,
                        "range {}..{} exceeds {len}",
                        range.start,
                        range.end
                    );
                    prev_end = range.end;
                }
                assert!(!plan.ranges().is_empty());
            }
        }
    }

    #[test]
    fn test_sample_plan_spans_the_input() {
        let len = 100_003;
        let plan = SamplePlan::subsample(len, 64, 8);
        assert_eq!(plan.ranges().len(), 8);
        assert_eq!(plan.ranges()[0].start, 0);
        let last = plan.ranges().last().expect("eight ranges");
        assert!(last.end > len - 8, "last run {last:?} should reach the end");
    }

    #[test]
    fn test_gather_valid_selects_ranks_of_valid_values() {
        let offset: usize = 13;
        let len: usize = 5000;
        let flags: Vec<bool> = (0..offset + len)
            .map(|i| i % 3 != 0 && i % 17 != 0)
            .collect();
        let mut bytes = vec![0u8; (offset + len).div_ceil(8)];
        for (i, &valid) in flags.iter().enumerate() {
            bytes[i / 8] |= u8::from(valid) << (i % 8);
        }
        let validity = ValidityBitmap::new(&bytes, offset, len);
        let values: Vec<usize> = (0..len).collect();
        let valid: Vec<usize> = values
            .iter()
            .copied()
            .filter(|&i| flags[offset + i])
            .collect();

        for (max_sample, block) in [(64, 8), (67, 11), (MAX_SAMPLE, BLOCK), (len, BLOCK)] {
            let plan = SamplePlan::subsample(valid.len(), max_sample, block);
            let expected: Vec<usize> = plan.iter(&valid).copied().collect();
            assert_eq!(plan.gather_valid(&values, validity), expected);
        }
    }

    #[test]
    fn test_gather_valid_with_all_valid_matches_iter() {
        let values: Vec<usize> = (0..1000).collect();
        let bytes = vec![0xffu8; 125];
        let validity = ValidityBitmap::new(&bytes, 0, values.len());

        let plan = SamplePlan::subsample(values.len(), 32, 8);
        let expected: Vec<usize> = plan.iter(&values).copied().collect();
        assert_eq!(plan.gather_valid(&values, validity), expected);
    }

    #[test]
    fn test_iter_visits_the_planned_elements_in_order() {
        let values: Vec<usize> = (0..1000).collect();
        let plan = SamplePlan::subsample(values.len(), 32, 8);
        let sampled: Vec<usize> = plan.iter(&values).copied().collect();
        assert_eq!(sampled.len(), plan.count());

        let expected: Vec<usize> = plan.ranges().iter().flat_map(Clone::clone).collect();
        assert_eq!(sampled, expected);

        let full: Vec<usize> = SamplePlan::full(values.len())
            .iter(&values)
            .copied()
            .collect();
        assert_eq!(full, values);
    }
}
