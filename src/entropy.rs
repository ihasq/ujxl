// Portions of this file are derived from libjxl's enc_fast_lossless.cc.
// Copyright (c) the JPEG XL Project Authors; BSD-3-Clause licensed.

use crate::bit_writer::BitWriter;

pub(crate) const NUM_RAW: usize = 19;
const NUM_LZ77: usize = 33;
const LZ77_CACHE: usize = 32;
const VALUE_CACHE: usize = 1024;
pub(crate) const LZ77_MIN_LENGTH: usize = 7;

#[derive(Clone)]
pub(crate) struct Histogram {
    raw: [u64; NUM_RAW],
    lz77: [u64; NUM_LZ77],
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            raw: [0; NUM_RAW],
            lz77: [0; NUM_LZ77],
        }
    }
}

impl Histogram {
    #[inline]
    pub(crate) fn value(&mut self, value: u32) {
        let (token, _, _) = hybrid_000(value);
        self.raw[token] += 1;
    }

    #[inline]
    pub(crate) fn run(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        debug_assert!(count > LZ77_MIN_LENGTH);
        self.raw[0] += 1;
        let value = (count - LZ77_MIN_LENGTH - 1) as u32;
        let (token, _, _) = hybrid_lz77(value);
        self.lz77[token] += 1;
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        for (target, &value) in self.raw.iter_mut().zip(&other.raw) {
            *target += value;
        }
        for (target, &value) in self.lz77.iter_mut().zip(&other.lz77) {
            *target += value;
        }
    }
}

#[derive(Clone)]
pub(crate) struct PrefixCode {
    pub(crate) raw_nbits: [u8; NUM_RAW],
    pub(crate) raw_bits: [u8; NUM_RAW],
    lz77_nbits: [u8; NUM_LZ77],
    lz77_bits: [u16; NUM_LZ77],
    lz77_cache_bits: [u64; LZ77_CACHE],
    lz77_cache_nbits: [u8; LZ77_CACHE],
    value_cache_bits: [u32; VALUE_CACHE],
    value_cache_nbits: [u8; VALUE_CACHE],
}

impl PrefixCode {
    pub(crate) fn for_8_bit_with_histogram(ycocg: bool, histogram: &Histogram) -> Self {
        let base_raw = [
            3843_u64, 852, 1270, 1214, 1014, 727, 481, 300, 159, 51, 5, 1, 1, 1, 1, 1, 1, 1, 1,
        ];
        let mut raw_counts =
            core::array::from_fn(|index| (histogram.raw[index] << 8) + base_raw[index]);
        let symbols = if ycocg { 11 } else { 10 };
        raw_counts[symbols..].fill(0);

        let prior = [
            29, 27, 25, 23, 21, 21, 19, 18, 21, 17, 16, 15, 15, 14, 13, 13, 137, 98, 61, 34, 1, 1,
            1, 1, 1, 1, 1, 1,
        ];
        let mut lz77_counts = core::array::from_fn(|index| histogram.lz77[index] << 8);
        for (target, &base) in lz77_counts.iter_mut().zip(&prior) {
            *target += base;
        }
        Self::new(&raw_counts, &lz77_counts)
    }

    fn new(raw_counts: &[u64; NUM_RAW], lz77_counts: &[u64; NUM_LZ77]) -> Self {
        let mut raw_nbits = [0_u8; NUM_RAW];
        let mut raw_bits = [0_u8; NUM_RAW];
        let mut lz77_nbits = [0_u8; NUM_LZ77];
        let mut lz77_bits = [0_u16; NUM_LZ77];

        let num_raw = raw_counts
            .iter()
            .rposition(|&frequency| frequency != 0)
            .map_or(0, |index| index + 1);
        debug_assert!(num_raw > 0);

        let mut level1_counts = [0_u64; NUM_RAW + 1];
        level1_counts[..NUM_RAW].copy_from_slice(raw_counts);
        level1_counts[num_raw] = lz77_counts.iter().sum();

        // UpTo8Bits limits from the reference fast-lossless path.  The final
        // entry is the escape into the LZ77 alphabet.
        let minimum = [0_u8; NUM_RAW + 1];
        let mut maximum = [10_u8; NUM_RAW + 1];
        maximum[..num_raw].fill(7);
        let mut level1_nbits = [0_u8; NUM_RAW + 1];
        compute_code_lengths(
            &level1_counts[..=num_raw],
            &minimum[..=num_raw],
            &maximum[..=num_raw],
            &mut level1_nbits[..=num_raw],
        );

        let num_lz77 = lz77_counts
            .iter()
            .rposition(|&frequency| frequency != 0)
            .map_or(0, |index| index + 1);
        let level2_min = [0_u8; NUM_LZ77];
        let level2_max = [15_u8; NUM_LZ77].map(|v| v - level1_nbits[num_raw]);
        let mut level2_nbits = [0_u8; NUM_LZ77];
        compute_code_lengths(
            &lz77_counts[..num_lz77],
            &level2_min[..num_lz77],
            &level2_max[..num_lz77],
            &mut level2_nbits[..num_lz77],
        );

        raw_nbits[..num_raw].copy_from_slice(&level1_nbits[..num_raw]);
        for i in 0..num_lz77 {
            if level2_nbits[i] != 0 {
                lz77_nbits[i] = level1_nbits[num_raw] + level2_nbits[i];
            }
        }
        canonical_codes(
            &raw_nbits[..num_raw],
            &mut raw_bits[..num_raw],
            &lz77_nbits,
            &mut lz77_bits,
        );

        let mut result = Self {
            raw_nbits,
            raw_bits,
            lz77_nbits,
            lz77_bits,
            lz77_cache_bits: [0; LZ77_CACHE],
            lz77_cache_nbits: [0; LZ77_CACHE],
            value_cache_bits: [0; VALUE_CACHE],
            value_cache_nbits: [0; VALUE_CACHE],
        };
        for value in 0..VALUE_CACHE {
            let (token, nbits, bits) = hybrid_000(value as u32);
            result.value_cache_nbits[value] = result.raw_nbits[token] + nbits as u8;
            result.value_cache_bits[value] =
                u32::from(result.raw_bits[token]) | (bits << result.raw_nbits[token]);
        }
        for count in 0..LZ77_CACHE {
            let (token, nbits, bits) = hybrid_lz77(count as u32);
            result.lz77_cache_nbits[count] =
                result.lz77_nbits[token] + nbits as u8 + result.raw_nbits[0];
            result.lz77_cache_bits[count] = (((u64::from(bits) << result.lz77_nbits[token])
                | u64::from(result.lz77_bits[token]))
                << result.raw_nbits[0])
                | u64::from(result.raw_bits[0]);
        }
        result
    }

    pub(crate) fn write_description(&self, writer: &mut BitWriter) {
        let mut counts = [0_u64; 18];
        counts[17] = (3 + 2 * (NUM_LZ77 - 1)) as u64;
        for &length in &self.raw_nbits {
            counts[length as usize] += 1;
        }
        for &length in &self.lz77_nbits {
            counts[length as usize] += 1;
        }

        let min = [0_u8; 18];
        let max = [5_u8; 18];
        let mut length_nbits = [0_u8; 18];
        compute_code_lengths(&counts, &min, &max, &mut length_nbits);
        writer.write(2, 0); // HSKIP = 0.

        const ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        const LENGTH_NBITS: [u32; 6] = [2, 4, 3, 2, 2, 4];
        const LENGTH_BITS: [u64; 6] = [0, 7, 3, 2, 1, 15];
        let num_lengths = ORDER
            .iter()
            .rposition(|&symbol| length_nbits[symbol] != 0)
            .map_or(0, |index| index + 1);
        for &symbol in &ORDER[..num_lengths] {
            let value = length_nbits[symbol] as usize;
            writer.write(LENGTH_NBITS[value], LENGTH_BITS[value]);
        }

        let mut length_bits = [0_u16; 18];
        canonical_codes(&[], &mut [], &length_nbits, &mut length_bits);
        for &length in &self.raw_nbits {
            writer.write(
                u32::from(length_nbits[length as usize]),
                u64::from(length_bits[length as usize]),
            );
        }

        let num_lz77 = self
            .lz77_nbits
            .iter()
            .rposition(|&length| length != 0)
            .map_or(0, |index| index + 1);
        // Three repeat-zero symbols encode the gap from symbol 19 to 224.
        for &extra in &[0b010_u64, 0b000, 0b010] {
            writer.write(u32::from(length_nbits[17]), u64::from(length_bits[17]));
            writer.write(3, extra);
        }
        for &length in &self.lz77_nbits[..num_lz77] {
            writer.write(
                u32::from(length_nbits[length as usize]),
                u64::from(length_bits[length as usize]),
            );
        }
    }

    #[inline]
    pub(crate) fn write_values(
        &self,
        writer: &mut BitWriter,
        values: &[u32],
        start: usize,
        end: usize,
    ) {
        debug_assert!(start <= end && end <= values.len());
        debug_assert!(end - start <= 8);
        writer.write_lookup_batch(
            values,
            &self.value_cache_nbits,
            &self.value_cache_bits,
            start,
            end,
        );
    }

    #[inline]
    pub(crate) fn write_run(&self, writer: &mut BitWriter, count: usize) {
        if count == 0 {
            return;
        }
        debug_assert!(count > LZ77_MIN_LENGTH);
        let value = count - LZ77_MIN_LENGTH - 1;
        if value < LZ77_CACHE {
            writer.write(
                u32::from(self.lz77_cache_nbits[value]),
                self.lz77_cache_bits[value],
            );
            return;
        }
        let (token, nbits, bits) = hybrid_lz77(value as u32);
        let packed = (((u64::from(bits) << self.lz77_nbits[token])
            | u64::from(self.lz77_bits[token]))
            << self.raw_nbits[0])
            | u64::from(self.raw_bits[0]);
        writer.write(
            u32::from(self.raw_nbits[0]) + u32::from(self.lz77_nbits[token]) + nbits,
            packed,
        );
    }
}

#[inline]
fn hybrid_000(value: u32) -> (usize, u32, u32) {
    if value == 0 {
        (0, 0, 0)
    } else {
        let n = 31 - value.leading_zeros();
        ((n + 1) as usize, n, value - (1 << n))
    }
}

#[inline]
fn hybrid_lz77(value: u32) -> (usize, u32, u32) {
    let n = 31 - value.max(1).leading_zeros();
    if value < 16 {
        (value as usize, 0, 0)
    } else {
        ((16 + n - 4) as usize, n, value - (1 << n))
    }
}

fn reverse_code(nbits: u8, bits: u16) -> u16 {
    if nbits == 0 {
        return 0;
    }
    bits.reverse_bits() >> (16 - nbits)
}

fn canonical_codes(
    first_lengths: &[u8],
    first_bits: &mut [u8],
    second_lengths: &[u8],
    second_bits: &mut [u16],
) {
    debug_assert_eq!(first_lengths.len(), first_bits.len());
    debug_assert_eq!(second_lengths.len(), second_bits.len());
    let mut counts = [0_u16; 16];
    for &length in first_lengths.iter().chain(second_lengths) {
        counts[length as usize] += 1;
    }
    let mut next = [0_u16; 16];
    let mut code = 0_u16;
    for length in 1..16 {
        code = (code + counts[length - 1]) << 1;
        next[length] = code;
    }
    for (&length, bits) in first_lengths.iter().zip(first_bits) {
        *bits = reverse_code(length, next[length as usize]) as u8;
        next[length as usize] += 1;
    }
    for (&length, bits) in second_lengths.iter().zip(second_bits) {
        *bits = reverse_code(length, next[length as usize]);
        next[length as usize] += 1;
    }
}

fn compute_code_lengths(freqs: &[u64], min: &[u8], max: &[u8], out: &mut [u8]) {
    debug_assert_eq!(freqs.len(), min.len());
    debug_assert_eq!(freqs.len(), max.len());
    debug_assert_eq!(freqs.len(), out.len());
    out.fill(0);

    let populated: Vec<(u64, u8, u8, usize)> = freqs
        .iter()
        .copied()
        .zip(min.iter().copied())
        .zip(max.iter().copied())
        .enumerate()
        .filter_map(|(index, ((frequency, minimum), maximum))| {
            (frequency != 0).then_some((frequency, minimum.max(1), maximum, index))
        })
        .collect();
    debug_assert!(!populated.is_empty());

    let precision = populated.iter().map(|entry| entry.2).max().unwrap() as usize;
    debug_assert!(precision < 15);
    let scale = 1_usize << precision;
    let width = scale + 1;
    let infinity = u64::MAX / 4;
    let mut dp = vec![infinity; (populated.len() + 1) * width];
    dp[0] = 0;
    for (symbol, &(frequency, minimum, maximum, _)) in populated.iter().enumerate() {
        for bits in minimum..=maximum {
            let delta = 1_usize << (precision - bits as usize);
            for offset in 0..=scale - delta {
                let previous = dp[symbol * width + offset];
                if previous == infinity {
                    continue;
                }
                let cost = previous.saturating_add(frequency * u64::from(bits));
                let target = &mut dp[(symbol + 1) * width + offset + delta];
                if cost < *target {
                    *target = cost;
                }
            }
        }
    }
    debug_assert_ne!(dp[populated.len() * width + scale], infinity);

    let mut offset = scale;
    for symbol in (0..populated.len()).rev() {
        let (frequency, minimum, maximum, original) = populated[symbol];
        for bits in minimum..=maximum {
            let delta = 1_usize << (precision - bits as usize);
            if delta <= offset
                && dp[(symbol + 1) * width + offset]
                    == dp[symbol * width + offset - delta] + frequency * u64::from(bits)
            {
                out[original] = bits;
                offset -= delta;
                break;
            }
        }
    }
    debug_assert_eq!(offset, 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_code_satisfies_kraft_equality() {
        let code = PrefixCode::for_8_bit_with_histogram(true, &Histogram::default());
        let sum: u32 = code
            .raw_nbits
            .iter()
            .filter(|&&length| length != 0)
            .map(|&length| 1_u32 << (15 - length))
            .sum::<u32>()
            + code
                .lz77_nbits
                .iter()
                .filter(|&&length| length != 0)
                .map(|&length| 1_u32 << (15 - length))
                .sum::<u32>();
        assert_eq!(sum, 1 << 15);
    }

    #[test]
    fn signed_uint_tokens_cover_8_bit_residuals() {
        let code = PrefixCode::for_8_bit_with_histogram(true, &Histogram::default());
        for value in 0..=1020 {
            let (token, _, _) = hybrid_000(value);
            assert_ne!(code.raw_nbits[token], 0);
        }
    }

    #[test]
    fn residual_cache_matches_token_formula() {
        let code = PrefixCode::for_8_bit_with_histogram(true, &Histogram::default());
        let values: Vec<u32> = (0..=1020).collect();
        let mut cached = BitWriter::default();
        let mut direct = BitWriter::default();
        for chunk in values.chunks(8) {
            code.write_values(&mut cached, chunk, 0, chunk.len());
            for &value in chunk {
                let (token, nbits, bits) = hybrid_000(value);
                direct.write(
                    u32::from(code.raw_nbits[token]) + nbits,
                    u64::from(code.raw_bits[token]) | (u64::from(bits) << code.raw_nbits[token]),
                );
            }
        }
        assert_eq!(cached.into_padded_bytes(), direct.into_padded_bytes());
    }
}
