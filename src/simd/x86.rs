#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::bit_writer::BitWriter;
use crate::entropy::PrefixCode;

/// Safe entry point: construction of `RowKernel::Avx2` is guarded by runtime
/// detection, and this function is not exposed outside the crate.
#[inline]
pub(super) fn encode_row(
    current: &[i32],
    previous: Option<&[i32]>,
    run: &mut usize,
    code: &PrefixCode,
    output: &mut BitWriter,
) {
    debug_assert!(std::arch::is_x86_feature_detected!("avx2"));
    // SAFETY: AVX2 was checked when the row kernel was selected. The target
    // function handles its tail scalarly and only loads complete 8-i32 spans.
    unsafe { encode_row_avx2(current, previous, run, code, output) }
}

#[target_feature(enable = "avx2")]
unsafe fn encode_row_avx2(
    current: &[i32],
    previous: Option<&[i32]>,
    run: &mut usize,
    code: &PrefixCode,
    output: &mut BitWriter,
) {
    let vector_end = current.len() / 8 * 8;
    for start in (0..vector_end).step_by(8) {
        // SAFETY: start is below vector_end, so each pointer addresses at
        // least 8 initialized i32 values. Unaligned loads are intentional.
        let pixels = unsafe { _mm256_loadu_si256(current.as_ptr().add(start).cast()) };
        let zero = _mm256_setzero_si256();
        let (left, top, top_left) = if start != 0 {
            let left = unsafe { _mm256_loadu_si256(current.as_ptr().add(start - 1).cast()) };
            if let Some(previous) = previous {
                (
                    left,
                    unsafe { _mm256_loadu_si256(previous.as_ptr().add(start).cast()) },
                    unsafe { _mm256_loadu_si256(previous.as_ptr().add(start - 1).cast()) },
                )
            } else {
                (left, zero, zero)
            }
        } else {
            let mut left_values = [0_i32; 8];
            left_values[0] = previous.map_or(0, |row| row[0]);
            left_values[1..].copy_from_slice(&current[..7]);
            let left = unsafe { _mm256_loadu_si256(left_values.as_ptr().cast()) };
            if let Some(previous) = previous {
                let mut top_left_values = [previous[0]; 8];
                top_left_values[1..].copy_from_slice(&previous[..7]);
                (
                    left,
                    unsafe { _mm256_loadu_si256(previous.as_ptr().cast()) },
                    unsafe { _mm256_loadu_si256(top_left_values.as_ptr().cast()) },
                )
            } else {
                (left, zero, zero)
            }
        };

        let ac = _mm256_sub_epi32(left, top_left);
        let ab = _mm256_sub_epi32(left, top);
        let bc = _mm256_sub_epi32(top, top_left);
        let gradient = _mm256_add_epi32(ac, top);
        let clamp_mask = _mm256_cmpgt_epi32(zero, _mm256_xor_si256(ab, bc));
        let clamp = _mm256_blendv_epi8(left, top, clamp_mask);
        let gradient_mask = _mm256_cmpgt_epi32(zero, _mm256_xor_si256(ac, bc));
        let prediction = _mm256_blendv_epi8(clamp, gradient, gradient_mask);
        let difference = _mm256_sub_epi32(pixels, prediction);
        let packed = _mm256_xor_si256(
            _mm256_slli_epi32::<1>(difference),
            _mm256_srai_epi32::<31>(difference),
        );
        let mut residuals = [0_u32; 8];
        unsafe { _mm256_storeu_si256(residuals.as_mut_ptr().cast(), packed) };
        crate::lossless::encode_residual_chunk(&residuals, run, code, output);
    }

    if vector_end != current.len() {
        let mut residuals = [0_u32; 8];
        for x in vector_end..current.len() {
            residuals[x - vector_end] = crate::lossless::predict_one(current, previous, x);
        }
        crate::lossless::encode_residual_chunk_len(
            &residuals,
            current.len() - vector_end,
            run,
            code,
            output,
        );
    }
}
