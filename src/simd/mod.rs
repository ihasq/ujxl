//! Architecture-specific hot loops.
//!
//! Unsafe code is confined to this module. Every public wrapper performs or
//! relies on an explicit runtime feature check before entering a target-
//! feature function, and all loads/stores are bounded by 8-element slices.

#[cfg(target_arch = "x86")]
mod x86;
#[cfg(target_arch = "x86_64")]
mod x86;

use crate::bit_writer::BitWriter;
use crate::entropy::PrefixCode;

#[derive(Clone, Copy)]
pub(crate) enum RowKernel {
    Portable,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2,
}

impl RowKernel {
    #[inline]
    pub(crate) fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Self::Avx2;
        }
        Self::Portable
    }

    #[inline]
    pub(crate) fn encode_row(
        self,
        current: &[i32],
        previous: Option<&[i32]>,
        run: &mut usize,
        code: &PrefixCode,
        output: &mut BitWriter,
    ) {
        match self {
            Self::Portable => {
                crate::lossless::encode_row_portable(current, previous, run, code, output)
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => x86::encode_row(current, previous, run, code, output),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RowKernel;
    use crate::bit_writer::BitWriter;
    use crate::entropy::{Histogram, PrefixCode};

    #[test]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn avx2_row_kernel_matches_portable_bitstream() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let current: Vec<i32> = (0..253)
            .map(|x| ((x * 73 + x * x * 11) & 255) - 64)
            .collect();
        let previous: Vec<i32> = (0..253)
            .map(|x| ((x * 29 + x * x * 7 + 91) & 255) - 64)
            .collect();
        let code = PrefixCode::for_8_bit_with_histogram(true, &Histogram::default());
        let mut portable = BitWriter::default();
        let mut accelerated = BitWriter::default();
        let mut portable_run = 0;
        let mut accelerated_run = 0;
        RowKernel::Portable.encode_row(
            &current,
            Some(&previous),
            &mut portable_run,
            &code,
            &mut portable,
        );
        RowKernel::Avx2.encode_row(
            &current,
            Some(&previous),
            &mut accelerated_run,
            &code,
            &mut accelerated,
        );
        code.write_run(&mut portable, portable_run);
        code.write_run(&mut accelerated, accelerated_run);
        assert_eq!(
            portable.into_padded_bytes(),
            accelerated.into_padded_bytes()
        );
    }
}
