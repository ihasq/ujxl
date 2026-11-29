//! Native Rust JPEG XL encoding.
//!
//! The current fast path writes lossless 8-bit Modular codestreams directly;
//! it does not link to or call libjxl.  The bitstream layout and fast-lossless
//! entropy model are derived from the BSD-licensed JPEG XL reference encoder.

#![deny(unsafe_code)]

mod bit_writer;
mod entropy;
mod lossless;
#[allow(unsafe_code)]
mod simd;

use core::fmt;

pub use lossless::{Effort, Encoder, EncoderConfig, PixelFormat};

/// An encoding failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    ZeroDimension,
    DimensionTooLarge { width: usize, height: usize },
    InvalidStride { minimum: usize, actual: usize },
    InputTooShort { minimum: usize, actual: usize },
    InvalidThreads,
    Io(String),
    InvalidInput(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension => f.write_str("image dimensions must be non-zero"),
            Self::DimensionTooLarge { width, height } => {
                write!(f, "image dimensions {width}x{height} exceed JPEG XL limits")
            }
            Self::InvalidStride { minimum, actual } => {
                write!(
                    f,
                    "row stride is {actual} bytes; at least {minimum} are required"
                )
            }
            Self::InputTooShort { minimum, actual } => {
                write!(
                    f,
                    "pixel buffer is {actual} bytes; at least {minimum} are required"
                )
            }
            Self::InvalidThreads => f.write_str("thread count must be at least one"),
            Self::Io(message) | Self::InvalidInput(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {}
