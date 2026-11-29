// The codestream structure and entropy model in this module are derived from
// libjxl's BSD-licensed fast-lossless encoder.  The implementation is native,
// safe Rust and has no C/C++ runtime dependency.

use crate::Error;
use crate::bit_writer::BitWriter;
use crate::entropy::{Histogram, LZ77_MIN_LENGTH, PrefixCode};
use crate::simd::RowKernel;
use wide::{CmpLt, i32x8};

const GROUP_DIM: usize = 256;
const DC_GROUP_DIM: usize = 2048;
const GROUP_SIZE_OFFSET: [usize; 4] = [0, 1024, 17_408, 4_211_712];
const TOC_BITS: [u32; 4] = [12, 16, 24, 32];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Gray8,
    GrayAlpha8,
    Rgb8,
    Rgba8,
}

impl PixelFormat {
    #[inline]
    pub const fn channels(self) -> usize {
        match self {
            Self::Gray8 => 1,
            Self::GrayAlpha8 => 2,
            Self::Rgb8 => 3,
            Self::Rgba8 => 4,
        }
    }

    #[inline]
    const fn has_alpha(self) -> bool {
        matches!(self, Self::GrayAlpha8 | Self::Rgba8)
    }

    #[inline]
    const fn is_color(self) -> bool {
        matches!(self, Self::Rgb8 | Self::Rgba8)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    /// One input pass and a static entropy model. Optimized for throughput.
    #[default]
    Fastest,
    /// Samples each group to adapt the entropy model to the image.
    Balanced,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EncoderConfig {
    /// Worker count. `None` uses the Rayon global pool.
    pub threads: Option<core::num::NonZeroUsize>,
    pub effort: Effort,
}

#[derive(Debug, Clone, Default)]
pub struct Encoder {
    config: EncoderConfig,
}

impl Encoder {
    pub const fn new(config: EncoderConfig) -> Self {
        Self { config }
    }

    /// Encodes an interleaved 8-bit image to a bare JPEG XL codestream.
    pub fn encode(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
        stride: usize,
        format: PixelFormat,
    ) -> Result<Vec<u8>, Error> {
        validate_input(pixels, width, height, stride, format)?;

        #[cfg(feature = "parallel")]
        if let Some(threads) = self.config.threads {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads.get())
                .build()
                .expect("valid local Rayon pool");
            return pool.install(|| self.encode_validated(pixels, width, height, stride, format));
        }

        self.encode_validated(pixels, width, height, stride, format)
    }

    fn encode_validated(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
        stride: usize,
        format: PixelFormat,
    ) -> Result<Vec<u8>, Error> {
        let channels = format.channels();
        let groups_x = width.div_ceil(GROUP_DIM);
        let groups_y = height.div_ceil(GROUP_DIM);
        let dc_groups = width.div_ceil(DC_GROUP_DIM) * height.div_ceil(DC_GROUP_DIM);
        let ac_groups = groups_x * groups_y;
        let one_group = ac_groups == 1;
        let total_groups = if one_group {
            1
        } else {
            2 + dc_groups + ac_groups
        };

        let jobs: Vec<GroupJob> = (0..ac_groups)
            .map(|index| {
                let gx = index % groups_x;
                let gy = index / groups_x;
                GroupJob {
                    x: gx * GROUP_DIM,
                    y: gy * GROUP_DIM,
                    width: (width - gx * GROUP_DIM).min(GROUP_DIM),
                    height: (height - gy * GROUP_DIM).min(GROUP_DIM),
                }
            })
            .collect();

        let codes: [PrefixCode; 4] = if self.config.effort == Effort::Balanced {
            let histograms = collect_histograms(pixels, stride, format, &jobs);
            core::array::from_fn(|channel| {
                PrefixCode::for_8_bit_with_histogram(format.is_color(), &histograms[channel])
            })
        } else {
            let code =
                PrefixCode::for_8_bit_with_histogram(format.is_color(), &Histogram::default());
            core::array::from_fn(|_| code.clone())
        };

        let encode_job =
            |job: &GroupJob| encode_group(pixels, stride, format, *job, one_group, &codes);

        #[cfg(feature = "parallel")]
        let ac_data: Vec<Group> = {
            use rayon::prelude::*;
            jobs.par_iter().map(encode_job).collect()
        };

        #[cfg(not(feature = "parallel"))]
        let ac_data: Vec<Group> = { jobs.iter().map(encode_job).collect() };

        let mut groups: Vec<Group> = (0..total_groups).map(|_| Group::default()).collect();
        prepare_dc_global(
            one_group,
            width,
            height,
            channels,
            &codes,
            &mut groups[0].parts[0],
        );
        if one_group {
            let mut encoded = ac_data.into_iter().next().expect("one AC group");
            groups[0].parts[0].append(&encoded.parts[0]);
            for channel in 1..channels {
                groups[0].parts[channel] = core::mem::take(&mut encoded.parts[channel]);
            }
        } else {
            let first_ac = 2 + dc_groups;
            for (index, group) in ac_data.into_iter().enumerate() {
                groups[first_ac + index] = group;
            }
        }

        let group_sizes: Vec<usize> = groups
            .iter()
            .map(|group| group.byte_len(channels))
            .collect();
        let header = write_header(width, height, format, &group_sizes);
        let estimated = header.bit_len() / 8 + group_sizes.iter().sum::<usize>();
        let mut output = BitWriter::with_capacity(estimated);
        output.append(&header);
        for group in &groups {
            for part in &group.parts[..channels] {
                output.append(part);
            }
            output.pad_to_byte();
        }
        Ok(output.into_padded_bytes())
    }

    pub fn encode_tightly_packed(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
        format: PixelFormat,
    ) -> Result<Vec<u8>, Error> {
        self.encode(pixels, width, height, width * format.channels(), format)
    }
}

#[derive(Clone, Copy)]
struct GroupJob {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

#[derive(Default)]
struct Group {
    parts: [BitWriter; 4],
}

impl Group {
    fn byte_len(&self, channels: usize) -> usize {
        self.parts[..channels]
            .iter()
            .map(BitWriter::bit_len)
            .sum::<usize>()
            .div_ceil(8)
    }
}

fn validate_input(
    pixels: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    format: PixelFormat,
) -> Result<(), Error> {
    if width == 0 || height == 0 {
        return Err(Error::ZeroDimension);
    }
    if width > (1 << 30) || height > (1 << 30) {
        return Err(Error::DimensionTooLarge { width, height });
    }
    let minimum_stride = width
        .checked_mul(format.channels())
        .ok_or(Error::DimensionTooLarge { width, height })?;
    if stride < minimum_stride {
        return Err(Error::InvalidStride {
            minimum: minimum_stride,
            actual: stride,
        });
    }
    let minimum_len = stride
        .checked_mul(height - 1)
        .and_then(|prefix| prefix.checked_add(minimum_stride))
        .ok_or(Error::DimensionTooLarge { width, height })?;
    if pixels.len() < minimum_len {
        return Err(Error::InputTooShort {
            minimum: minimum_len,
            actual: pixels.len(),
        });
    }
    Ok(())
}

fn collect_histograms(
    pixels: &[u8],
    stride: usize,
    format: PixelFormat,
    jobs: &[GroupJob],
) -> [Histogram; 4] {
    let collect = |job: &GroupJob| sample_group(pixels, stride, format, *job);

    #[cfg(feature = "parallel")]
    let samples: Vec<[Histogram; 4]> = {
        use rayon::prelude::*;
        jobs.par_iter().map(collect).collect()
    };

    #[cfg(not(feature = "parallel"))]
    let samples: Vec<[Histogram; 4]> = { jobs.iter().map(collect).collect() };

    let mut total: [Histogram; 4] = core::array::from_fn(|_| Histogram::default());
    for sample in samples {
        for channel in 0..format.channels() {
            total[channel].merge(&sample[channel]);
        }
    }
    total
}

fn sample_group(
    pixels: &[u8],
    stride: usize,
    format: PixelFormat,
    job: GroupJob,
) -> [Histogram; 4] {
    const SAMPLE_ROWS: usize = 4;
    let channels = format.channels();
    let first_sample = job.height.saturating_sub(SAMPLE_ROWS) / 2;
    let last_sample = (first_sample + SAMPLE_ROWS).min(job.height);
    let mut histograms: [Histogram; 4] = core::array::from_fn(|_| Histogram::default());
    let mut previous: [Vec<i32>; 4] = core::array::from_fn(|_| vec![0; job.width]);
    let mut current: [Vec<i32>; 4] = core::array::from_fn(|_| vec![0; job.width]);
    let mut runs = [0_usize; 4];

    for local_y in 0..last_sample {
        let row_start = (job.y + local_y) * stride + job.x * channels;
        let row = &pixels[row_start..row_start + job.width * channels];
        fill_transformed_row(row, job.width, format, &mut current);
        if local_y >= first_sample {
            for channel in 0..channels {
                observe_row(
                    &current[channel],
                    if local_y == 0 {
                        None
                    } else {
                        Some(&previous[channel])
                    },
                    &mut runs[channel],
                    &mut histograms[channel],
                );
            }
        }
        core::mem::swap(&mut current, &mut previous);
    }
    // The last zero run is intentionally omitted: its actual encoded length
    // depends on pixels beyond the sample window.
    histograms
}

fn observe_row(
    current: &[i32],
    previous: Option<&[i32]>,
    run: &mut usize,
    histogram: &mut Histogram,
) {
    for chunk_start in (0..current.len()).step_by(8) {
        let chunk_end = (chunk_start + 8).min(current.len());
        let length = chunk_end - chunk_start;
        let residuals = if length == 8 {
            predict_eight(current, previous, chunk_start)
        } else {
            let mut values = [0_u32; 8];
            for x in chunk_start..chunk_end {
                values[x - chunk_start] = predict_one(current, previous, x);
            }
            values
        };
        let prefix = residuals[..length]
            .iter()
            .take_while(|&&value| value == 0)
            .count();
        if prefix == length && (*run > 0 || prefix > LZ77_MIN_LENGTH) {
            *run += prefix;
        } else if prefix + *run > LZ77_MIN_LENGTH {
            histogram.run(*run + prefix);
            for &value in &residuals[prefix..length] {
                histogram.value(value);
            }
            *run = 0;
        } else {
            for &value in &residuals[..length] {
                histogram.value(value);
            }
        }
    }
}

fn encode_group(
    pixels: &[u8],
    stride: usize,
    format: PixelFormat,
    job: GroupJob,
    one_group: bool,
    codes: &[PrefixCode; 4],
) -> Group {
    let channels = format.channels();
    let mut group = Group::default();
    if !one_group {
        group.parts[0].write(1, 1); // global tree
        group.parts[0].write(1, 1); // default weighted predictor parameters
        group.parts[0].write(2, 0); // no local transforms
    }

    let mut previous: [Vec<i32>; 4] = core::array::from_fn(|_| vec![0; job.width]);
    let mut current: [Vec<i32>; 4] = core::array::from_fn(|_| vec![0; job.width]);
    let mut runs = [0_usize; 4];
    let row_kernel = RowKernel::detect();

    for local_y in 0..job.height {
        let row_start = (job.y + local_y) * stride + job.x * channels;
        let row = &pixels[row_start..row_start + job.width * channels];
        fill_transformed_row(row, job.width, format, &mut current);

        for channel in 0..channels {
            row_kernel.encode_row(
                &current[channel],
                if local_y == 0 {
                    None
                } else {
                    Some(&previous[channel])
                },
                &mut runs[channel],
                &codes[channel],
                &mut group.parts[channel],
            );
        }
        core::mem::swap(&mut current, &mut previous);
    }
    for channel in 0..channels {
        codes[channel].write_run(&mut group.parts[channel], runs[channel]);
    }
    group
}

#[inline]
fn fill_transformed_row(row: &[u8], width: usize, format: PixelFormat, output: &mut [Vec<i32>; 4]) {
    let [first, second, third, fourth] = output;
    match format {
        PixelFormat::Gray8 => {
            for (sample, target) in row[..width].iter().zip(&mut first[..width]) {
                *target = i32::from(*sample);
            }
        }
        PixelFormat::GrayAlpha8 => {
            for ((pixel, gray), alpha) in row[..width * 2]
                .chunks_exact(2)
                .zip(&mut first[..width])
                .zip(&mut second[..width])
            {
                *gray = i32::from(pixel[0]);
                *alpha = i32::from(pixel[1]);
            }
        }
        PixelFormat::Rgb8 => {
            for (((pixel, y), co_target), cg_target) in row[..width * 3]
                .chunks_exact(3)
                .zip(&mut first[..width])
                .zip(&mut second[..width])
                .zip(&mut third[..width])
            {
                let r = i32::from(pixel[0]);
                let g = i32::from(pixel[1]);
                let b = i32::from(pixel[2]);
                let co = r - b;
                let temporary = b + (co >> 1);
                let cg = g - temporary;
                *y = temporary + (cg >> 1);
                *co_target = co;
                *cg_target = cg;
            }
        }
        PixelFormat::Rgba8 => {
            for ((((pixel, y), co_target), cg_target), alpha) in row[..width * 4]
                .chunks_exact(4)
                .zip(&mut first[..width])
                .zip(&mut second[..width])
                .zip(&mut third[..width])
                .zip(&mut fourth[..width])
            {
                let r = i32::from(pixel[0]);
                let g = i32::from(pixel[1]);
                let b = i32::from(pixel[2]);
                let co = r - b;
                let temporary = b + (co >> 1);
                let cg = g - temporary;
                *y = temporary + (cg >> 1);
                *co_target = co;
                *cg_target = cg;
                *alpha = i32::from(pixel[3]);
            }
        }
    }
}

pub(crate) fn encode_row_portable(
    current: &[i32],
    previous: Option<&[i32]>,
    run: &mut usize,
    code: &PrefixCode,
    output: &mut BitWriter,
) {
    for chunk_start in (0..current.len()).step_by(8) {
        let chunk_end = (chunk_start + 8).min(current.len());
        let length = chunk_end - chunk_start;
        let residuals = if length == 8 {
            predict_eight(current, previous, chunk_start)
        } else {
            let mut values = [0_u32; 8];
            for x in chunk_start..chunk_end {
                values[x - chunk_start] = predict_one(current, previous, x);
            }
            values
        };
        encode_residual_chunk_len(&residuals, length, run, code, output);
    }
}

#[inline]
pub(crate) fn encode_residual_chunk(
    residuals: &[u32; 8],
    run: &mut usize,
    code: &PrefixCode,
    output: &mut BitWriter,
) {
    encode_residual_chunk_len(residuals, 8, run, code, output);
}

#[inline]
pub(crate) fn encode_residual_chunk_len(
    residuals: &[u32; 8],
    length: usize,
    run: &mut usize,
    code: &PrefixCode,
    output: &mut BitWriter,
) {
    let prefix = residuals[..length]
        .iter()
        .take_while(|&&value| value == 0)
        .count();
    if prefix == length && (*run > 0 || prefix > LZ77_MIN_LENGTH) {
        *run += prefix;
    } else if prefix + *run > LZ77_MIN_LENGTH {
        code.write_run(output, *run + prefix);
        code.write_values(output, residuals, prefix, length);
        *run = 0;
    } else {
        code.write_values(output, residuals, 0, length);
    }
}

#[inline]
pub(crate) fn predict_one(current: &[i32], previous: Option<&[i32]>, x: usize) -> u32 {
    let (left, top, top_left) = if let Some(previous) = previous {
        if x == 0 {
            (previous[0], previous[0], previous[0])
        } else {
            (current[x - 1], previous[x], previous[x - 1])
        }
    } else if x == 0 {
        (0, 0, 0)
    } else {
        (current[x - 1], 0, 0)
    };
    let ac = left - top_left;
    let ab = left - top;
    let bc = top - top_left;
    let gradient = ac + top;
    let clamp = if (ab ^ bc) < 0 { top } else { left };
    let prediction = if (ac ^ bc) < 0 { gradient } else { clamp };
    pack_signed(current[x] - prediction)
}

#[inline]
fn predict_eight(current: &[i32], previous: Option<&[i32]>, start: usize) -> [u32; 8] {
    let pixels = load_eight(&current[start..start + 8]);
    let zero = i32x8::splat(0);
    let (left, top, top_left) = if start != 0 {
        (
            load_eight(&current[start - 1..start + 7]),
            previous.map_or(zero, |row| load_eight(&row[start..start + 8])),
            previous.map_or(zero, |row| load_eight(&row[start - 1..start + 7])),
        )
    } else if let Some(previous) = previous {
        let mut left = [0_i32; 8];
        left[0] = previous[0];
        left[1..].copy_from_slice(&current[..7]);
        let mut top_left = [previous[0]; 8];
        top_left[1..].copy_from_slice(&previous[..7]);
        (
            i32x8::new(left),
            load_eight(&previous[..8]),
            i32x8::new(top_left),
        )
    } else {
        let mut left = [0_i32; 8];
        left[1..].copy_from_slice(&current[..7]);
        (i32x8::new(left), zero, zero)
    };
    let ac = left - top_left;
    let ab = left - top;
    let bc = top - top_left;
    let gradient = ac + top;
    let clamp = (ab ^ bc).cmp_lt(zero).blend(top, left);
    let prediction = (ac ^ bc).cmp_lt(zero).blend(gradient, clamp);
    let difference = pixels - prediction;
    let packed = ((difference << 1_i32) ^ (difference >> 31_i32)).to_array();
    packed.map(|value| value as u32)
}

#[inline]
fn load_eight(values: &[i32]) -> i32x8 {
    i32x8::new(values.try_into().expect("eight pixels"))
}

#[inline]
const fn pack_signed(value: i32) -> u32 {
    ((value as u32) << 1) ^ ((value >> 31) as u32)
}

fn prepare_dc_global(
    one_group: bool,
    width: usize,
    height: usize,
    channels: usize,
    codes: &[PrefixCode; 4],
    output: &mut BitWriter,
) {
    let reserve = if one_group { width * height * 2 } else { 512 };
    *output = BitWriter::with_capacity(reserve);
    output.write(1, 1); // default DC dequantization
    output.write(1, 1); // global tree and histograms
    output.write(1, 0); // no LZ77 for the tree

    output.write(1, 1); // simple tree context map
    output.write(2, 0); // all contexts in one cluster
    output.write(1, 1); // prefix code for tree
    output.write(4, 0); // hybrid uint 000
    output.write(6, 0b100011); // alphabet size 4
    output.write(2, 1); // simple prefix code
    output.write(2, 3); // four symbols
    output.write(2, 0);
    output.write(2, 1);
    output.write(2, 2);
    output.write(2, 3);
    output.write(1, 0); // first tree representation

    const SYMBOL_BITS: [u64; 6] = [0b00, 0b10, 0b001, 0b101, 0b0011, 0b0111];
    const SYMBOL_NBITS: [u32; 6] = [2, 2, 3, 3, 4, 4];
    const TREE: [usize; 26] = [
        1, 2, 1, 4, 1, 0, 0, 5, 0, 0, 0, 0, 5, 0, 0, 0, 0, 5, 0, 0, 0, 0, 5, 0, 0, 0,
    ];
    for symbol in TREE {
        output.write(SYMBOL_NBITS[symbol], SYMBOL_BITS[symbol]);
    }

    output.write(1, 1); // LZ77 for pixels
    output.write(2, 0); // offset 224
    output.write(4, 0b1010); // minimum length 7
    output.write(4, 4); // hybrid uint 400 for lengths
    output.write(3, 0);
    output.write(3, 0);
    output.write(1, 1); // simple context map
    output.write(2, 3); // three bits per entry
    for cluster in [4_u64, 3, 2, 1, 0] {
        output.write(3, cluster);
    }
    output.write(1, 1); // prefix codes
    output.write(4, 0); // distance hybrid uint
    for _ in 0..4 {
        output.write(4, 0); // symbol hybrid uint
    }
    output.write(5, 0b00001); // distance alphabet size 2
    for _ in 0..4 {
        output.write(1, 1);
        output.write(4, 8);
        output.write(8, 256); // symbol alphabet size 512
    }
    output.write(2, 1); // simple one-symbol distance code
    output.write(2, 0);
    output.write(1, 1);
    for code in codes {
        code.write_description(output);
    }
    output.write(1, 1); // global tree
    output.write(1, 1); // default weighted predictor parameters
    if channels > 2 {
        output.write(2, 1); // one transform
        output.write(2, 0); // reversible color transform
        output.write(5, 0); // starts at channel zero
        output.write(2, 0); // YCoCg-R
    } else {
        output.write(2, 0); // no transforms
    }
    if !one_group {
        output.pad_to_byte();
    }
}

fn write_header(
    width: usize,
    height: usize,
    format: PixelFormat,
    group_sizes: &[usize],
) -> BitWriter {
    let mut output = BitWriter::with_capacity(128 + group_sizes.len() * 4);
    output.write(16, 0x0aff); // bare codestream signature
    output.write(1, 0); // non-small size header
    write_size(&mut output, height);
    output.write(3, 0); // no aspect-ratio shortcut
    write_size(&mut output, width);

    output.write(1, 0); // metadata not all default
    output.write(1, 0); // no extra metadata fields
    output.write(1, 0); // integer samples
    output.write(2, 0); // eight bits per sample
    output.write(1, 1); // 16-bit modular buffer is sufficient
    if format.has_alpha() {
        output.write(2, 1); // one extra channel
        output.write(1, 1); // default 8-bit unassociated alpha
    } else {
        output.write(2, 0); // no extra channels
    }
    output.write(1, 0); // not XYB
    if format.is_color() {
        output.write(1, 1); // default sRGB color encoding
    } else {
        output.write(1, 0); // explicit grayscale color encoding
        output.write(1, 0); // no ICC profile
        output.write(2, 1); // grayscale
        output.write(2, 1); // D65 white point
        output.write(1, 0); // enumerated transfer function
        output.write(2, 0b10);
        output.write(4, 11); // sRGB transfer function
        output.write(2, 1); // relative rendering intent
    }
    output.write(2, 0); // no metadata extensions
    output.write(1, 1); // default transform data
    output.pad_to_byte();

    output.write(1, 0); // frame header not all default
    output.write(2, 0); // regular frame
    output.write(1, 1); // Modular encoding
    output.write(2, 0); // default flags
    output.write(1, 0); // not YCbCr
    output.write(2, 0); // no color upsampling
    if format.has_alpha() {
        output.write(2, 0); // no alpha upsampling
    }
    output.write(2, 1); // 256-pixel groups
    output.write(2, 0); // one pass
    output.write(1, 0); // full canvas and default origin
    output.write(2, 0); // replace blend mode
    if format.has_alpha() {
        output.write(2, 0); // replace alpha
    }
    output.write(1, 1); // last frame
    output.write(2, 0); // empty frame name
    output.write(1, 0); // loop filter not default
    output.write(1, 0); // no gaborish
    output.write(2, 0); // no EPF
    output.write(2, 0); // no LF extensions
    output.write(2, 0); // no frame extensions
    output.write(1, 0); // natural TOC order
    output.pad_to_byte();

    for &size in group_sizes {
        let bucket = toc_bucket(size);
        output.write(2, bucket as u64);
        output.write(
            TOC_BITS[bucket] - 2,
            (size - GROUP_SIZE_OFFSET[bucket]) as u64,
        );
    }
    output.pad_to_byte();
    output
}

fn write_size(output: &mut BitWriter, size: usize) {
    let value = size - 1;
    let (selector, bits) = if value < (1 << 9) {
        (0, 9)
    } else if value < (1 << 13) {
        (1, 13)
    } else if value < (1 << 18) {
        (2, 18)
    } else {
        (3, 30)
    };
    output.write(2, selector);
    output.write(bits, value as u64);
}

fn toc_bucket(size: usize) -> usize {
    let mut bucket = 0;
    while bucket < 3 && size >= GROUP_SIZE_OFFSET[bucket + 1] {
        bucket += 1;
    }
    bucket
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_short_rows_and_buffers() {
        let encoder = Encoder::default();
        assert!(matches!(
            encoder.encode(&[0; 10], 4, 1, 10, PixelFormat::Rgb8),
            Err(Error::InvalidStride { .. })
        ));
        assert!(matches!(
            encoder.encode(&[0; 11], 4, 1, 12, PixelFormat::Rgb8),
            Err(Error::InputTooShort { .. })
        ));
    }

    #[test]
    fn codestream_starts_with_signature() {
        let encoded = Encoder::default()
            .encode_tightly_packed(&[10, 20, 30], 1, 1, PixelFormat::Rgb8)
            .unwrap();
        assert_eq!(&encoded[..2], &[0xff, 0x0a]);
        assert!(encoded.len() > 20);
    }

    #[test]
    fn pack_signed_is_zigzag() {
        assert_eq!(pack_signed(0), 0);
        assert_eq!(pack_signed(-1), 1);
        assert_eq!(pack_signed(1), 2);
        assert_eq!(pack_signed(-2), 3);
    }

    #[test]
    fn transformed_row_matches_scalar_reference() {
        const WIDTH: usize = 17;
        for format in [
            PixelFormat::Gray8,
            PixelFormat::GrayAlpha8,
            PixelFormat::Rgb8,
            PixelFormat::Rgba8,
        ] {
            let channels = format.channels();
            let row: Vec<u8> = (0..WIDTH * channels)
                .map(|index| (index * 73 + index * index * 11) as u8)
                .collect();
            let mut actual: [Vec<i32>; 4] = core::array::from_fn(|_| vec![0; WIDTH]);
            let mut expected: [Vec<i32>; 4] = core::array::from_fn(|_| vec![0; WIDTH]);
            fill_transformed_row(&row, WIDTH, format, &mut actual);

            for x in 0..WIDTH {
                if format.is_color() {
                    let r = i32::from(row[channels * x]);
                    let g = i32::from(row[channels * x + 1]);
                    let b = i32::from(row[channels * x + 2]);
                    let co = r - b;
                    let temporary = b + (co >> 1);
                    let cg = g - temporary;
                    expected[0][x] = temporary + (cg >> 1);
                    expected[1][x] = co;
                    expected[2][x] = cg;
                } else {
                    expected[0][x] = i32::from(row[channels * x]);
                }
                if format.has_alpha() {
                    expected[channels - 1][x] = i32::from(row[channels * x + channels - 1]);
                }
            }
            assert_eq!(actual[..channels], expected[..channels]);
        }
    }

    #[test]
    fn simd_predictor_matches_scalar_predictor() {
        let current: Vec<i32> = (0..32)
            .map(|x| ((x * 73 + x * x * 11) & 255) - 64)
            .collect();
        let previous: Vec<i32> = (0..32)
            .map(|x| ((x * 29 + x * x * 7 + 91) & 255) - 64)
            .collect();
        for start in [0, 8, 16, 24] {
            let vector = predict_eight(&current, Some(&previous), start);
            let scalar =
                core::array::from_fn(|lane| predict_one(&current, Some(&previous), start + lane));
            assert_eq!(vector, scalar);
        }
    }
}
