use std::fs;
use std::io::Write;
use std::num::NonZeroUsize;
use std::path::Path;
use std::time::Instant;

use ujxl::{Effort, Encoder, EncoderConfig, Error, PixelFormat};

fn main() {
    if let Err(error) = run() {
        eprintln!("ujxl: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Error> {
    let mut positional = Vec::new();
    let mut threads = None;
    let mut effort = Effort::Fastest;
    let mut repetitions = NonZeroUsize::new(1).unwrap();
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "-t" | "--threads" => {
                let value = args.next().ok_or_else(|| {
                    Error::InvalidInput("--threads requires a positive integer".into())
                })?;
                let parsed = value
                    .parse::<usize>()
                    .map_err(|_| Error::InvalidInput(format!("invalid thread count: {value}")))?;
                threads = NonZeroUsize::new(parsed);
                if threads.is_none() {
                    return Err(Error::InvalidThreads);
                }
            }
            "-e" | "--effort" => {
                effort = match args.next().as_deref() {
                    Some("1") => Effort::Fastest,
                    Some("2") => Effort::Balanced,
                    Some(value) => {
                        return Err(Error::InvalidInput(format!(
                            "invalid effort {value}; expected 1 or 2"
                        )));
                    }
                    None => {
                        return Err(Error::InvalidInput("--effort requires 1 or 2".into()));
                    }
                };
            }
            "--repeat" => {
                let value = args.next().ok_or_else(|| {
                    Error::InvalidInput("--repeat requires a positive integer".into())
                })?;
                repetitions = value
                    .parse::<usize>()
                    .ok()
                    .and_then(NonZeroUsize::new)
                    .ok_or_else(|| {
                        Error::InvalidInput(format!("invalid repetition count: {value}"))
                    })?;
            }
            _ if argument.starts_with('-') => {
                return Err(Error::InvalidInput(format!("unknown option: {argument}")));
            }
            _ => positional.push(argument),
        }
    }
    if positional.len() != 2 {
        print_help();
        return Err(Error::InvalidInput(
            "expected an input PGM/PPM and an output JXL path".into(),
        ));
    }

    let input = fs::read(&positional[0])
        .map_err(|error| Error::Io(format!("cannot read {}: {error}", positional[0])))?;
    let image = parse_pnm(&input)?;
    let encoder = Encoder::new(EncoderConfig { threads, effort });
    let start = Instant::now();
    let mut encoded = Vec::new();
    for _ in 0..repetitions.get() {
        encoded =
            encoder.encode_tightly_packed(image.pixels, image.width, image.height, image.format)?;
    }
    let elapsed = start.elapsed() / repetitions.get() as u32;

    let mut output = fs::File::create(Path::new(&positional[1]))
        .map_err(|error| Error::Io(format!("cannot create {}: {error}", positional[1])))?;
    output
        .write_all(&encoded)
        .map_err(|error| Error::Io(format!("cannot write {}: {error}", positional[1])))?;

    let megapixels = image.width as f64 * image.height as f64 / 1_000_000.0;
    let speed = megapixels / elapsed.as_secs_f64();
    eprintln!(
        "{}x{} -> {} bytes in {:.3} ms ({:.1} MP/s)",
        image.width,
        image.height,
        encoded.len(),
        elapsed.as_secs_f64() * 1000.0,
        speed,
    );
    Ok(())
}

fn print_help() {
    eprintln!(
        "Usage: ujxl [--threads N] [--effort 1|2] [--repeat N] INPUT.{{pgm,ppm,pam}} OUTPUT.jxl"
    );
    eprintln!("Encodes binary 8-bit P5/P6/P7 Netpbm images losslessly.");
    eprintln!("Effort 1 maximizes throughput; effort 2 samples an adaptive entropy model.");
}

struct Pnm<'a> {
    pixels: &'a [u8],
    width: usize,
    height: usize,
    format: PixelFormat,
}

fn parse_pnm(input: &[u8]) -> Result<Pnm<'_>, Error> {
    if input.starts_with(b"P7") {
        return parse_pam(input);
    }
    let mut cursor = 0;
    let magic = token(input, &mut cursor)?;
    let format = match magic {
        b"P5" => PixelFormat::Gray8,
        b"P6" => PixelFormat::Rgb8,
        _ => {
            return Err(Error::InvalidInput(
                "only binary P5 (PGM) and P6 (PPM) inputs are supported".into(),
            ));
        }
    };
    let width = parse_number(token(input, &mut cursor)?, "width")?;
    let height = parse_number(token(input, &mut cursor)?, "height")?;
    let maximum = parse_number(token(input, &mut cursor)?, "maximum sample")?;
    if maximum != 255 {
        return Err(Error::InvalidInput(format!(
            "PNM maximum sample must be 255, got {maximum}"
        )));
    }
    if cursor >= input.len() || !input[cursor].is_ascii_whitespace() {
        return Err(Error::InvalidInput(
            "PNM header is not followed by pixel data".into(),
        ));
    }
    cursor += 1;
    let expected = width
        .checked_mul(height)
        .and_then(|samples| samples.checked_mul(format.channels()))
        .ok_or_else(|| Error::InvalidInput("PNM dimensions overflow".into()))?;
    if input.len() - cursor < expected {
        return Err(Error::InputTooShort {
            minimum: expected,
            actual: input.len() - cursor,
        });
    }
    Ok(Pnm {
        pixels: &input[cursor..cursor + expected],
        width,
        height,
        format,
    })
}

fn parse_pam(input: &[u8]) -> Result<Pnm<'_>, Error> {
    let mut cursor = 0;
    let mut width = None;
    let mut height = None;
    let mut depth = None;
    let mut maximum = None;
    let mut tuple_type = None;

    loop {
        let start = cursor;
        let Some(relative_end) = input[start..].iter().position(|&byte| byte == b'\n') else {
            return Err(Error::InvalidInput("truncated PAM header".into()));
        };
        cursor = start + relative_end + 1;
        let line = input[start..start + relative_end]
            .strip_suffix(b"\r")
            .unwrap_or(&input[start..start + relative_end]);
        let line = line.trim_ascii();
        if line == b"P7" || line.is_empty() || line.starts_with(b"#") {
            continue;
        }
        if line == b"ENDHDR" {
            break;
        }
        let split = line
            .iter()
            .position(u8::is_ascii_whitespace)
            .ok_or_else(|| Error::InvalidInput("invalid PAM header field".into()))?;
        let key = &line[..split];
        let value = line[split..].trim_ascii();
        match key {
            b"WIDTH" => width = Some(parse_number(value, "width")?),
            b"HEIGHT" => height = Some(parse_number(value, "height")?),
            b"DEPTH" => depth = Some(parse_number(value, "depth")?),
            b"MAXVAL" => maximum = Some(parse_number(value, "maximum sample")?),
            b"TUPLTYPE" => tuple_type = Some(value),
            _ => {}
        }
    }
    let width = width.ok_or_else(|| Error::InvalidInput("PAM WIDTH is missing".into()))?;
    let height = height.ok_or_else(|| Error::InvalidInput("PAM HEIGHT is missing".into()))?;
    let depth = depth.ok_or_else(|| Error::InvalidInput("PAM DEPTH is missing".into()))?;
    if maximum != Some(255) {
        return Err(Error::InvalidInput(
            "PAM MAXVAL must be 255 for 8-bit input".into(),
        ));
    }
    let format = match (depth, tuple_type) {
        (1, Some(b"GRAYSCALE")) | (1, None) => PixelFormat::Gray8,
        (2, Some(b"GRAYSCALE_ALPHA")) | (2, None) => PixelFormat::GrayAlpha8,
        (3, Some(b"RGB")) | (3, None) => PixelFormat::Rgb8,
        (4, Some(b"RGB_ALPHA")) | (4, None) => PixelFormat::Rgba8,
        _ => {
            return Err(Error::InvalidInput(format!(
                "unsupported PAM depth/tuple type (depth {depth})"
            )));
        }
    };
    let expected = width
        .checked_mul(height)
        .and_then(|samples| samples.checked_mul(format.channels()))
        .ok_or_else(|| Error::InvalidInput("PAM dimensions overflow".into()))?;
    if input.len() - cursor < expected {
        return Err(Error::InputTooShort {
            minimum: expected,
            actual: input.len() - cursor,
        });
    }
    Ok(Pnm {
        pixels: &input[cursor..cursor + expected],
        width,
        height,
        format,
    })
}

fn token<'a>(input: &'a [u8], cursor: &mut usize) -> Result<&'a [u8], Error> {
    loop {
        while *cursor < input.len() && input[*cursor].is_ascii_whitespace() {
            *cursor += 1;
        }
        if *cursor < input.len() && input[*cursor] == b'#' {
            while *cursor < input.len() && input[*cursor] != b'\n' {
                *cursor += 1;
            }
            continue;
        }
        break;
    }
    let start = *cursor;
    while *cursor < input.len() && !input[*cursor].is_ascii_whitespace() && input[*cursor] != b'#' {
        *cursor += 1;
    }
    if start == *cursor {
        return Err(Error::InvalidInput("truncated PNM header".into()));
    }
    Ok(&input[start..*cursor])
}

fn parse_number(token: &[u8], field: &str) -> Result<usize, Error> {
    std::str::from_utf8(token)
        .ok()
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| Error::InvalidInput(format!("invalid PNM {field}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_comments_in_pnm_header() {
        let image = parse_pnm(b"P6\n# hello\n2 1\n255\n\x01\x02\x03\x04\x05\x06").unwrap();
        assert_eq!((image.width, image.height), (2, 1));
        assert_eq!(image.pixels, [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn parses_rgba_pam() {
        let image = parse_pnm(
            b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n\x01\x02\x03\x04",
        )
        .unwrap();
        assert_eq!(image.format, PixelFormat::Rgba8);
        assert_eq!(image.pixels, [1, 2, 3, 4]);
    }
}
