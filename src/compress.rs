//! Transparent compression (gzip, bzip2, xz, zstd), with pure-Rust codecs.
//!
//! Input is recognised by its magic bytes, whatever the file is called;
//! output format is chosen by the file extension. Works on any `Read`/`Write`;
//! opening files is left to the caller.

use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::path::Path;

use structured_zstd::decoding::{ContentChecksum, FrameDecoder, StreamingDecoder};
use structured_zstd::encoding::{CompressionLevel, StreamingEncoder};

/// A supported compression format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Gzip,
    Bzip2,
    Xz,
    Zstd,
}

/// Bytes needed to recognise any format (the xz magic is the longest).
const MAGIC_LEN: usize = 6;

impl Format {
    /// The format of data starting with `head`; `None` if not compressed.
    pub fn from_magic(head: &[u8]) -> Option<Format> {
        match head {
            [0x1f, 0x8b, ..] => Some(Format::Gzip),
            [b'B', b'Z', b'h', b'1'..=b'9', ..] => Some(Format::Bzip2),
            [0xfd, b'7', b'z', b'X', b'Z', 0, ..] => Some(Format::Xz),
            // A normal frame, or a skippable one (pzstd, for one, starts with it).
            [0x28, 0xb5, 0x2f, 0xfd, ..] | [0x50..=0x5f, 0x2a, 0x4d, 0x18, ..] => Some(Format::Zstd),
            _ => None,
        }
    }

    /// The format named by the extension of `path` (`.gz`, `.bz2`, `.xz`,
    /// `.zst` or `.zstd`); `None` for any other.
    pub fn from_path(path: &Path) -> Option<Format> {
        match path.extension()?.to_str()? {
            "gz" => Some(Format::Gzip),
            "bz2" => Some(Format::Bzip2),
            "xz" => Some(Format::Xz),
            "zst" | "zstd" => Some(Format::Zstd),
            _ => None,
        }
    }
}

/// Buffer size for file and decompression I/O (64 KiB reduces syscalls 8× vs
/// the 8 KiB std default while keeping per-stream memory tiny).
const IO_BUF_CAPACITY: usize = 64 * 1024;

/// Read `input`, decompressing it if it starts with the magic bytes of a
/// [`Format`]. Files of several concatenated streams (as written by `bgzip`,
/// `pbzip2`, `pzstd` or `cat`) are read to the end.
pub fn reader<'a, R: Read + Send + 'a>(mut input: R) -> io::Result<Box<dyn BufRead + Send + 'a>> {
    let mut head = Vec::with_capacity(MAGIC_LEN);
    input.by_ref().take(MAGIC_LEN as u64).read_to_end(&mut head)?;
    let format = Format::from_magic(&head);
    let input = BufReader::with_capacity(IO_BUF_CAPACITY, Cursor::new(head).chain(input));
    let mut out: Box<dyn BufRead + Send + 'a> = match format {
        None => Box::new(input),
        Some(Format::Gzip) => Box::new(BufReader::with_capacity(IO_BUF_CAPACITY, flate2::bufread::MultiGzDecoder::new(input))),
        Some(Format::Bzip2) => Box::new(BufReader::with_capacity(IO_BUF_CAPACITY, bzip2::bufread::MultiBzDecoder::new(input))),
        Some(Format::Xz) => Box::new(BufReader::with_capacity(IO_BUF_CAPACITY, lzma_rust2::XzReader::new(input, true))),
        Some(Format::Zstd) => {
            let mut decoder = FrameDecoder::new();
            decoder.set_content_checksum(ContentChecksum::Verify);
            Box::new(BufReader::with_capacity(IO_BUF_CAPACITY, StreamingDecoder::new_with_decoder(input, decoder)))
        }
    };
    // Report corrupt data here: FASTA parsers take an error in the first
    // bytes for an empty file.
    out.fill_buf()?;
    Ok(out)
}

/// Compressing writer. Call [`Writer::finish`] at the end: `flush` alone does
/// not complete a compressed stream. The output depends only on the data (no
/// timestamps).
pub struct Writer<W: Write>(Encoder<W>);

enum Encoder<W: Write> {
    Plain(W),
    Gzip(flate2::write::GzEncoder<W>),
    Bzip2(bzip2::write::BzEncoder<W>),
    Xz(Box<lzma_rust2::XzWriter<W>>),
    Zstd(Box<StreamingEncoder<W>>),
}

impl<W: Write> Writer<W> {
    /// Write to `out` in `format` (`None`: uncompressed).
    pub fn new(out: W, format: Option<Format>) -> io::Result<Self> {
        Ok(Writer(match format {
            None => Encoder::Plain(out),
            Some(Format::Gzip) => {
                Encoder::Gzip(flate2::GzBuilder::new().mtime(0).write(out, flate2::Compression::default()))
            }
            // The default levels (and zstd checksum) of the command-line programs.
            Some(Format::Bzip2) => Encoder::Bzip2(bzip2::write::BzEncoder::new(out, bzip2::Compression::best())),
            Some(Format::Xz) => {
                Encoder::Xz(Box::new(lzma_rust2::XzWriter::new(out, lzma_rust2::XzOptions::with_preset(6))?))
            }
            Some(Format::Zstd) => {
                let mut e = StreamingEncoder::new(out, CompressionLevel::Default);
                e.set_content_checksum(true)?;
                Encoder::Zstd(Box::new(e))
            }
        }))
    }

    /// Complete the compressed stream, flush, and return the inner writer.
    pub fn finish(self) -> io::Result<W> {
        let mut out = match self.0 {
            Encoder::Plain(w) => w,
            Encoder::Gzip(e) => e.finish()?,
            Encoder::Bzip2(e) => e.finish()?,
            Encoder::Xz(e) => e.finish()?,
            Encoder::Zstd(e) => e.finish()?,
        };
        out.flush()?;
        Ok(out)
    }
}

impl<W: Write> Write for Writer<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match &mut self.0 {
            Encoder::Plain(w) => w.write(buf),
            Encoder::Gzip(e) => e.write(buf),
            Encoder::Bzip2(e) => e.write(buf),
            Encoder::Xz(e) => e.write(buf),
            Encoder::Zstd(e) => e.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match &mut self.0 {
            Encoder::Plain(w) => w.flush(),
            Encoder::Gzip(e) => e.flush(),
            Encoder::Bzip2(e) => e.flush(),
            Encoder::Xz(e) => e.flush(),
            Encoder::Zstd(e) => e.flush(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORMATS: [Format; 4] = [Format::Gzip, Format::Bzip2, Format::Xz, Format::Zstd];

    fn compress(data: &[u8], format: Format) -> Vec<u8> {
        let mut w = Writer::new(Vec::new(), Some(format)).unwrap();
        w.write_all(data).unwrap();
        w.finish().unwrap()
    }

    fn decompress(data: &[u8]) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        reader(data)?.read_to_end(&mut out)?;
        Ok(out)
    }

    /// Pseudo-random bases: several zstd blocks (128 KiB) of them.
    fn bases(n: usize) -> Vec<u8> {
        let mut x = 1u64;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                b"ACGT"[(x >> 62) as usize]
            })
            .collect()
    }

    #[test]
    fn round_trips() {
        for data in [Vec::new(), b"A".to_vec(), bases(500_000)] {
            assert_eq!(decompress(&data).unwrap(), data);
            for f in FORMATS {
                let z = compress(&data, f);
                assert_eq!(Format::from_magic(&z), Some(f));
                assert_eq!(z, compress(&data, f), "{f:?} must be deterministic");
                assert!(decompress(&z).unwrap() == data, "{f:?}, {} bytes", data.len());
            }
        }
    }

    #[test]
    fn concatenated_streams_are_read_to_the_end() {
        let (a, b) = (bases(200_000), b"ACGT\n".to_vec());
        for f in FORMATS {
            let z = [compress(&a, f), compress(&b, f)].concat();
            assert!(decompress(&z).unwrap() == [a.clone(), b.clone()].concat(), "{f:?}");
        }
        // zstd: skippable frames, first and between the others.
        let skip = [&[0x50, 0x2a, 0x4d, 0x18, 3, 0, 0, 0][..], b"xyz"].concat();
        let z = [skip.clone(), compress(&a, Format::Zstd), skip.clone(), compress(&b, Format::Zstd)].concat();
        assert!(decompress(&z).unwrap() == [a, b].concat());
        assert!(decompress(&skip[..skip.len() - 1]).is_err());
    }

    #[test]
    fn damaged_streams_are_errors() {
        let data = bases(200_000);
        for f in FORMATS {
            let z = compress(&data, f);
            for len in [MAGIC_LEN, z.len() / 2, z.len() - 1] {
                assert!(decompress(&z[..len]).is_err(), "{f:?} cut to {len} of {} bytes", z.len());
            }
        }
        // The last four bytes of a zstd frame are its checksum.
        let mut z = compress(&data, Format::Zstd);
        *z.last_mut().unwrap() ^= 1;
        assert!(decompress(&z).is_err());
    }

    #[test]
    fn extensions() {
        for (name, f) in [
            ("a.gff.gz", Some(Format::Gzip)),
            ("a.gff.bz2", Some(Format::Bzip2)),
            ("a.gff.xz", Some(Format::Xz)),
            ("a.gff.zst", Some(Format::Zstd)),
            ("a.gff.zstd", Some(Format::Zstd)),
            ("a.gz.gff", None),
            ("gz", None),
        ] {
            assert_eq!(Format::from_path(Path::new(name)), f, "{name}");
        }
    }
}
