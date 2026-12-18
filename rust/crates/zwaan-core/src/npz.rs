//! Safe read-only NPZ/NPY archive validator for `argus doctor` / `argus inspect`.
//!
//! Production VoC inference belongs to the C++ backend; this module ONLY inspects
//! ZIP/NPY headers with strict bounds, overflow, and allocation caps.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{ArgusError, Result};

const MAX_ZIP_ENTRIES: usize = 256;
const MAX_ENTRY_NAME_LEN: usize = 512;
const MAX_NPY_HEADER_LEN: usize = 64 * 1024;
const MAX_NPZ_FILE_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NpyArrayMeta {
    pub name: String,
    pub compression_method: u16,
    pub compressed_size: u32,
    pub uncompressed_size: u32,
    pub descr: Option<String>,
    pub shape: Option<Vec<usize>>,
}

/// Inspect a `.npz` (ZIP of `.npy`) file safely without unbounded allocation or decompression bombs.
pub fn inspect_npz_metadata(path: &Path) -> Result<Vec<NpyArrayMeta>> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    if file_len > MAX_NPZ_FILE_BYTES {
        return Err(ArgusError::InvalidNpz(format!(
            "file size {file_len} exceeds cap {MAX_NPZ_FILE_BYTES}"
        )));
    }
    if file_len < 30 {
        return Err(ArgusError::InvalidNpz(
            "file too small to be a ZIP/NPZ".into(),
        ));
    }

    let mut entries = Vec::new();
    loop {
        let pos = f.stream_position()?;
        if pos + 4 > file_len {
            break;
        }
        let mut sig = [0u8; 4];
        f.read_exact(&mut sig)?;
        // Central directory header marks end of local entries.
        if &sig == b"PK\x01\x02" || &sig == b"PK\x05\x06" {
            break;
        }
        if &sig != b"PK\x03\x04" {
            return Err(ArgusError::InvalidNpz(format!(
                "unexpected ZIP signature at offset {pos}"
            )));
        }
        if entries.len() >= MAX_ZIP_ENTRIES {
            return Err(ArgusError::InvalidNpz(format!(
                "ZIP entry count exceeds cap {MAX_ZIP_ENTRIES}"
            )));
        }
        if pos + 30 > file_len {
            return Err(ArgusError::InvalidNpz("truncated ZIP local header".into()));
        }
        let mut hdr = [0u8; 26];
        f.read_exact(&mut hdr)?;
        let flags = u16::from_le_bytes([hdr[2], hdr[3]]);
        let method = u16::from_le_bytes([hdr[4], hdr[5]]);
        let comp_sz = u32::from_le_bytes([hdr[14], hdr[15], hdr[16], hdr[17]]);
        let uncomp_sz = u32::from_le_bytes([hdr[18], hdr[19], hdr[20], hdr[21]]);
        let name_len = u16::from_le_bytes([hdr[22], hdr[23]]) as usize;
        let extra_len = u16::from_le_bytes([hdr[24], hdr[25]]) as usize;

        if flags & 0x08 != 0 {
            return Err(ArgusError::InvalidNpz(
                "streaming data-descriptor ZIP entries are unsupported".into(),
            ));
        }
        if name_len == 0 || name_len > MAX_ENTRY_NAME_LEN {
            return Err(ArgusError::InvalidNpz(format!(
                "invalid entry name length {name_len}"
            )));
        }
        let data_start = pos
            .checked_add(30)
            .and_then(|v| v.checked_add(name_len as u64))
            .and_then(|v| v.checked_add(extra_len as u64))
            .ok_or_else(|| ArgusError::InvalidNpz("ZIP offset overflow".into()))?;
        let data_end = data_start
            .checked_add(u64::from(comp_sz))
            .ok_or_else(|| ArgusError::InvalidNpz("ZIP entry size overflow".into()))?;
        if data_end > file_len {
            return Err(ArgusError::InvalidNpz(format!(
                "ZIP entry payload out of bounds ({data_end} > {file_len})"
            )));
        }

        let mut name_buf = vec![0u8; name_len];
        f.read_exact(&mut name_buf)?;
        let name = String::from_utf8_lossy(&name_buf).into_owned();
        if name.contains("..") || name.starts_with('/') {
            return Err(ArgusError::InvalidNpz(format!(
                "unsafe ZIP entry path {name:?}"
            )));
        }
        f.seek(SeekFrom::Start(data_start))?;

        let (descr, shape) = if method == 0 && name.ends_with(".npy") {
            let preview_len = usize::min(comp_sz as usize, MAX_NPY_HEADER_LEN + 16);
            let mut preview = vec![0u8; preview_len];
            f.read_exact(&mut preview)?;
            let (d, s) = parse_npy_header(&preview)?;
            (Some(d), Some(s))
        } else {
            (None, None)
        };

        entries.push(NpyArrayMeta {
            name,
            compression_method: method,
            compressed_size: comp_sz,
            uncompressed_size: uncomp_sz,
            descr,
            shape,
        });
        f.seek(SeekFrom::Start(data_end))?;
    }

    if entries.is_empty() {
        return Err(ArgusError::InvalidNpz("archive contains no entries".into()));
    }
    Ok(entries)
}

/// Parse an NPY v1/v2/v3 header slice safely, returning `(descr, shape)`.
pub fn parse_npy_header(bytes: &[u8]) -> Result<(String, Vec<usize>)> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(ArgusError::InvalidNpz("missing NPY magic".into()));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(ArgusError::InvalidNpz("truncated NPY v2/v3 header".into()));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        other => {
            return Err(ArgusError::InvalidNpz(format!(
                "unsupported NPY version {other}"
            )))
        }
    };
    if hdr_len > MAX_NPY_HEADER_LEN {
        return Err(ArgusError::InvalidNpz(format!(
            "NPY header len {hdr_len} exceeds cap {MAX_NPY_HEADER_LEN}"
        )));
    }
    let hdr_end = hdr_start
        .checked_add(hdr_len)
        .ok_or_else(|| ArgusError::InvalidNpz("NPY header offset overflow".into()))?;
    if hdr_end > bytes.len() {
        return Err(ArgusError::InvalidNpz("truncated NPY header dict".into()));
    }
    let dict = std::str::from_utf8(&bytes[hdr_start..hdr_end])
        .map_err(|_| ArgusError::InvalidNpz("non-UTF8 NPY header".into()))?;

    let descr = extract_quoted_field(dict, "'descr'")
        .ok_or_else(|| ArgusError::InvalidNpz("missing NPY 'descr'".into()))?;
    let shape = extract_shape_tuple(dict)
        .ok_or_else(|| ArgusError::InvalidNpz("missing or invalid NPY 'shape'".into()))?;
    Ok((descr, shape))
}

fn extract_quoted_field(dict: &str, key: &str) -> Option<String> {
    let idx = dict.find(key)?;
    let rest = &dict[idx + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let quote = after.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let inner = &after[1..];
    let end = inner.find(quote)?;
    Some(inner[..end].to_string())
}

fn extract_shape_tuple(dict: &str) -> Option<Vec<usize>> {
    let idx = dict.find("'shape'")?;
    let rest = &dict[idx + 7..];
    let lparen = rest.find('(')?;
    let rparen = rest[lparen + 1..].find(')')?;
    let body = rest[lparen + 1..lparen + 1 + rparen].trim();
    if body.is_empty() {
        return Some(Vec::new());
    }
    let mut dims = Vec::new();
    for part in body.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        dims.push(t.parse::<usize>().ok()?);
    }
    Some(dims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn rejects_corrupt_and_traversal_npz_files() {
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(b"not a zip at all").unwrap();
        assert!(inspect_npz_metadata(f.path()).is_err());

        // Path traversal entry inside local ZIP header
        let mut f2 = NamedTempFile::new().unwrap();
        let name = b"../evil.npy";
        let mut z = Vec::new();
        z.extend_from_slice(b"PK\x03\x04");
        z.extend_from_slice(&[0u8; 22]);
        z.extend_from_slice(&(name.len() as u16).to_le_bytes());
        z.extend_from_slice(&0u16.to_le_bytes());
        z.extend_from_slice(name);
        f2.write_all(&z).unwrap();
        assert!(inspect_npz_metadata(f2.path()).is_err());

        // Truncated NPY header
        assert!(parse_npy_header(b"\x93NUMPY\x01\x00\xff\xffshort").is_err());
    }

    #[test]
    fn parses_valid_stored_npz_entry() {
        let hdr_dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (8,), }   \n";
        let mut npy = Vec::new();
        npy.extend_from_slice(b"\x93NUMPY\x01\x00");
        npy.extend_from_slice(&(hdr_dict.len() as u16).to_le_bytes());
        npy.extend_from_slice(hdr_dict.as_bytes());
        npy.extend_from_slice(&[0u8; 32]);

        let name = b"linear_w.npy";
        let mut z = Vec::new();
        z.extend_from_slice(b"PK\x03\x04");
        z.extend_from_slice(&20u16.to_le_bytes()); // version
        z.extend_from_slice(&0u16.to_le_bytes()); // flags
        z.extend_from_slice(&0u16.to_le_bytes()); // stored
        z.extend_from_slice(&0u32.to_le_bytes()); // mod time/date
        z.extend_from_slice(&0u32.to_le_bytes()); // crc
        z.extend_from_slice(&(npy.len() as u32).to_le_bytes());
        z.extend_from_slice(&(npy.len() as u32).to_le_bytes());
        z.extend_from_slice(&(name.len() as u16).to_le_bytes());
        z.extend_from_slice(&0u16.to_le_bytes());
        z.extend_from_slice(name);
        z.extend_from_slice(&npy);

        let mut f = NamedTempFile::new().unwrap();
        f.write_all(&z).unwrap();
        let meta = inspect_npz_metadata(f.path()).unwrap();
        assert_eq!(meta.len(), 1);
        assert_eq!(meta[0].name, "linear_w.npy");
        assert_eq!(meta[0].descr.as_deref(), Some("<f4"));
        assert_eq!(meta[0].shape.as_deref(), Some(&[8][..]));
    }
}
