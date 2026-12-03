//! Bounded, DoS-safe binary GGUF v2/v3 header, KV metadata, and tensor table reader.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::{ArgusError, Result};

const MAX_KV_ENTRIES: u64 = 1_000_000;
const MAX_TENSORS: u64 = 1_000_000;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_LEN: u64 = 10_000_000;
const MAX_INTERESTING_ARRAY_LEN: usize = 512;
const MAX_TENSOR_DIMS: u32 = 16;
const MAX_NESTED_ARRAY_DEPTH: u8 = 4;

const SCALAR_SUFFIXES: &[&str] = &[
    ".block_count",
    ".embedding_length",
    ".context_length",
    ".vocab_size",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".attention.key_length_swa",
    ".attention.value_length_swa",
    ".attention.sliding_window",
    ".attention.causal",
    ".full_attention_interval",
    ".pooling_type",
    ".nextn_predict_layers",
    ".expert_count",
    ".expert_used_count",
    ".loop.start",
    ".loop.end",
    ".loop.count",
    ".ssm.conv_kernel",
    ".ssm.inner_size",
    ".ssm.state_size",
    ".ssm.time_step_rank",
    ".ssm.group_count",
    ".wkv.head_size",
    ".token_shift_count",
    ".shortconv.l_cache",
    "clip.has_vision_encoder",
    "clip.vision.projection_dim",
];

const ARRAY_SUFFIXES: &[&str] = &[
    ".attention.head_count_kv",
    ".attention.sliding_window_pattern",
];

const STRING_KEYS: &[&str] = &[
    "general.architecture",
    "general.type",
    "adapter.type",
    "general.name",
    "general.basename",
    "general.base_model.0.name",
    "general.base_model.0.repo_url",
    "clip.projector_type",
];

#[derive(Debug)]
pub(crate) enum MetaVal {
    Str(String),
    Int(i64),
    IntArray(Vec<i64>),
}

pub(crate) struct ParsedGgufHeader {
    pub file_len: u64,
    pub data_start: u64,
    pub meta: BTreeMap<String, MetaVal>,
    pub tensors: Vec<(u64, String, u32)>,
    pub tensor_shapes: Option<BTreeMap<String, Vec<u64>>>,
}

fn scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn is_int_type(vtype: u32) -> bool {
    matches!(vtype, 0 | 1 | 2 | 3 | 4 | 5 | 7 | 10 | 11)
}

struct BoundedReader {
    inner: BufReader<File>,
    file_len: u64,
}

impl BoundedReader {
    fn new(file: File, file_len: u64) -> Self {
        Self {
            inner: BufReader::with_capacity(64 * 1024, file),
            file_len,
        }
    }

    fn pos(&mut self) -> Result<u64> {
        Ok(self.inner.stream_position()?)
    }

    fn ensure_remaining(&mut self, need: u64) -> Result<()> {
        let cur = self.pos()?;
        let end = cur
            .checked_add(need)
            .ok_or_else(|| ArgusError::InvalidGguf("offset overflow".into()))?;
        if end > self.file_len {
            return Err(ArgusError::InvalidGguf(format!(
                "unexpected EOF: need {need} bytes at {cur}, file size {}",
                self.file_len
            )));
        }
        Ok(())
    }

    fn read_exact_bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.ensure_remaining(N as u64)?;
        let mut buf = [0u8; N];
        self.inner.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn skip_bytes(&mut self, n: u64) -> Result<()> {
        self.ensure_remaining(n)?;
        let off = i64::try_from(n)
            .map_err(|_| ArgusError::InvalidGguf("skip offset exceeds i64".into()))?;
        self.inner.seek(SeekFrom::Current(off))?;
        Ok(())
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact_bytes::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact_bytes::<8>()?))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()?;
        if len > MAX_STRING_BYTES {
            return Err(ArgusError::InvalidGguf(format!(
                "string length {len} exceeds cap {MAX_STRING_BYTES}"
            )));
        }
        self.ensure_remaining(len)?;
        let mut buf = vec![0u8; len as usize];
        self.inner.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn skip_string(&mut self) -> Result<()> {
        let len = self.read_u64()?;
        if len > MAX_STRING_BYTES {
            return Err(ArgusError::InvalidGguf(format!(
                "string length {len} exceeds cap {MAX_STRING_BYTES}"
            )));
        }
        self.skip_bytes(len)
    }

    fn read_int_scalar(&mut self, vtype: u32) -> Result<i64> {
        let v = match vtype {
            0 => i64::from(self.read_exact_bytes::<1>()?[0]),
            1 => i64::from(self.read_exact_bytes::<1>()?[0] as i8),
            2 => i64::from(u16::from_le_bytes(self.read_exact_bytes::<2>()?)),
            3 => i64::from(i16::from_le_bytes(self.read_exact_bytes::<2>()?)),
            4 => i64::from(u32::from_le_bytes(self.read_exact_bytes::<4>()?)),
            5 => i64::from(i32::from_le_bytes(self.read_exact_bytes::<4>()?)),
            7 => i64::from(self.read_exact_bytes::<1>()?[0] != 0),
            10 => {
                let raw = u64::from_le_bytes(self.read_exact_bytes::<8>()?);
                i64::try_from(raw).unwrap_or(i64::MAX)
            }
            11 => i64::from_le_bytes(self.read_exact_bytes::<8>()?),
            other => {
                return Err(ArgusError::InvalidGguf(format!(
                    "expected integer GGUF type, got {other}"
                )))
            }
        };
        Ok(v)
    }

    fn skip_value(&mut self, vtype: u32, depth: u8) -> Result<()> {
        if let Some(sz) = scalar_size(vtype) {
            self.skip_bytes(sz)
        } else if vtype == 8 {
            self.skip_string()
        } else if vtype == 9 {
            if depth >= MAX_NESTED_ARRAY_DEPTH {
                return Err(ArgusError::InvalidGguf(
                    "nested GGUF array depth exceeded".into(),
                ));
            }
            let et = self.read_u32()?;
            let cnt = self.read_u64()?;
            if cnt > MAX_ARRAY_LEN {
                return Err(ArgusError::InvalidGguf(format!(
                    "array length {cnt} exceeds cap {MAX_ARRAY_LEN}"
                )));
            }
            if let Some(esz) = scalar_size(et) {
                let total = esz
                    .checked_mul(cnt)
                    .ok_or_else(|| ArgusError::InvalidGguf("array byte size overflow".into()))?;
                self.skip_bytes(total)
            } else {
                for _ in 0..cnt {
                    self.skip_value(et, depth + 1)?;
                }
                Ok(())
            }
        } else {
            Err(ArgusError::InvalidGguf(format!(
                "unknown GGUF metadata value type {vtype}"
            )))
        }
    }
}

pub(crate) fn parse_gguf_header(
    path: &Path,
    include_tensor_shapes: bool,
) -> Result<ParsedGgufHeader> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < 24 {
        return Err(ArgusError::InvalidGguf(format!(
            "file too small ({file_len} bytes)"
        )));
    }
    let mut r = BoundedReader::new(file, file_len);
    let magic = r.read_exact_bytes::<4>()?;
    if &magic != b"GGUF" {
        return Err(ArgusError::InvalidGguf(
            "invalid magic (expected GGUF)".into(),
        ));
    }
    let version = r.read_u32()?;
    if version != 2 && version != 3 {
        return Err(ArgusError::InvalidGguf(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let n_tensors = r.read_u64()?;
    let n_kv = r.read_u64()?;
    if n_kv > MAX_KV_ENTRIES {
        return Err(ArgusError::InvalidGguf(format!(
            "n_kv {n_kv} exceeds cap {MAX_KV_ENTRIES}"
        )));
    }
    if n_tensors > MAX_TENSORS {
        return Err(ArgusError::InvalidGguf(format!(
            "n_tensors {n_tensors} exceeds cap {MAX_TENSORS}"
        )));
    }

    let mut meta: BTreeMap<String, MetaVal> = BTreeMap::new();
    for _ in 0..n_kv {
        let key = r.read_string()?;
        let vt = r.read_u32()?;
        if vt == 8 && STRING_KEYS.contains(&key.as_str()) {
            let val = r.read_string()?;
            meta.insert(key, MetaVal::Str(val));
        } else if is_int_type(vt) && SCALAR_SUFFIXES.iter().any(|s| key.ends_with(s)) {
            let val = r.read_int_scalar(vt)?;
            meta.insert(key, MetaVal::Int(val));
        } else if vt == 9 && ARRAY_SUFFIXES.iter().any(|s| key.ends_with(s)) {
            let et = r.read_u32()?;
            let cnt = r.read_u64()?;
            if cnt > MAX_ARRAY_LEN {
                return Err(ArgusError::InvalidGguf(format!(
                    "array length {cnt} exceeds cap {MAX_ARRAY_LEN}"
                )));
            }
            if is_int_type(et) && cnt <= MAX_INTERESTING_ARRAY_LEN as u64 {
                let mut arr = Vec::with_capacity(cnt as usize);
                for _ in 0..cnt {
                    arr.push(r.read_int_scalar(et)?);
                }
                meta.insert(key, MetaVal::IntArray(arr));
            } else if let Some(esz) = scalar_size(et) {
                let total = esz
                    .checked_mul(cnt)
                    .ok_or_else(|| ArgusError::InvalidGguf("array byte size overflow".into()))?;
                r.skip_bytes(total)?;
            } else {
                for _ in 0..cnt {
                    r.skip_value(et, 1)?;
                }
            }
        } else {
            r.skip_value(vt, 0)?;
        }
    }

    let mut tensors: Vec<(u64, String, u32)> = Vec::with_capacity(n_tensors.min(65536) as usize);
    let mut tensor_shapes: Option<BTreeMap<String, Vec<u64>>> =
        include_tensor_shapes.then(BTreeMap::new);

    for _ in 0..n_tensors {
        let tname = r.read_string()?;
        let nd = r.read_u32()?;
        if nd > MAX_TENSOR_DIMS {
            return Err(ArgusError::InvalidGguf(format!(
                "tensor {tname:?} has {nd} dims (max {MAX_TENSOR_DIMS})"
            )));
        }
        if let Some(shapes) = tensor_shapes.as_mut() {
            let mut dims = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                dims.push(r.read_u64()?);
            }
            shapes.insert(tname.clone(), dims);
        } else {
            let skip = u64::from(nd)
                .checked_mul(8)
                .ok_or_else(|| ArgusError::InvalidGguf("dim byte skip overflow".into()))?;
            r.skip_bytes(skip)?;
        }
        let ttype = r.read_u32()?;
        let off = r.read_u64()?;
        tensors.push((off, tname, ttype));
    }

    let header_end = r.pos()?;
    let data_start = header_end
        .checked_add(31)
        .ok_or_else(|| ArgusError::InvalidGguf("data_start overflow".into()))?
        & !31u64;

    Ok(ParsedGgufHeader {
        file_len,
        data_start,
        meta,
        tensors,
        tensor_shapes,
    })
}
