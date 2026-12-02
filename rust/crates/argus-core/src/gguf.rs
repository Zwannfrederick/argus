use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{ArgusError, Result};

pub const NEXT_GEN_ARCHITECTURES: &[&str] = &["inkling2", "inkling2_loop"];

/// Upper bounds protecting against malicious/corrupt GGUF headers (OOM / integer overflow / DoS).
const MAX_KV_ENTRIES: u64 = 1_000_000;
const MAX_TENSORS: u64 = 1_000_000;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_LEN: u64 = 10_000_000;
const MAX_INTERESTING_ARRAY_LEN: usize = 512;
const MAX_TENSOR_DIMS: u32 = 16;
const MAX_NESTED_ARRAY_DEPTH: u8 = 4;

const SCALAR_SUFFIXES: &[&str] = &[
    ".block_count",
    ".attention.key_length",
    ".attention.value_length",
    ".attention.key_length_swa",
    ".attention.value_length_swa",
    ".attention.head_count_kv",
    ".attention.sliding_window",
    ".full_attention_interval",
    ".expert_count",
    ".expert_used_count",
    ".loop.start",
    ".loop.end",
    ".loop.count",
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
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GgufLayout {
    pub architecture: String,
    pub is_lora: bool,
    pub block_count: usize,
    pub has_mtp: bool,
    pub has_output_weight: bool,
    pub moe_q4_0: bool,
    pub moe_weight_types: Vec<u32>,
    #[serde(default)]
    pub moe_repack_bytes_ratio: f64,
    pub moe_total_mib: f64,
    pub non_moe_mib: f64,
    pub gpu_non_moe_mib: f64,
    pub moe_layers_mib: Vec<f64>,
    pub p3_arena_mib: f64,
    pub kv_elems_per_token: u64,
    pub swa_kv_elems_fixed: u64,
    pub sliding_window: u64,
    pub loop_start: i64,
    pub loop_end: i64,
    pub loop_count: u64,
    pub layer_exec_weights: Vec<u64>,
    pub expert_count: u64,
    pub expert_used_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub general_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub general_basename: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_repo_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_shapes: Option<BTreeMap<String, Vec<u64>>>,
}

impl GgufLayout {
    pub fn is_next_gen(&self) -> bool {
        NEXT_GEN_ARCHITECTURES.contains(&self.architecture.as_str())
    }

    /// True when MoE weight tensors benefit from CPU_REPACK (`Q4_0` or `Q4_K` covering >=80%
    /// of MoE weight bytes) and contain no other quant types that ggml's `CPU_REPACK` buffer
    /// would repack without a P3 streaming un-repacker on this host ISA.
    pub fn moe_repack_supported(&self, is_neon_only: bool) -> bool {
        if self.moe_q4_0 {
            return true;
        }
        let has_q4k_or_q40 = self.moe_weight_types.iter().any(|&t| t == 2 || t == 12);
        if !has_q4k_or_q40 || self.moe_repack_bytes_ratio < 0.80 {
            return false;
        }
        // On x86-64 (AVX2/AVX-512), ggml CPU_REPACK also repacks Q2_K(10), IQ4_NL(20), MXFP4(39).
        // On ARM NEON-only, it additionally repacks Q8_0(8), Q5_K(13), Q6_K(14), Q1_0(41).
        let has_unsupported_repack = self
            .moe_weight_types
            .iter()
            .any(|&t| matches!(t, 10 | 20 | 39) || (is_neon_only && matches!(t, 8 | 13 | 14 | 41)));
        !has_unsupported_repack
    }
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

#[derive(Debug)]
enum MetaVal {
    Str(String),
    Int(i64),
    IntArray(Vec<i64>),
}

/// Inspect a GGUF v2/v3 header and compute per-layer MoE / non-MoE / KV / loop layout.
pub fn inspect_gguf_layout(path: &Path, include_tensor_shapes: bool) -> Result<GgufLayout> {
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

    let get_str = |k: &str| -> Option<String> {
        match meta.get(k) {
            Some(MetaVal::Str(s)) => Some(s.clone()),
            _ => None,
        }
    };
    let get_int = |k: &str, default: i64| -> i64 {
        match meta.get(k) {
            Some(MetaVal::Int(v)) => *v,
            _ => default,
        }
    };

    let arch = get_str("general.architecture").unwrap_or_default();
    let block_count = get_int(&format!("{arch}.block_count"), 0).max(0) as usize;

    tensors.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let has_mtp = tensors.iter().any(|(_, name, _)| name.contains(".nextn."));
    let has_output_weight = tensors.iter().any(|(_, name, _)| name == "output.weight");

    let mut non_moe_bytes: u64 = 0;
    let mut embd_bytes: u64 = 0;
    let mut moe_by_layer: BTreeMap<usize, u64> = BTreeMap::new();
    let mut moe_weight_types: BTreeSet<u32> = BTreeSet::new();
    let mut moe_weight_bytes_total: u64 = 0;
    let mut moe_weight_bytes_repackable: u64 = 0;
    let tail_limit = file_len.saturating_sub(data_start);

    for (idx, (off, name, ttype)) in tensors.iter().enumerate() {
        let nxt = if idx + 1 < tensors.len() {
            tensors[idx + 1].0
        } else {
            (*off).max(tail_limit)
        };
        let sz = nxt.saturating_sub(*off);
        if name.contains(".nextn.")
            || (block_count > 0 && name.starts_with(&format!("blk.{block_count}.")))
        {
            continue;
        }
        if name.contains("_exps.") && name.starts_with("blk.") {
            if let Some(il_str) = name.split('.').nth(1) {
                if let Ok(il) = il_str.parse::<usize>() {
                    if block_count == 0 || il < block_count {
                        let entry = moe_by_layer.entry(il).or_insert(0);
                        *entry = entry.saturating_add(sz);
                        if name.ends_with(".weight") {
                            moe_weight_types.insert(*ttype);
                            moe_weight_bytes_total = moe_weight_bytes_total.saturating_add(sz);
                            if *ttype == 2 || *ttype == 12 {
                                moe_weight_bytes_repackable =
                                    moe_weight_bytes_repackable.saturating_add(sz);
                            }
                        }
                    }
                }
            }
        } else {
            non_moe_bytes = non_moe_bytes.saturating_add(sz);
            if name.starts_with("token_embd.") {
                embd_bytes = embd_bytes.saturating_add(sz);
            }
        }
    }

    let gpu_non_moe_bytes = if has_output_weight && non_moe_bytes > embd_bytes {
        non_moe_bytes - embd_bytes
    } else {
        non_moe_bytes
    };

    let mut n_moe_layers = if block_count > 0 {
        block_count
    } else {
        moe_by_layer.keys().next_back().map(|k| k + 1).unwrap_or(0)
    };
    if has_mtp
        && !moe_by_layer.is_empty()
        && n_moe_layers > 1
        && *moe_by_layer.get(&(n_moe_layers - 1)).unwrap_or(&0) == 0
    {
        n_moe_layers -= 1;
    }

    let moe_layers_mib: Vec<f64> = if moe_by_layer.is_empty() {
        Vec::new()
    } else {
        (0..n_moe_layers)
            .map(|i| (*moe_by_layer.get(&i).unwrap_or(&0) as f64) / 1_048_576.0)
            .collect()
    };

    let loop_start_raw = get_int(&format!("{arch}.loop.start"), -1);
    let loop_end_raw = get_int(&format!("{arch}.loop.end"), -1);
    let loop_count_raw = get_int(&format!("{arch}.loop.count"), 1).max(1) as u64;
    let has_loop = loop_count_raw > 1
        && loop_start_raw >= 0
        && loop_start_raw < loop_end_raw
        && (loop_end_raw as usize) <= n_moe_layers;

    let layer_exec_weights: Vec<u64> = (0..n_moe_layers)
        .map(|il| {
            if has_loop && (il as i64) >= loop_start_raw && (il as i64) < loop_end_raw {
                loop_count_raw
            } else {
                1
            }
        })
        .collect();

    let fa_interval = get_int(&format!("{arch}.full_attention_interval"), 0).max(0) as usize;
    let swa_window = get_int(&format!("{arch}.attention.sliding_window"), 0).max(0) as u64;
    let swa_pattern = match meta.get(&format!("{arch}.attention.sliding_window_pattern")) {
        Some(MetaVal::IntArray(v)) => Some(v.as_slice()),
        _ => None,
    };
    let head_kv_key = format!("{arch}.attention.head_count_kv");
    let head_kv = |il: usize| -> u64 {
        match meta.get(&head_kv_key) {
            Some(MetaVal::IntArray(arr)) => arr
                .get(il)
                .or_else(|| arr.first())
                .copied()
                .unwrap_or(2)
                .max(0) as u64,
            Some(MetaVal::Int(v)) => (*v).max(0) as u64,
            _ => 2,
        }
    };
    let k_len = get_int(&format!("{arch}.attention.key_length"), 256).max(0) as u64;
    let v_len = get_int(&format!("{arch}.attention.value_length"), k_len as i64).max(0) as u64;
    let k_len_swa =
        get_int(&format!("{arch}.attention.key_length_swa"), k_len as i64).max(0) as u64;
    let v_len_swa =
        get_int(&format!("{arch}.attention.value_length_swa"), v_len as i64).max(0) as u64;

    let mut kv_elems_per_token: u64 = 0;
    let mut swa_kv_elems_fixed: u64 = 0;
    if n_moe_layers > 0 {
        for (il, &mult) in layer_exec_weights.iter().enumerate() {
            let h_kv = head_kv(il);
            if let Some(pat) = swa_pattern {
                if il < pat.len() {
                    if pat[il] != 0 && swa_window > 0 {
                        swa_kv_elems_fixed = swa_kv_elems_fixed.saturating_add(
                            mult.saturating_mul(swa_window)
                                .saturating_mul(h_kv)
                                .saturating_mul(k_len_swa.saturating_add(v_len_swa)),
                        );
                    } else {
                        kv_elems_per_token = kv_elems_per_token.saturating_add(
                            mult.saturating_mul(h_kv)
                                .saturating_mul(k_len.saturating_add(v_len)),
                        );
                    }
                    continue;
                }
            }
            if swa_window > 0 && fa_interval > 0 {
                if (il + 1) % fa_interval == 0 {
                    kv_elems_per_token = kv_elems_per_token.saturating_add(
                        mult.saturating_mul(h_kv)
                            .saturating_mul(k_len.saturating_add(v_len)),
                    );
                } else {
                    swa_kv_elems_fixed = swa_kv_elems_fixed.saturating_add(
                        mult.saturating_mul(swa_window)
                            .saturating_mul(h_kv)
                            .saturating_mul(k_len_swa.saturating_add(v_len_swa)),
                    );
                }
            } else if swa_window > 0 {
                swa_kv_elems_fixed = swa_kv_elems_fixed.saturating_add(
                    mult.saturating_mul(swa_window)
                        .saturating_mul(h_kv)
                        .saturating_mul(k_len_swa.saturating_add(v_len_swa)),
                );
            } else if fa_interval > 0 {
                if (il + 1) % fa_interval == 0 {
                    kv_elems_per_token = kv_elems_per_token.saturating_add(
                        mult.saturating_mul(h_kv)
                            .saturating_mul(k_len.saturating_add(v_len)),
                    );
                }
            } else {
                kv_elems_per_token = kv_elems_per_token.saturating_add(
                    mult.saturating_mul(h_kv)
                        .saturating_mul(k_len.saturating_add(v_len)),
                );
            }
        }
    } else {
        kv_elems_per_token = head_kv(0).saturating_mul(k_len.saturating_add(v_len));
    }

    let is_lora = (get_str("general.type").as_deref() == Some("adapter")
        && get_str("adapter.type").as_deref() == Some("lora"))
        || tensors
            .iter()
            .any(|(_, name, _)| name.ends_with(".lora_a") || name.ends_with(".lora_b"));

    let moe_weight_types_vec: Vec<u32> = moe_weight_types.iter().copied().collect();
    let moe_q4_0 = moe_weight_types.len() == 1 && moe_weight_types.contains(&2);
    let moe_repack_bytes_ratio = if moe_weight_bytes_total > 0 {
        (moe_weight_bytes_repackable as f64) / (moe_weight_bytes_total as f64)
    } else {
        0.0
    };
    let moe_total_mib: f64 = moe_layers_mib.iter().sum();
    let p3_arena_mib = moe_layers_mib.iter().copied().fold(0.0_f64, f64::max);

    Ok(GgufLayout {
        architecture: arch,
        is_lora,
        block_count: n_moe_layers,
        has_mtp,
        has_output_weight,
        moe_q4_0,
        moe_weight_types: moe_weight_types_vec,
        moe_repack_bytes_ratio,
        moe_total_mib,
        non_moe_mib: (non_moe_bytes as f64) / 1_048_576.0,
        gpu_non_moe_mib: (gpu_non_moe_bytes as f64) / 1_048_576.0,
        moe_layers_mib,
        p3_arena_mib,
        kv_elems_per_token,
        swa_kv_elems_fixed,
        sliding_window: swa_window,
        loop_start: if has_loop { loop_start_raw } else { -1 },
        loop_end: if has_loop { loop_end_raw } else { -1 },
        loop_count: if has_loop { loop_count_raw } else { 1 },
        layer_exec_weights,
        expert_count: get_int(
            &format!(
                "{}.expert_count",
                get_str("general.architecture").unwrap_or_default()
            ),
            0,
        )
        .max(0) as u64,
        expert_used_count: get_int(
            &format!(
                "{}.expert_used_count",
                get_str("general.architecture").unwrap_or_default()
            ),
            0,
        )
        .max(0) as u64,
        general_name: get_str("general.name"),
        general_basename: get_str("general.basename"),
        base_model_name: get_str("general.base_model.0.name"),
        base_model_repo_url: get_str("general.base_model.0.repo_url"),
        tensor_shapes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn rejects_corrupt_and_adversarial_gguf_headers() {
        // Truncated file
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(b"GGUF\x03\x00\x00\x00").unwrap();
        assert!(inspect_gguf_layout(f.path(), false).is_err());

        // Wrong magic
        let mut f2 = NamedTempFile::new().unwrap();
        f2.write_all(&[0u8; 64]).unwrap();
        assert!(inspect_gguf_layout(f2.path(), false).is_err());

        // Huge n_kv (allocation bomb)
        let mut f3 = NamedTempFile::new().unwrap();
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        hdr.extend_from_slice(&u64::MAX.to_le_bytes());
        f3.write_all(&hdr).unwrap();
        assert!(inspect_gguf_layout(f3.path(), false).is_err());

        // Huge string length (OOM bomb)
        let mut f4 = NamedTempFile::new().unwrap();
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&(u64::MAX - 4).to_le_bytes());
        f4.write_all(&buf).unwrap();
        assert!(inspect_gguf_layout(f4.path(), false).is_err());

        // Huge tensor ndims
        let mut f5 = NamedTempFile::new().unwrap();
        let mut buf5 = Vec::new();
        buf5.extend_from_slice(b"GGUF");
        buf5.extend_from_slice(&3u32.to_le_bytes());
        buf5.extend_from_slice(&1u64.to_le_bytes());
        buf5.extend_from_slice(&0u64.to_le_bytes());
        buf5.extend_from_slice(&1u64.to_le_bytes());
        buf5.push(b'a');
        buf5.extend_from_slice(&999u32.to_le_bytes());
        f5.write_all(&buf5).unwrap();
        assert!(inspect_gguf_layout(f5.path(), false).is_err());
    }
}
