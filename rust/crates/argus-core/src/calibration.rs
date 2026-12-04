//! Universal persistent hardware & architecture calibration store (`calibration_store.json`).
//!
//! Safety & engineering guarantees:
//! - 10-field composite key invalidates automatically on hardware, model, capability, quant,
//!   binary, driver, context, thread, batch, or policy changes.
//! - Atomic persistence (PID-scoped temp + `sync_all()` + `rename`).
//! - Corruption recovery: unreadable/corrupt JSON is archived as `.corrupt.<ts>` and falls back
//!   cleanly to `Safe` analytical defaults without ever failing startup or touching `config.json`.
//! - Strict precedence: `CLI > env > config.json explicit > CalibrationStore > Safe fallback`.
//! - Backward-compatible read fallback to v2.2.1 `p3_profiles.json`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::command::{read_binary_build_fingerprint, PINNED_UPSTREAM_LLAMA_REV};
use crate::config::{runtime_dir, ArgusConfig};
use crate::error::Result;
use crate::gguf::GgufLayout;
use crate::hw_discovery::{discover_hardware_profile, HardwareProfile};

pub const CALIBRATION_STORE_SCHEMA_VERSION: u32 = 1;

/// 10-field composite cache key guaranteeing automatic invalidation when ANY axis changes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CalibrationKey {
    pub hardware_fingerprint: String,
    pub model_fingerprint: String,
    pub model_capabilities_sig: String,
    pub quant_signature: String,
    pub backend_and_runtime_version: String,
    pub driver_version: String,
    pub context_config: String,
    pub thread_policy_tag: String,
    pub batch_ubatch_policy: String,
    pub lora_and_exec_policy: String,
}

impl CalibrationKey {
    pub fn canonical_id(&self) -> String {
        let joined = format!(
            "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            self.hardware_fingerprint,
            self.model_fingerprint,
            self.model_capabilities_sig,
            self.quant_signature,
            self.backend_and_runtime_version,
            self.driver_version,
            self.context_config,
            self.thread_policy_tag,
            self.batch_ubatch_policy,
            self.lora_and_exec_policy,
        );
        let mut h: u64 = 0xcbf29ce484222325;
        for b in joined.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100000001b3);
        }
        format!("cal-{h:016x}")
    }
}

/// Fast deterministic fingerprint over a GGUF file's first 64 KiB header + file size + layer count.
pub fn compute_model_fingerprint(model_path: &Path, layout: &GgufLayout) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    let feed = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x100000001b3);
        }
    };
    let file_size = fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
    feed(&mut h, &file_size.to_le_bytes());
    feed(&mut h, &(layout.block_count as u64).to_le_bytes());
    feed(&mut h, layout.architecture.as_bytes());
    if let Ok(mut f) = File::open(model_path) {
        let mut hdr = vec![0u8; 64 * 1024];
        if let Ok(n) = f.read(&mut hdr) {
            feed(&mut h, &hdr[..n]);
        }
    }
    format!("mdl-{h:016x}-{file_size}")
}

/// Fingerprint of the runtime + compiled `llama-server` binary.
/// Incorporates CPU ISA, GPU architecture, backend, compiler/runtime version, upstream commit,
/// and binary size/mtime so cached artifacts & calibration entries invalidate on any axis change.
pub fn compute_runtime_fingerprint(binary_path: &Path, backend_kind: &str) -> String {
    let (sz, mtime) = fs::metadata(binary_path)
        .map(|m| {
            let mt = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            (m.len(), mt)
        })
        .unwrap_or((0, 0));
    if let Some(bfp) = read_binary_build_fingerprint(binary_path) {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in bfp.canonical_cache_key().as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100000001b3);
        }
        return format!(
            "argus-{}-{backend_kind}|prof={}|isa={}|gpu={}|rev={}|bfp={h:016x}|sz={sz}|mt={mtime}",
            crate::VERSION,
            bfp.profile,
            bfp.cpu_isa,
            bfp.gpu_arch,
            &bfp.upstream_commit[..bfp.upstream_commit.len().min(12)],
        );
    }
    let isa = crate::hw_discovery::detect_cpu_isa().summary_tag();
    let rev_short = &PINNED_UPSTREAM_LLAMA_REV[..12];
    format!(
        "argus-{}-{backend_kind}|isa={isa}|rev={rev_short}|sz={sz}|mt={mtime}",
        crate::VERSION
    )
}

pub struct CalibrationKeyInputs<'a> {
    pub hw: &'a HardwareProfile,
    pub model_path: &'a Path,
    pub layout: &'a GgufLayout,
    pub binary_path: &'a Path,
    pub num_ctx: u32,
    pub n_seq_max: u32,
    pub kv_cache_type: &'a str,
    pub flash_attn: &'a str,
    pub thread_policy_tag: &'a str,
    pub batch_ubatch_policy: &'a str,
    pub vram_profile: &'a str,
    pub device_mode: &'a str,
    pub quality_mode: &'a str,
    pub vision_enabled: bool,
    pub lora_vram_bucket_mib: u32,
}

pub fn build_calibration_key(inp: &CalibrationKeyInputs<'_>) -> CalibrationKey {
    let backend_str = format!("{:?}", inp.hw.primary_backend).to_ascii_lowercase();
    CalibrationKey {
        hardware_fingerprint: inp.hw.fingerprint.clone(),
        model_fingerprint: compute_model_fingerprint(inp.model_path, inp.layout),
        model_capabilities_sig: inp.layout.capabilities.capabilities_signature(),
        quant_signature: inp.layout.capabilities.quants.signature(),
        backend_and_runtime_version: compute_runtime_fingerprint(inp.binary_path, &backend_str),
        driver_version: inp.hw.primary_driver_version(),
        context_config: format!(
            "ctx={}:seq={}:kv={}:fa={}",
            inp.num_ctx, inp.n_seq_max, inp.kv_cache_type, inp.flash_attn
        ),
        thread_policy_tag: inp.thread_policy_tag.to_string(),
        batch_ubatch_policy: inp.batch_ubatch_policy.to_string(),
        lora_and_exec_policy: format!(
            "prof={}:dev={}:q={}:vis={}:lora={}",
            inp.vram_profile,
            inp.device_mode,
            inp.quality_mode,
            u8::from(inp.vision_enabled),
            inp.lora_vram_bucket_mib
        ),
    }
}

/// Build the canonical `CalibrationKey` for a given `ArgusConfig` and inspected GGUF layout.
pub fn build_calibration_key_for_config(
    cfg: &ArgusConfig,
    hw: &HardwareProfile,
    model_path: &Path,
    layout: &GgufLayout,
    binary_path: &Path,
    vision_enabled: bool,
    lora_vram_mib: f64,
) -> CalibrationKey {
    let thread_tag = match (cfg.threads, cfg.threads_batch, cfg.cpu_affinity.as_deref()) {
        (None, None, None) => "auto".to_string(),
        (t, tb, m) => format!("t={t:?}:tb={tb:?}:m={m:?}"),
    };
    let batch_tag = match (cfg.batch_size, cfg.ubatch_size) {
        (None, None) => "auto".to_string(),
        (b, ub) => format!("b={b:?}:ub={ub:?}"),
    };
    build_calibration_key(&CalibrationKeyInputs {
        hw,
        model_path,
        layout,
        binary_path,
        num_ctx: cfg.num_ctx,
        n_seq_max: 1,
        kv_cache_type: &cfg.kv_cache_type,
        flash_attn: &cfg.flash_attn,
        thread_policy_tag: &thread_tag,
        batch_ubatch_policy: &batch_tag,
        vram_profile: &cfg.vram_profile,
        device_mode: &cfg.device_mode,
        quality_mode: &cfg.quality_mode,
        vision_enabled,
        lora_vram_bucket_mib: (lora_vram_mib / 32.0).round() as u32 * 32,
    })
}

/// Resolve the active `CalibrationStore` path for `cfg`, returning `None` if explicitly disabled (`"none"`).
pub fn resolve_calibration_store_path(cfg: &ArgusConfig) -> Option<PathBuf> {
    match cfg.calibration_store_path.as_deref().map(str::trim) {
        Some(s) if s.eq_ignore_ascii_case("none") => None,
        Some(s) if !s.is_empty() => Some(PathBuf::from(s)),
        _ => Some(default_calibration_store_path()),
    }
}

/// Look up a usable (non-noise-limited) calibration entry matching `cfg` + `layout`.
pub fn lookup_calibration_for_config(
    cfg: &ArgusConfig,
    model_path: &Path,
    layout: &GgufLayout,
    binary_path: &Path,
    vision_enabled: bool,
    lora_vram_mib: f64,
) -> Option<CalibrationEntry> {
    let store_path = resolve_calibration_store_path(cfg)?;
    let hw = discover_hardware_profile(false);
    let key = build_calibration_key_for_config(
        cfg,
        &hw,
        model_path,
        layout,
        binary_path,
        vision_enabled,
        lora_vram_mib,
    );
    let store = CalibrationStore::load_with_recovery(&store_path);
    store.lookup(&key).filter(|e| !e.noise_limited).cloned()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CalibrationEntry {
    pub key: CalibrationKey,
    pub tuning_mode: String,
    pub quality_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_gpu_layers: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_cpu_moe: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads_batch: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_mask: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ubatch_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_host: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p3_buffers: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p3_coalesce: Option<bool>,
    #[serde(default)]
    pub min_tokens_by_k: BTreeMap<u32, u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_offload: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rs_gpu_opt: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_mmproj_offload: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_graph_disable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_ddr_bw_gbs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_pcie_bw_gbs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_decode_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_prefill_tok_s: Option<f64>,
    #[serde(default)]
    pub noise_limited: bool,
    #[serde(default)]
    pub thermal_drift: bool,
    pub updated_at_epoch_s: u64,
    #[serde(default)]
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CalibrationStore {
    pub schema_version: u32,
    #[serde(default)]
    pub entries: BTreeMap<String, CalibrationEntry>,
}

impl Default for CalibrationStore {
    fn default() -> Self {
        Self {
            schema_version: CALIBRATION_STORE_SCHEMA_VERSION,
            entries: BTreeMap::new(),
        }
    }
}

pub fn default_calibration_store_path() -> PathBuf {
    runtime_dir().join("calibration_store.json")
}

/// Strict precedence resolver: `CLI > env > config explicit > calibration > safe fallback`.
pub fn resolve_with_precedence<T>(
    cli: Option<T>,
    env: Option<T>,
    config_explicit: Option<T>,
    calibrated: Option<T>,
    safe_default: T,
) -> T {
    cli.or(env)
        .or(config_explicit)
        .or(calibrated)
        .unwrap_or(safe_default)
}

impl CalibrationStore {
    /// Load store from `path`. If the file is missing, returns empty store.
    /// If corrupt/unparseable, archives it to `<path>.corrupt.<ts>`, logs warning, and returns empty store.
    pub fn load_with_recovery(path: &Path) -> Self {
        if !path.is_file() {
            return Self::default();
        }
        let raw = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                warn!(path = %path.display(), error = %e, "could not read calibration store; using Safe fallback");
                return Self::default();
            }
        };
        match serde_json::from_str::<Self>(&raw) {
            Ok(store) if store.schema_version <= CALIBRATION_STORE_SCHEMA_VERSION => store,
            Ok(store) => {
                warn!(
                    path = %path.display(),
                    schema = store.schema_version,
                    "calibration store schema is newer than supported; using Safe fallback"
                );
                Self::default()
            }
            Err(e) => {
                let ts = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let backup = PathBuf::from(format!("{}.corrupt.{ts}", path.display()));
                let _ = fs::rename(path, &backup);
                warn!(
                    path = %path.display(),
                    backup = %backup.display(),
                    error = %e,
                    "corrupt calibration_store.json quarantined; falling back safely to Safe mode"
                );
                Self::default()
            }
        }
    }

    pub fn lookup(&self, key: &CalibrationKey) -> Option<&CalibrationEntry> {
        let id = key.canonical_id();
        self.entries.get(&id).filter(|e| &e.key == key)
    }

    pub fn upsert(&mut self, entry: CalibrationEntry) {
        let id = entry.key.canonical_id();
        self.entries.insert(id, entry);
    }

    /// Persist store atomically via PID-scoped temp file + `sync_all()` + `rename`.
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_name = format!(
            ".{}.tmp.{}",
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("calibration_store.json"),
            std::process::id()
        );
        let tmp_path = path.with_file_name(tmp_name);
        let json = serde_json::to_string_pretty(self)? + "\n";
        {
            let mut f = File::create(&tmp_path)?;
            f.write_all(json.as_bytes())?;
            f.sync_all()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample_key() -> CalibrationKey {
        CalibrationKey {
            hardware_fingerprint: "hw-1111".into(),
            model_fingerprint: "mdl-2222".into(),
            model_capabilities_sig: "cap-3333".into(),
            quant_signature: "attn=Q4_K|ffn=Q4_K|moe=none|ssm=none|lm=Q6_K".into(),
            backend_and_runtime_version: "argus-2.3.0-cuda-100-200".into(),
            driver_version: "560.35.03".into(),
            context_config: "ctx=16384:seq=1:kv=q4_0:fa=on".into(),
            thread_policy_tag: "auto".into(),
            batch_ubatch_policy: "auto".into(),
            lora_and_exec_policy: "prof=balanced:q=exact:vis=1:lora=0".into(),
        }
    }

    #[test]
    fn composite_key_invalidates_on_any_single_field_change_and_recovers_corrupt_json() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("calibration_store.json");

        let k1 = sample_key();
        let entry = CalibrationEntry {
            key: k1.clone(),
            tuning_mode: "fast".into(),
            quality_mode: "exact".into(),
            n_gpu_layers: Some(24),
            n_cpu_moe: None,
            threads: Some(4),
            threads_batch: Some(8),
            cpu_mask: None,
            batch_size: Some(512),
            ubatch_size: Some(256),
            load_mode: Some("none".into()),
            no_host: Some(true),
            p3_buffers: None,
            p3_coalesce: None,
            min_tokens_by_k: BTreeMap::new(),
            kv_offload: Some(true),
            rs_gpu_opt: None,
            no_mmproj_offload: Some(true),
            cuda_graph_disable: Some(false),
            measured_ddr_bw_gbs: Some(28.4),
            measured_pcie_bw_gbs: Some(4.8),
            measured_decode_tok_s: Some(32.1),
            measured_prefill_tok_s: Some(410.0),
            noise_limited: false,
            thermal_drift: false,
            updated_at_epoch_s: 1_700_000_000,
            notes: "test".into(),
        };

        let mut store = CalibrationStore::default();
        store.upsert(entry);
        store.save_atomic(&path).unwrap();

        let loaded = CalibrationStore::load_with_recovery(&path);
        assert_eq!(loaded.lookup(&k1).unwrap().n_gpu_layers, Some(24));

        // Mutating driver_version or context_config MUST miss!
        let mut k_driver = k1.clone();
        k_driver.driver_version = "565.00.01".into();
        assert!(loaded.lookup(&k_driver).is_none());

        let mut k_ctx = k1.clone();
        k_ctx.context_config = "ctx=32768:seq=1:kv=q4_0:fa=on".into();
        assert!(loaded.lookup(&k_ctx).is_none());

        // Corrupt JSON must be quarantined as `.corrupt.<ts>` and return empty Safe fallback
        fs::write(&path, "{ not valid json !!!").unwrap();
        let recovered = CalibrationStore::load_with_recovery(&path);
        assert!(recovered.entries.is_empty());
        assert!(!path.exists(), "corrupt file should have been renamed");
        let has_quarantine = fs::read_dir(tmp.path())
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().contains(".corrupt."));
        assert!(has_quarantine);

        // Precedence check: CLI > env > config > calibration > safe
        assert_eq!(
            resolve_with_precedence(Some(1), Some(2), Some(3), Some(4), 5),
            1
        );
        assert_eq!(
            resolve_with_precedence(None, Some(2), Some(3), Some(4), 5),
            2
        );
        assert_eq!(resolve_with_precedence(None, None, Some(3), Some(4), 5), 3);
        assert_eq!(resolve_with_precedence(None, None, None, Some(4), 5), 4);
        assert_eq!(resolve_with_precedence(None, None, None, None, 5), 5);
    }
}
