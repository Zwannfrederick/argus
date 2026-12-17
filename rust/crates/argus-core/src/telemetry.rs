//! Cross-vendor hardware discovery & telemetry:
//! - NVIDIA: sysfs D3cold guard -> dynamic `libnvidia-ml.so.1` -> `nvidia-smi` fallback
//! - AMD: D3cold-safe `amdgpu` sysfs (`mem_info_vram_*`, `gpu_busy_percent`, `hwmon`)
//! - Intel / Vulkan UMA: DRM sysfs + Vulkan ICD check + `/proc/meminfo` UMA budget
//! - Clean CPU-only fallback when no usable GPU backend exists.
//!
//! Zero-FFI rule applies to the inference backend boundary (`llama-server`). Dynamic loading of
//! `libnvidia-ml.so.1` via `libloading` is the documented telemetry-only native binding exception
//! and is NEVER invoked while discovered NVIDIA GPUs are in D3cold (`suspended`).

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tracing::debug;

use crate::hw_discovery::gpu::{discover_gpus_with_paths, GpuBackendKind, GpuProfile};
use crate::hw_discovery::providers::{
    query_nvidia_smi_fallback, query_nvml_by_bus_ids, NvmlDeviceInfo,
};

const DEFAULT_PCI_DEVICES_DIR: &str = "/sys/bus/pci/devices";

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct RamMetrics {
    pub total_mib: f64,
    pub available_mib: f64,
    pub used_mib: f64,
    pub total_gib: f64,
    pub used_gib: f64,
    #[serde(default)]
    pub swap_total_mib: f64,
    #[serde(default)]
    pub swap_free_mib: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cgroup_limit_mib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cgroup_available_mib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psi_some_avg10: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psi_full_avg10: Option<f64>,
}

impl RamMetrics {
    /// Effective available host RAM honoring both `/proc/meminfo` MemAvailable and cgroup v2 ceilings.
    pub fn effective_available_mib(&self) -> f64 {
        match self.cgroup_available_mib {
            Some(cg) if cg >= 0.0 => self.available_mib.min(cg),
            _ => self.available_mib,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CpuFeatures {
    pub logical_cores: usize,
    pub physical_cores_est: usize,
    pub avx2: bool,
    pub avx512f: bool,
    pub avx512vnni: bool,
    pub neon: bool,
    pub supports_repack_q4_0: bool,
    pub model_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PciNvidiaDevice {
    pub bus_id: String,
    pub pci_class: String,
    pub runtime_status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuDeviceMetrics {
    pub index: usize,
    pub bus_id: String,
    pub name: String,
    #[serde(default)]
    pub backend: GpuBackendKind,
    #[serde(default)]
    pub supported_backends: Vec<GpuBackendKind>,
    #[serde(default)]
    pub is_unified_memory: bool,
    pub runtime_status: String,
    pub used_mib: f64,
    pub free_mib: f64,
    pub total_mib: f64,
    pub utilization_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_c: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuTelemetry {
    pub available: bool,
    pub all_suspended: bool,
    pub source: String,
    pub gpus: Vec<GpuDeviceMetrics>,
    pub used_mib: f64,
    pub free_mib: f64,
    pub total_mib: f64,
    pub utilization_pct: f64,
    pub gpu_name: String,
}

impl GpuTelemetry {
    pub fn cpu_only() -> Self {
        Self {
            available: false,
            all_suspended: false,
            source: "cpu-only".into(),
            gpus: Vec::new(),
            used_mib: 0.0,
            free_mib: 0.0,
            total_mib: 0.0,
            utilization_pct: 0.0,
            gpu_name: "CPU".into(),
        }
    }

    pub fn simulated(free_mib: f64, backend: GpuBackendKind, is_unified_memory: bool) -> Self {
        if free_mib <= 0.0 || backend == GpuBackendKind::CpuOnly {
            return Self::cpu_only();
        }
        let dev = GpuDeviceMetrics {
            index: 0,
            bus_id: "0000:00:00.0".into(),
            name: format!("Simulated {} GPU", backend.display_label()),
            backend,
            supported_backends: vec![backend],
            is_unified_memory,
            runtime_status: "active".into(),
            used_mib: 0.0,
            free_mib: round1(free_mib),
            total_mib: round1(free_mib),
            utilization_pct: 0.0,
            temperature_c: None,
        };
        Self {
            available: true,
            all_suspended: false,
            source: "simulated".into(),
            used_mib: 0.0,
            free_mib: dev.free_mib,
            total_mib: dev.total_mib,
            utilization_pct: 0.0,
            gpu_name: dev.name.clone(),
            gpus: vec![dev],
        }
    }

    pub fn suspended(pci_devs: &[PciNvidiaDevice]) -> Self {
        let gpus = pci_devs
            .iter()
            .enumerate()
            .map(|(idx, d)| GpuDeviceMetrics {
                index: idx,
                bus_id: d.bus_id.clone(),
                name: format!("NVIDIA GPU ({}) [D3cold]", d.bus_id),
                backend: GpuBackendKind::Cuda,
                supported_backends: Vec::new(),
                is_unified_memory: false,
                runtime_status: d.runtime_status.clone(),
                used_mib: 0.0,
                free_mib: 0.0,
                total_mib: 0.0,
                utilization_pct: 0.0,
                temperature_c: None,
            })
            .collect();
        Self {
            available: false,
            all_suspended: true,
            source: "sysfs-d3cold".into(),
            gpus,
            used_mib: 0.0,
            free_mib: 0.0,
            total_mib: 0.0,
            utilization_pct: 0.0,
            gpu_name: "GPU (uyku)".into(),
        }
    }

    pub fn primary_backend(&self) -> GpuBackendKind {
        if let Some(first) = self.gpus.first() {
            if first.total_mib > 0.0 && first.backend != GpuBackendKind::CpuOnly {
                return first.backend;
            }
        }
        if !self.available {
            return GpuBackendKind::CpuOnly;
        }
        match self.source.as_str() {
            "amdgpu-sysfs" => GpuBackendKind::Rocm,
            "vulkan-uma" | "vulkan" => GpuBackendKind::Vulkan,
            _ => GpuBackendKind::Cuda,
        }
    }

    pub fn is_unified_memory(&self) -> bool {
        self.gpus
            .first()
            .map(|g| g.is_unified_memory)
            .unwrap_or(false)
    }

    pub fn gpu_for_backend(&self, kind: GpuBackendKind) -> Option<&GpuDeviceMetrics> {
        self.gpus.iter().find(|g| {
            g.total_mib > 0.0 && (g.backend == kind || g.supported_backends.contains(&kind))
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HostTelemetry {
    pub gpu: GpuTelemetry,
    pub ram: Option<RamMetrics>,
    pub cpu: CpuFeatures,
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub fn parse_psi_memory_text(text: &str) -> (Option<f64>, Option<f64>) {
    let mut some10 = None;
    let mut full10 = None;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let kind = it.next().unwrap_or("");
        for tok in it {
            if let Some(val) = tok.strip_prefix("avg10=") {
                if let Ok(v) = val.parse::<f64>() {
                    if kind == "some" {
                        some10 = Some(round1(v));
                    } else if kind == "full" {
                        full10 = Some(round1(v));
                    }
                }
            }
        }
    }
    (some10, full10)
}

pub fn read_cgroup_v2_memory_from(
    proc_cgroup_path: &Path,
    cgroup_root: &Path,
) -> (Option<f64>, Option<f64>) {
    let Ok(text) = fs::read_to_string(proc_cgroup_path) else {
        return (None, None);
    };
    let Some(rel) = text.lines().find_map(|l| l.strip_prefix("0::")) else {
        return (None, None);
    };
    let mut cur_dir = cgroup_root.join(rel.trim().trim_start_matches('/'));
    let mut strictest_limit: Option<u64> = None;
    let mut strictest_avail: Option<u64> = None;

    for _ in 0..16 {
        if let Ok(max_raw) = fs::read_to_string(cur_dir.join("memory.max")) {
            let trimmed = max_raw.trim();
            if trimmed != "max" {
                if let Ok(lim) = trimmed.parse::<u64>() {
                    if lim > 0 && lim < (1u64 << 50) {
                        let cur = fs::read_to_string(cur_dir.join("memory.current"))
                            .ok()
                            .and_then(|s| s.trim().parse::<u64>().ok())
                            .unwrap_or(0);
                        let inactive_file = fs::read_to_string(cur_dir.join("memory.stat"))
                            .ok()
                            .and_then(|s| {
                                s.lines().find_map(|line| {
                                    let mut it = line.split_whitespace();
                                    (it.next() == Some("inactive_file"))
                                        .then(|| it.next().and_then(|v| v.parse::<u64>().ok()))
                                        .flatten()
                                })
                            })
                            .unwrap_or(0);
                        let avail = lim.saturating_sub(cur).saturating_add(inactive_file).min(lim);
                        if strictest_limit.is_none_or(|prev| lim < prev) {
                            strictest_limit = Some(lim);
                            strictest_avail = Some(avail);
                        }
                    }
                }
            }
        }
        if cur_dir == cgroup_root {
            break;
        }
        let Some(parent) = cur_dir.parent() else {
            break;
        };
        if !parent.starts_with(cgroup_root) {
            break;
        }
        cur_dir = parent.to_path_buf();
    }
    (
        strictest_limit.map(|b| round1(b as f64 / 1_048_576.0)),
        strictest_avail.map(|b| round1(b as f64 / 1_048_576.0)),
    )
}

pub fn read_ram_metrics_from(meminfo_path: &Path) -> Option<RamMetrics> {
    let text = fs::read_to_string(meminfo_path).ok()?;
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    let mut swap_total_kb: u64 = 0;
    let mut swap_free_kb: u64 = 0;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let Some(k) = it.next() else { continue };
        let Some(v) = it.next().and_then(|n| n.parse::<u64>().ok()) else {
            continue;
        };
        match k {
            "MemTotal:" => total_kb = Some(v),
            "MemAvailable:" => avail_kb = Some(v),
            "SwapTotal:" => swap_total_kb = v,
            "SwapFree:" => swap_free_kb = v,
            _ => {}
        }
    }
    let total_mib = (total_kb? as f64) / 1024.0;
    let avail_mib = (avail_kb? as f64) / 1024.0;
    let used_mib = (total_mib - avail_mib).max(0.0);
    Some(RamMetrics {
        total_mib: round1(total_mib),
        available_mib: round1(avail_mib),
        used_mib: round1(used_mib),
        total_gib: round1(total_mib / 1024.0),
        used_gib: round1(used_mib / 1024.0),
        swap_total_mib: round1((swap_total_kb as f64) / 1024.0),
        swap_free_mib: round1((swap_free_kb as f64) / 1024.0),
        cgroup_limit_mib: None,
        cgroup_available_mib: None,
        psi_some_avg10: None,
        psi_full_avg10: None,
    })
}

pub fn read_ram_metrics() -> Option<RamMetrics> {
    let mut m = read_ram_metrics_from(Path::new("/proc/meminfo"))?;
    let (cg_lim, cg_avail) =
        read_cgroup_v2_memory_from(Path::new("/proc/self/cgroup"), Path::new("/sys/fs/cgroup"));
    m.cgroup_limit_mib = cg_lim;
    m.cgroup_available_mib = cg_avail;
    if let Ok(psi_text) = fs::read_to_string("/proc/pressure/memory") {
        let (s10, f10) = parse_psi_memory_text(&psi_text);
        m.psi_some_avg10 = s10;
        m.psi_full_avg10 = f10;
    }
    Some(m)
}

pub fn read_available_ram_mib() -> Option<f64> {
    read_ram_metrics().map(|m| m.effective_available_mib())
}

pub fn detect_cpu_features() -> CpuFeatures {
    let topo = crate::hw_discovery::discover_cpu_topology();
    CpuFeatures {
        logical_cores: topo.logical_cores,
        physical_cores_est: topo.physical_cores.max(1),
        avx2: topo.isa.avx2,
        avx512f: topo.isa.avx512f,
        avx512vnni: topo.isa.avx512vnni,
        neon: topo.isa.neon,
        supports_repack_q4_0: topo.isa.supports_cpu_repack(),
        model_name: topo.model_name,
    }
}

/// Scan Linux PCI sysfs for all NVIDIA display/3D accelerators (`vendor == 0x10de`).
pub fn discover_nvidia_pci_devices(pci_root: &Path) -> Vec<PciNvidiaDevice> {
    let Ok(entries) = fs::read_dir(pci_root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    dirs.sort();

    let mut out = Vec::new();
    for dev in dirs {
        let Ok(vendor) = fs::read_to_string(dev.join("vendor")) else {
            continue;
        };
        if !vendor.trim().eq_ignore_ascii_case("0x10de") {
            continue;
        }
        let Ok(pci_class) = fs::read_to_string(dev.join("class")) else {
            continue;
        };
        let cls = pci_class.trim().to_ascii_lowercase();
        if !(cls.starts_with("0x0300") || cls.starts_with("0x0302")) {
            continue;
        }
        let status = fs::read_to_string(dev.join("power/runtime_status"))
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "unknown".into());
        let bus_id = dev
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        out.push(PciNvidiaDevice {
            bus_id,
            pci_class: cls,
            runtime_status: status,
        });
    }
    out
}

fn metrics_from_nvml(idx: usize, d: &NvmlDeviceInfo) -> GpuDeviceMetrics {
    GpuDeviceMetrics {
        index: idx,
        bus_id: d.bus_id.clone(),
        name: d.name.clone(),
        backend: GpuBackendKind::Cuda,
        supported_backends: vec![GpuBackendKind::Cuda],
        is_unified_memory: false,
        runtime_status: "active".into(),
        used_mib: d.used_mib,
        free_mib: d.free_mib,
        total_mib: d.total_mib,
        utilization_pct: d.utilization_pct,
        temperature_c: d.temperature_c,
    }
}

fn metrics_from_profile(
    idx: usize,
    g: &GpuProfile,
    util_override: Option<f64>,
) -> GpuDeviceMetrics {
    let util = util_override.unwrap_or_else(|| {
        if g.total_vram_mib > 0.0 {
            round1((g.used_vram_mib / g.total_vram_mib) * 100.0)
        } else {
            0.0
        }
    });
    GpuDeviceMetrics {
        index: idx,
        bus_id: g.bus_id.clone(),
        name: g.name.clone(),
        backend: g.backend,
        supported_backends: g.supported_backends.clone(),
        is_unified_memory: g.is_unified_memory,
        runtime_status: g.runtime_status.clone(),
        used_mib: g.used_vram_mib,
        free_mib: g.free_vram_mib,
        total_mib: g.total_vram_mib,
        utilization_pct: util,
        temperature_c: g.temperature_c,
    }
}

fn summarize_gpu_devices(
    source: &str,
    mut active: Vec<GpuDeviceMetrics>,
    pci_devs: &[PciNvidiaDevice],
) -> GpuTelemetry {
    for d in pci_devs {
        if d.runtime_status != "active"
            && !active
                .iter()
                .any(|g| g.bus_id.eq_ignore_ascii_case(&d.bus_id))
        {
            let idx = active.len();
            active.push(GpuDeviceMetrics {
                index: idx,
                bus_id: d.bus_id.clone(),
                name: format!("NVIDIA GPU ({}) [D3cold]", d.bus_id),
                backend: GpuBackendKind::Cuda,
                supported_backends: Vec::new(),
                is_unified_memory: false,
                runtime_status: d.runtime_status.clone(),
                used_mib: 0.0,
                free_mib: 0.0,
                total_mib: 0.0,
                utilization_pct: 0.0,
                temperature_c: None,
            });
        }
    }
    let primary = active.first();
    GpuTelemetry {
        available: primary.map(|p| p.total_mib > 0.0).unwrap_or(false),
        all_suspended: false,
        source: source.into(),
        used_mib: primary.map(|p| p.used_mib).unwrap_or(0.0),
        free_mib: primary.map(|p| p.free_mib).unwrap_or(0.0),
        total_mib: primary.map(|p| p.total_mib).unwrap_or(0.0),
        utilization_pct: primary.map(|p| p.utilization_pct).unwrap_or(0.0),
        gpu_name: primary
            .map(|p| p.name.clone())
            .unwrap_or_else(|| "CPU".into()),
        gpus: active,
    }
}

/// Collect cross-vendor GPU telemetry with explicit host path injection (testable without waking hardware).
#[allow(clippy::too_many_arguments)]
pub fn collect_gpu_telemetry_with_paths(
    pci_root: &Path,
    meminfo_path: &Path,
    vulkan_icd_dirs: &[&Path],
    rocm_version_file: &Path,
    amdgpu_mod_ver: &Path,
    kfd_dev_path: &Path,
    allow_wake: bool,
) -> GpuTelemetry {
    let nv_pci_devs = discover_nvidia_pci_devices(pci_root);
    let profiles = discover_gpus_with_paths(
        pci_root,
        meminfo_path,
        vulkan_icd_dirs,
        rocm_version_file,
        amdgpu_mod_ver,
        kfd_dev_path,
        allow_wake,
    );

    let usable_profiles: Vec<&GpuProfile> = profiles.iter().filter(|g| g.usable).collect();

    if !usable_profiles.is_empty() {
        // Fetch live GPU utilization for active NVIDIA devices without touching suspended ones.
        let active_nv_buses: Vec<String> = usable_profiles
            .iter()
            .filter(|g| g.cuda_usable)
            .map(|g| g.bus_id.clone())
            .collect();
        let nvml_map = query_nvml_by_bus_ids(&active_nv_buses);

        let mut devices: Vec<GpuDeviceMetrics> = Vec::with_capacity(profiles.len());
        for g in &usable_profiles {
            let idx = devices.len();
            if g.cuda_usable {
                if let Some(nv) = nvml_map.get(&g.bus_id.to_ascii_lowercase()) {
                    let mut m = metrics_from_nvml(idx, nv);
                    m.supported_backends = g.supported_backends.clone();
                    devices.push(m);
                    continue;
                }
            }
            let amd_busy = if g.vendor_id == "0x1002" {
                fs::read_to_string(pci_root.join(&g.bus_id).join("gpu_busy_percent"))
                    .ok()
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .map(round1)
            } else {
                None
            };
            devices.push(metrics_from_profile(idx, g, amd_busy));
        }

        let primary = usable_profiles[0];
        let source = if primary.cuda_usable {
            "nvml"
        } else if primary.vendor_id == "0x1002" {
            "amdgpu-sysfs"
        } else if primary.is_unified_memory {
            "vulkan-uma"
        } else {
            "vulkan"
        };
        return summarize_gpu_devices(source, devices, &nv_pci_devs);
    }

    // No usable profile from NVML/amdgpu/Vulkan ICD. Check NVIDIA D3cold or nvidia-smi fallback.
    if !nv_pci_devs.is_empty() {
        let any_suspended = nv_pci_devs.iter().any(|d| d.runtime_status == "suspended");
        let queryable = nv_pci_devs
            .iter()
            .any(|d| d.runtime_status == "active" || allow_wake);
        if !queryable {
            debug!(
                "all discovered NVIDIA GPUs are suspended (D3cold); skipping NVML and nvidia-smi"
            );
            return GpuTelemetry::suspended(&nv_pci_devs);
        }
        if !any_suspended || allow_wake {
            if let Some(smi_devs) = query_nvidia_smi_fallback() {
                let metrics: Vec<GpuDeviceMetrics> = smi_devs
                    .iter()
                    .enumerate()
                    .map(|(i, d)| metrics_from_nvml(i, d))
                    .collect();
                return summarize_gpu_devices("nvidia-smi", metrics, &nv_pci_devs);
            }
        }
        return GpuTelemetry::cpu_only();
    }

    if pci_root.is_dir() {
        return GpuTelemetry::cpu_only();
    }

    // Non-sysfs fallback (e.g. containerized cloud GPU without mounted /sys/bus/pci/devices).
    if allow_wake {
        if let Some(smi_devs) = query_nvidia_smi_fallback() {
            let metrics: Vec<GpuDeviceMetrics> = smi_devs
                .iter()
                .enumerate()
                .map(|(i, d)| metrics_from_nvml(i, d))
                .collect();
            return summarize_gpu_devices("nvidia-smi", metrics, &[]);
        }
    }
    GpuTelemetry::cpu_only()
}

/// Collect GPU telemetry from a custom PCI sysfs root (testable without waking hardware).
pub fn collect_gpu_telemetry_with_pci(pci_root: &Path, allow_wake: bool) -> GpuTelemetry {
    collect_gpu_telemetry_with_paths(
        pci_root,
        Path::new("/proc/meminfo"),
        &[
            Path::new("/usr/share/vulkan/icd.d"),
            Path::new("/etc/vulkan/icd.d"),
        ],
        Path::new("/opt/rocm/.info/version"),
        Path::new("/sys/module/amdgpu/version"),
        Path::new("/dev/kfd"),
        allow_wake,
    )
}

pub fn collect_host_telemetry(allow_wake: bool) -> HostTelemetry {
    HostTelemetry {
        gpu: collect_gpu_telemetry_with_pci(Path::new(DEFAULT_PCI_DEVICES_DIR), allow_wake),
        ram: read_ram_metrics(),
        cpu: detect_cpu_features(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn d3cold_multi_gpu_never_invokes_nvml_or_nvidia_smi() {
        let tmp = TempDir::new().unwrap();
        for slot in ["0000:01:00.0", "0000:65:00.0"] {
            let p = tmp.path().join(slot);
            fs::create_dir_all(p.join("power")).unwrap();
            fs::write(p.join("vendor"), "0x10de\n").unwrap();
            fs::write(p.join("class"), "0x030200\n").unwrap();
            fs::write(p.join("power/runtime_status"), "suspended\n").unwrap();
        }
        let tel = collect_gpu_telemetry_with_pci(tmp.path(), false);
        assert!(!tel.available);
        assert!(tel.all_suspended);
        assert_eq!(tel.source, "sysfs-d3cold");
        assert_eq!(tel.gpus.len(), 2);
        assert_eq!(tel.gpus[0].bus_id, "0000:01:00.0");
        assert_eq!(tel.gpus[1].bus_id, "0000:65:00.0");
    }

    #[test]
    fn amd_mi300x_sysfs_reports_192gb_vram_and_rocm_telemetry() {
        let tmp = TempDir::new().unwrap();
        let pci = tmp.path().join("pci");
        let amd = pci.join("0000:81:00.0");
        fs::create_dir_all(amd.join("power")).unwrap();
        fs::create_dir_all(amd.join("hwmon/hwmon0")).unwrap();
        fs::write(amd.join("vendor"), "0x1002\n").unwrap();
        fs::write(amd.join("device"), "0x74a1\n").unwrap();
        fs::write(amd.join("class"), "0x038000\n").unwrap();
        fs::write(amd.join("product_name"), "AMD Instinct MI300X\n").unwrap();
        fs::write(amd.join("power/runtime_status"), "active\n").unwrap();
        fs::write(amd.join("mem_info_vram_total"), "206158430208\n").unwrap();
        fs::write(amd.join("mem_info_vram_used"), "2147483648\n").unwrap();
        fs::write(amd.join("gpu_busy_percent"), "25\n").unwrap();
        fs::write(amd.join("hwmon/hwmon0/temp1_input"), "52000\n").unwrap();

        let empty_icd = tmp.path().join("icd.d");
        fs::create_dir_all(&empty_icd).unwrap();
        let kfd = tmp.path().join("kfd");
        fs::write(&kfd, "").unwrap();

        let tel = collect_gpu_telemetry_with_paths(
            &pci,
            &tmp.path().join("no_meminfo"),
            &[empty_icd.as_path()],
            &tmp.path().join("no_rocm"),
            &tmp.path().join("no_mod"),
            &kfd,
            false,
        );
        assert!(tel.available);
        assert!(!tel.all_suspended);
        assert_eq!(tel.source, "amdgpu-sysfs");
        assert_eq!(tel.primary_backend(), GpuBackendKind::Rocm);
        assert_eq!(tel.gpu_name, "AMD Instinct MI300X");
        assert!((tel.total_mib - 196_608.0).abs() < 1.0);
        assert!((tel.free_mib - 194_560.0).abs() < 1.0);
        assert_eq!(tel.utilization_pct, 25.0);
        assert_eq!(tel.gpus[0].temperature_c, Some(52));
    }

    #[test]
    fn intel_igpu_without_vulkan_icd_falls_back_cpu_and_with_icd_reports_vulkan_uma() {
        let tmp = TempDir::new().unwrap();
        let pci = tmp.path().join("pci");
        let igpu = pci.join("0000:00:02.0");
        fs::create_dir_all(igpu.join("power")).unwrap();
        fs::write(igpu.join("vendor"), "0x8086\n").unwrap();
        fs::write(igpu.join("device"), "0x9a49\n").unwrap();
        fs::write(igpu.join("class"), "0x030000\n").unwrap();
        fs::write(igpu.join("power/runtime_status"), "active\n").unwrap();

        let meminfo = tmp.path().join("meminfo");
        fs::write(
            &meminfo,
            "MemTotal: 32768000 kB\nMemAvailable: 24576000 kB\n",
        )
        .unwrap();
        let icd_dir = tmp.path().join("icd.d");
        fs::create_dir_all(&icd_dir).unwrap();

        // Without vulkan-intel ICD -> clean CPU-only fallback
        let tel_no_icd = collect_gpu_telemetry_with_paths(
            &pci,
            &meminfo,
            &[icd_dir.as_path()],
            &tmp.path().join("no_rocm"),
            &tmp.path().join("no_mod"),
            &tmp.path().join("no_kfd"),
            true,
        );
        assert!(!tel_no_icd.available);
        assert_eq!(tel_no_icd.source, "cpu-only");
        assert_eq!(tel_no_icd.gpu_name, "CPU");

        // With vulkan-intel ICD -> usable Vulkan UMA telemetry
        fs::write(icd_dir.join("intel_icd.x86_64.json"), "{}").unwrap();
        let tel_vk = collect_gpu_telemetry_with_paths(
            &pci,
            &meminfo,
            &[icd_dir.as_path()],
            &tmp.path().join("no_rocm"),
            &tmp.path().join("no_mod"),
            &tmp.path().join("no_kfd"),
            true,
        );
        assert!(tel_vk.available);
        assert_eq!(tel_vk.source, "vulkan-uma");
        assert_eq!(tel_vk.primary_backend(), GpuBackendKind::Vulkan);
        assert!(tel_vk.is_unified_memory());
        assert!(tel_vk.total_mib > 15_000.0);
    }

    #[test]
    fn parses_proc_meminfo_accurately() {
        let tmp = TempDir::new().unwrap();
        let f = tmp.path().join("meminfo");
        fs::write(
            &f,
            "MemTotal:       32768000 kB\nMemFree:         2048000 kB\nMemAvailable:   24576000 kB\n",
        )
        .unwrap();
        let ram = read_ram_metrics_from(&f).unwrap();
        assert!((ram.total_mib - 32000.0).abs() < 0.1);
        assert!((ram.available_mib - 24000.0).abs() < 0.1);
        assert!((ram.used_mib - 8000.0).abs() < 0.1);
    }

    #[test]
    fn parses_psi_memory_and_cgroup_v2_limits() {
        let psi = "some avg10=12.50 avg60=3.10 avg300=1.00 total=999\n\
                   full avg10=4.20 avg60=1.00 avg300=0.50 total=123\n";
        let (some10, full10) = parse_psi_memory_text(psi);
        assert_eq!(some10, Some(12.5));
        assert_eq!(full10, Some(4.2));

        let tmp = TempDir::new().unwrap();
        let cg_root = tmp.path().join("cgroup");
        let leaf = cg_root.join("user.slice/argus");
        fs::create_dir_all(&leaf).unwrap();
        // Parent caps at 8 GiB, leaf is unlimited ("max") -> ancestor cap must win!
        fs::write(cg_root.join("user.slice/memory.max"), "8589934592\n").unwrap();
        fs::write(cg_root.join("user.slice/memory.current"), "6442450944\n").unwrap();
        fs::write(
            cg_root.join("user.slice/memory.stat"),
            "anon 5368709120\ninactive_file 1073741824\n",
        )
        .unwrap();
        fs::write(leaf.join("memory.max"), "max\n").unwrap();
        let proc_cg = tmp.path().join("proc_cgroup");
        fs::write(&proc_cg, "0::/user.slice/argus\n").unwrap();

        let (lim, avail) = read_cgroup_v2_memory_from(&proc_cg, &cg_root);
        assert_eq!(lim, Some(8192.0));
        // 8192 - 6144 + 1024 inactive_file = 3072 MiB
        assert_eq!(avail, Some(3072.0));
    }
}
