//! Hardware discovery & telemetry: multi-GPU sysfs D3cold guard -> dynamic NVML -> nvidia-smi -> CPU-only.
//!
//! Zero-FFI rule applies to the inference backend boundary (`llama-server`). Dynamic loading of
//! `libnvidia-ml.so.1` via `libloading` is the documented telemetry-only native binding exception
//! and is NEVER invoked while all discovered NVIDIA GPUs are in D3cold (`suspended`).

use std::ffi::{CStr, CString};
use std::fs;
use std::os::raw::{c_char, c_int, c_uint, c_ulonglong, c_void};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tracing::debug;

const DEFAULT_PCI_DEVICES_DIR: &str = "/sys/bus/pci/devices";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RamMetrics {
    pub total_mib: f64,
    pub available_mib: f64,
    pub used_mib: f64,
    pub total_gib: f64,
    pub used_gib: f64,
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

    pub fn suspended(pci_devs: &[PciNvidiaDevice]) -> Self {
        let gpus = pci_devs
            .iter()
            .enumerate()
            .map(|(idx, d)| GpuDeviceMetrics {
                index: idx,
                bus_id: d.bus_id.clone(),
                name: format!("NVIDIA GPU ({}) [D3cold]", d.bus_id),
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

pub fn read_ram_metrics_from(meminfo_path: &Path) -> Option<RamMetrics> {
    let text = fs::read_to_string(meminfo_path).ok()?;
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let Some(k) = it.next() else { continue };
        let Some(v) = it.next().and_then(|n| n.parse::<u64>().ok()) else {
            continue;
        };
        match k {
            "MemTotal:" => total_kb = Some(v),
            "MemAvailable:" => avail_kb = Some(v),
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
    })
}

pub fn read_ram_metrics() -> Option<RamMetrics> {
    read_ram_metrics_from(Path::new("/proc/meminfo"))
}

pub fn read_available_ram_mib() -> Option<f64> {
    read_ram_metrics().map(|m| m.available_mib)
}

pub fn detect_cpu_features() -> CpuFeatures {
    let logical_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let physical_cores_est = (logical_cores / 2).max(2);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let (avx2, avx512f, avx512vnni, neon) = (
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("avx512f"),
        std::arch::is_x86_feature_detected!("avx512vnni"),
        false,
    );
    #[cfg(target_arch = "aarch64")]
    let (avx2, avx512f, avx512vnni, neon) = (
        false,
        false,
        false,
        std::arch::is_aarch64_feature_detected!("neon"),
    );
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    let (avx2, avx512f, avx512vnni, neon) = (false, false, false, false);

    let model_name = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|txt| {
            txt.lines().find_map(|l| {
                let (k, v) = l.split_once(':')?;
                if k.trim() == "model name" {
                    Some(v.trim().to_string())
                } else {
                    None
                }
            })
        })
        .unwrap_or_else(|| std::env::consts::ARCH.to_string());

    CpuFeatures {
        logical_cores,
        physical_cores_est,
        avx2,
        avx512f,
        avx512vnni,
        neon,
        supports_repack_q4_0: avx2 || avx512f || neon,
        model_name,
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

#[repr(C)]
struct NvmlMemory {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

#[repr(C)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

type NvmlReturn = c_int;
type NvmlDevice = *mut c_void;
const NVML_SUCCESS: NvmlReturn = 0;
const NVML_TEMPERATURE_GPU: c_uint = 0;

/// Query active NVIDIA GPUs via dynamically loaded `libnvidia-ml.so.1`.
///
/// SAFETY: All function signatures match the stable NVIDIA Management Library (NVML) C ABI.
/// Only invoked for PCI bus IDs verified as `runtime_status == "active"` (or when sysfs
/// is unavailable and `allow_wake == true`), so D3cold GPUs are never woken.
fn query_nvml_for_bus_ids(active_bus_ids: &[String]) -> Option<Vec<GpuDeviceMetrics>> {
    let lib = unsafe {
        libloading::Library::new("libnvidia-ml.so.1")
            .or_else(|_| libloading::Library::new("libnvidia-ml.so"))
            .ok()?
    };

    unsafe {
        let init: libloading::Symbol<unsafe extern "C" fn() -> NvmlReturn> =
            lib.get(b"nvmlInit_v2").ok()?;
        let shutdown: libloading::Symbol<unsafe extern "C" fn() -> NvmlReturn> =
            lib.get(b"nvmlShutdown").ok()?;
        let by_bus: libloading::Symbol<
            unsafe extern "C" fn(*const c_char, *mut NvmlDevice) -> NvmlReturn,
        > = lib.get(b"nvmlDeviceGetHandleByPciBusId_v2").ok()?;
        let get_name: libloading::Symbol<
            unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn,
        > = lib.get(b"nvmlDeviceGetName").ok()?;
        let get_mem: libloading::Symbol<
            unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn,
        > = lib.get(b"nvmlDeviceGetMemoryInfo").ok()?;
        let get_util: Option<
            libloading::Symbol<
                unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn,
            >,
        > = lib.get(b"nvmlDeviceGetUtilizationRates").ok();
        let get_temp: Option<
            libloading::Symbol<unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn>,
        > = lib.get(b"nvmlDeviceGetTemperature").ok();

        if init() != NVML_SUCCESS {
            return None;
        }
        let mut devices = Vec::new();
        for (idx, bus_id) in active_bus_ids.iter().enumerate() {
            let Ok(c_bus) = CString::new(bus_id.as_str()) else {
                continue;
            };
            let mut handle: NvmlDevice = std::ptr::null_mut();
            if by_bus(c_bus.as_ptr(), &mut handle) != NVML_SUCCESS || handle.is_null() {
                continue;
            }
            let mut name_buf = [0 as c_char; 96];
            let name = if get_name(handle, name_buf.as_mut_ptr(), name_buf.len() as c_uint)
                == NVML_SUCCESS
            {
                CStr::from_ptr(name_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            } else {
                format!("NVIDIA GPU {idx}")
            };
            let mut mem = NvmlMemory {
                total: 0,
                free: 0,
                used: 0,
            };
            if get_mem(handle, &mut mem) != NVML_SUCCESS {
                continue;
            }
            let total_mib = (mem.total as f64) / 1_048_576.0;
            let free_mib = (mem.free as f64) / 1_048_576.0;
            let used_mib = (mem.used as f64) / 1_048_576.0;
            let mut util_pct = if total_mib > 0.0 {
                (used_mib / total_mib) * 100.0
            } else {
                0.0
            };
            if let Some(ref f) = get_util {
                let mut u = NvmlUtilization { gpu: 0, memory: 0 };
                if f(handle, &mut u) == NVML_SUCCESS {
                    util_pct = f64::from(u.gpu);
                }
            }
            let mut temp_c = None;
            if let Some(ref f) = get_temp {
                let mut t: c_uint = 0;
                if f(handle, NVML_TEMPERATURE_GPU, &mut t) == NVML_SUCCESS {
                    temp_c = Some(t);
                }
            }
            devices.push(GpuDeviceMetrics {
                index: idx,
                bus_id: bus_id.clone(),
                name,
                runtime_status: "active".into(),
                used_mib: round1(used_mib),
                free_mib: round1(free_mib),
                total_mib: round1(total_mib),
                utilization_pct: round1(util_pct),
                temperature_c: temp_c,
            });
        }
        let _ = shutdown();
        if devices.is_empty() {
            None
        } else {
            Some(devices)
        }
    }
}

fn query_nvidia_smi() -> Option<Vec<GpuDeviceMetrics>> {
    let mut child = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,name,memory.used,memory.free,memory.total,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let deadline = std::time::Instant::now() + Duration::from_millis(1500);
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            if !status.success() {
                return None;
            }
            let out = child.wait_with_output().ok()?;
            let text = String::from_utf8_lossy(&out.stdout);
            let mut devices = Vec::new();
            for (idx, line) in text.lines().enumerate() {
                let parts: Vec<&str> = line.split(',').map(str::trim).collect();
                if parts.len() < 5 {
                    continue;
                }
                let used = parts[2].parse::<f64>().ok()?;
                let free = parts[3].parse::<f64>().ok()?;
                let total = parts[4].parse::<f64>().ok()?;
                let temp = parts.get(5).and_then(|s| s.parse::<u32>().ok());
                let util = parts
                    .get(6)
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or_else(|| {
                        if total > 0.0 {
                            (used / total) * 100.0
                        } else {
                            0.0
                        }
                    });
                devices.push(GpuDeviceMetrics {
                    index: idx,
                    bus_id: parts[0].to_string(),
                    name: parts[1].to_string(),
                    runtime_status: "active".into(),
                    used_mib: round1(used),
                    free_mib: round1(free),
                    total_mib: round1(total),
                    utilization_pct: round1(util),
                    temperature_c: temp,
                });
            }
            return if devices.is_empty() {
                None
            } else {
                Some(devices)
            };
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(Duration::from_millis(20));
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

/// Collect GPU telemetry from a custom PCI sysfs root (testable without waking hardware).
///
/// Strict D3cold contract:
/// - If sysfs lists NVIDIA GPUs and NONE are `"active"`, NEVER initializes NVML and NEVER
///   spawns `nvidia-smi` (even if `allow_wake` is false; when `allow_wake` is false we strictly
///   protect suspended GPUs).
/// - Even with `allow_wake == true`, D3cold devices are NOT woken by telemetry polling; only
///   `runtime_status == "active"` devices (or `"unknown"` when PM is unsupported) are queried.
pub fn collect_gpu_telemetry_with_pci(pci_root: &Path, allow_wake: bool) -> GpuTelemetry {
    let pci_devs = discover_nvidia_pci_devices(pci_root);
    if !pci_devs.is_empty() {
        let queryable_bus_ids: Vec<String> = pci_devs
            .iter()
            .filter(|d| {
                d.runtime_status == "active" || (allow_wake && d.runtime_status != "suspended")
            })
            .map(|d| d.bus_id.clone())
            .collect();

        if queryable_bus_ids.is_empty() {
            debug!(
                "all discovered NVIDIA GPUs are suspended (D3cold); skipping NVML and nvidia-smi"
            );
            return GpuTelemetry::suspended(&pci_devs);
        }

        if let Some(devs) = query_nvml_for_bus_ids(&queryable_bus_ids) {
            return summarize_gpu_devices("nvml", devs, &pci_devs);
        }

        // Only run nvidia-smi if ALL discovered NVIDIA GPUs are non-suspended, because
        // nvidia-smi enumerates every device and could wake a suspended secondary GPU.
        let any_suspended = pci_devs.iter().any(|d| d.runtime_status == "suspended");
        if !any_suspended {
            if let Some(devs) = query_nvidia_smi() {
                return summarize_gpu_devices("nvidia-smi", devs, &pci_devs);
            }
        }
        return GpuTelemetry::cpu_only();
    }

    // No NVIDIA PCI devices found under sysfs -> clean CPU-only fallback without touching GPU drivers.
    if pci_root.is_dir() {
        return GpuTelemetry::cpu_only();
    }

    // Non-sysfs fallback only when explicitly permitted.
    if allow_wake {
        if let Some(devs) = query_nvidia_smi() {
            return summarize_gpu_devices("nvidia-smi", devs, &[]);
        }
    }
    GpuTelemetry::cpu_only()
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
    fn non_nvidia_sysfs_returns_clean_cpu_only_fallback() {
        let tmp = TempDir::new().unwrap();
        let igpu = tmp.path().join("0000:00:02.0");
        fs::create_dir_all(igpu.join("power")).unwrap();
        fs::write(igpu.join("vendor"), "0x8086\n").unwrap();
        fs::write(igpu.join("class"), "0x030000\n").unwrap();
        fs::write(igpu.join("power/runtime_status"), "active\n").unwrap();

        let tel = collect_gpu_telemetry_with_pci(tmp.path(), true);
        assert!(!tel.available);
        assert!(!tel.all_suspended);
        assert_eq!(tel.source, "cpu-only");
        assert_eq!(tel.gpu_name, "CPU");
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
}
