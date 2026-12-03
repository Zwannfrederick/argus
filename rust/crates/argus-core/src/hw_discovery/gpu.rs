//! Multi-vendor PCIe, NVML, AMD sysfs, and Intel iGPU discovery with strict D3cold protection.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, CString};
use std::fs;
use std::os::raw::{c_char, c_int, c_uint, c_ulonglong, c_void};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum GpuBackendKind {
    Cuda,
    Rocm,
    Vulkan,
    Metal,
    Sycl,
    #[default]
    CpuOnly,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuProfile {
    pub index: usize,
    pub bus_id: String,
    pub vendor_id: String,
    pub device_id: String,
    pub vendor_name: String,
    pub name: String,
    pub backend: GpuBackendKind,
    /// True ONLY when this GPU is a verified NVIDIA CUDA-capable device usable by `llama-server` CUDA.
    pub cuda_usable: bool,
    pub is_unified_memory: bool,
    pub runtime_status: String,
    pub total_vram_mib: f64,
    pub free_vram_mib: f64,
    pub used_vram_mib: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_c: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_draw_w: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_limit_w: Option<f64>,
    pub pcie_max_speed_gts: f64,
    pub pcie_max_width: u32,
    pub pcie_current_speed_gts: f64,
    pub pcie_current_width: u32,
    /// Conservative effective unidirectional H2D ceiling estimated from `max_link_speed * max_link_width`.
    pub pcie_max_bw_gbs: f64,
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn parse_pcie_speed_gts(raw: &str) -> f64 {
    raw.split_whitespace()
        .next()
        .and_then(|tok| tok.parse::<f64>().ok())
        .unwrap_or(0.0)
}

/// Convert PCIe GT/s + lane width into conservative effective unidirectional bandwidth (GB/s),
/// accounting for 8b/10b (Gen1/2) vs 128b/130b (Gen3+) encoding and ~82% practical DMA efficiency.
pub fn estimate_pcie_bw_gbs(speed_gts: f64, width: u32) -> f64 {
    if speed_gts <= 0.0 || width == 0 {
        return 0.0;
    }
    let encoding_eff = if speed_gts < 7.0 { 0.80 } else { 128.0 / 130.0 };
    let raw_gbs = (speed_gts * f64::from(width) * encoding_eff) / 8.0;
    round1(raw_gbs * 0.82)
}

#[repr(C)]
struct NvmlMemory {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

type NvmlReturn = c_int;
type NvmlDevice = *mut c_void;
const NVML_SUCCESS: NvmlReturn = 0;
const NVML_TEMPERATURE_GPU: c_uint = 0;

struct NvmlExtra {
    name: String,
    total_mib: f64,
    free_mib: f64,
    used_mib: f64,
    driver_version: Option<String>,
    temperature_c: Option<u32>,
    power_draw_w: Option<f64>,
    power_limit_w: Option<f64>,
}

fn query_nvml_details(active_bus_ids: &[String]) -> BTreeMap<String, NvmlExtra> {
    let mut map = BTreeMap::new();
    if active_bus_ids.is_empty() {
        return map;
    }
    let Ok(lib) = (unsafe {
        libloading::Library::new("libnvidia-ml.so.1")
            .or_else(|_| libloading::Library::new("libnvidia-ml.so"))
    }) else {
        return map;
    };

    unsafe {
        let Ok(init) = lib.get::<unsafe extern "C" fn() -> NvmlReturn>(b"nvmlInit_v2") else {
            return map;
        };
        let Ok(shutdown) = lib.get::<unsafe extern "C" fn() -> NvmlReturn>(b"nvmlShutdown") else {
            return map;
        };
        let Ok(by_bus) = lib
            .get::<unsafe extern "C" fn(*const c_char, *mut NvmlDevice) -> NvmlReturn>(
                b"nvmlDeviceGetHandleByPciBusId_v2",
            )
        else {
            return map;
        };
        let Ok(get_name) = lib
            .get::<unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn>(
                b"nvmlDeviceGetName",
            )
        else {
            return map;
        };
        let Ok(get_mem) = lib
            .get::<unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn>(
                b"nvmlDeviceGetMemoryInfo",
            )
        else {
            return map;
        };
        let get_drv = lib
            .get::<unsafe extern "C" fn(*mut c_char, c_uint) -> NvmlReturn>(
                b"nvmlSystemGetDriverVersion",
            )
            .ok();
        let get_temp = lib
            .get::<unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn>(
                b"nvmlDeviceGetTemperature",
            )
            .ok();
        let get_power = lib
            .get::<unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn>(
                b"nvmlDeviceGetPowerUsage",
            )
            .ok();
        let get_power_lim = lib
            .get::<unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn>(
                b"nvmlDeviceGetEnforcedPowerLimit",
            )
            .ok();

        if init() != NVML_SUCCESS {
            return map;
        }
        let driver_version = get_drv.and_then(|f| {
            let mut buf = [0 as c_char; 80];
            if f(buf.as_mut_ptr(), buf.len() as c_uint) == NVML_SUCCESS {
                Some(CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned())
            } else {
                None
            }
        });

        for bus_id in active_bus_ids {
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
                format!("NVIDIA GPU ({bus_id})")
            };
            let mut mem = NvmlMemory {
                total: 0,
                free: 0,
                used: 0,
            };
            if get_mem(handle, &mut mem) != NVML_SUCCESS {
                continue;
            }
            let temperature_c = get_temp.as_ref().and_then(|f| {
                let mut t: c_uint = 0;
                (f(handle, NVML_TEMPERATURE_GPU, &mut t) == NVML_SUCCESS).then_some(t)
            });
            let power_draw_w = get_power.as_ref().and_then(|f| {
                let mut mw: c_uint = 0;
                (f(handle, &mut mw) == NVML_SUCCESS).then(|| round1(f64::from(mw) / 1000.0))
            });
            let power_limit_w = get_power_lim.as_ref().and_then(|f| {
                let mut mw: c_uint = 0;
                (f(handle, &mut mw) == NVML_SUCCESS).then(|| round1(f64::from(mw) / 1000.0))
            });
            map.insert(
                bus_id.to_ascii_lowercase(),
                NvmlExtra {
                    name,
                    total_mib: round1(mem.total as f64 / 1_048_576.0),
                    free_mib: round1(mem.free as f64 / 1_048_576.0),
                    used_mib: round1(mem.used as f64 / 1_048_576.0),
                    driver_version: driver_version.clone(),
                    temperature_c,
                    power_draw_w,
                    power_limit_w,
                },
            );
        }
        let _ = shutdown();
    }
    map
}

/// Discover all display/3D/compute PCIe GPUs across NVIDIA, AMD, and Intel with strict D3cold safety.
pub fn discover_gpus_from(pci_root: &Path, allow_wake: bool) -> Vec<GpuProfile> {
    let Ok(entries) = fs::read_dir(pci_root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    dirs.sort();

    struct RawPciGpu {
        bus_id: String,
        vendor_id: String,
        device_id: String,
        runtime_status: String,
        max_speed: f64,
        max_width: u32,
        cur_speed: f64,
        cur_width: u32,
        amd_vram_total_mib: f64,
        amd_vram_used_mib: f64,
    }

    let mut raw_gpus = Vec::new();
    let mut queryable_nv_buses = Vec::new();

    for dev in dirs {
        let Ok(class_raw) = fs::read_to_string(dev.join("class")) else {
            continue;
        };
        let cls = class_raw.trim().to_ascii_lowercase();
        if !(cls.starts_with("0x0300") || cls.starts_with("0x0302") || cls.starts_with("0x0380")) {
            continue;
        }
        let vendor_id = fs::read_to_string(dev.join("vendor"))
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let device_id = fs::read_to_string(dev.join("device"))
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let bus_id = dev
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        let runtime_status = fs::read_to_string(dev.join("power/runtime_status"))
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "unknown".into());
        let sanitize_width = |w: u32| if w > 0 && w <= 32 { w } else { 0 };
        let ep_max_speed = fs::read_to_string(dev.join("max_link_speed"))
            .map(|s| parse_pcie_speed_gts(&s))
            .unwrap_or(0.0);
        let ep_max_width = fs::read_to_string(dev.join("max_link_width"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(sanitize_width)
            .unwrap_or(0);
        // Clamp endpoint link capabilities against parent PCIe root port / bridge wiring
        // (e.g., an x16 Gen4 laptop dGPU wired into an x4 Gen3 CPU/PCH slot).
        let parent_dir = fs::canonicalize(&dev)
            .ok()
            .and_then(|c| c.parent().map(Path::to_path_buf));
        let parent_max_speed = parent_dir
            .as_deref()
            .and_then(|p| fs::read_to_string(p.join("max_link_speed")).ok())
            .map(|s| parse_pcie_speed_gts(&s))
            .unwrap_or(0.0);
        let parent_max_width = parent_dir
            .as_deref()
            .and_then(|p| fs::read_to_string(p.join("max_link_width")).ok())
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(sanitize_width)
            .unwrap_or(0);
        let max_speed = if ep_max_speed > 0.0 && parent_max_speed > 0.0 {
            ep_max_speed.min(parent_max_speed)
        } else {
            ep_max_speed
        };
        let max_width = if ep_max_width > 0 && parent_max_width > 0 {
            ep_max_width.min(parent_max_width)
        } else {
            ep_max_width
        };
        let cur_speed = fs::read_to_string(dev.join("current_link_speed"))
            .map(|s| parse_pcie_speed_gts(&s))
            .unwrap_or(0.0);
        let cur_width = fs::read_to_string(dev.join("current_link_width"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(sanitize_width)
            .unwrap_or(0);
        let amd_vram_total_mib = fs::read_to_string(dev.join("mem_info_vram_total"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|b| round1(b as f64 / 1_048_576.0))
            .unwrap_or(0.0);
        let amd_vram_used_mib = fs::read_to_string(dev.join("mem_info_vram_used"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|b| round1(b as f64 / 1_048_576.0))
            .unwrap_or(0.0);

        if vendor_id == "0x10de"
            && (runtime_status == "active" || (allow_wake && runtime_status != "suspended"))
        {
            queryable_nv_buses.push(bus_id.clone());
        }
        raw_gpus.push(RawPciGpu {
            bus_id,
            vendor_id,
            device_id,
            runtime_status,
            max_speed,
            max_width,
            cur_speed,
            cur_width,
            amd_vram_total_mib,
            amd_vram_used_mib,
        });
    }

    let nvml_map = query_nvml_details(&queryable_nv_buses);
    let mut out = Vec::with_capacity(raw_gpus.len());

    for (idx, g) in raw_gpus.into_iter().enumerate() {
        let pcie_max_bw_gbs = estimate_pcie_bw_gbs(g.max_speed, g.max_width);
        let is_integrated = g.bus_id.starts_with("0000:00:");
        let profile = match g.vendor_id.as_str() {
            "0x10de" => {
                if let Some(nv) = nvml_map.get(&g.bus_id.to_ascii_lowercase()) {
                    GpuProfile {
                        index: idx,
                        bus_id: g.bus_id,
                        vendor_id: g.vendor_id,
                        device_id: g.device_id,
                        vendor_name: "NVIDIA".into(),
                        name: nv.name.clone(),
                        backend: GpuBackendKind::Cuda,
                        cuda_usable: nv.total_mib > 0.0,
                        is_unified_memory: false,
                        runtime_status: g.runtime_status,
                        total_vram_mib: nv.total_mib,
                        free_vram_mib: nv.free_mib,
                        used_vram_mib: nv.used_mib,
                        driver_version: nv.driver_version.clone(),
                        temperature_c: nv.temperature_c,
                        power_draw_w: nv.power_draw_w,
                        power_limit_w: nv.power_limit_w,
                        pcie_max_speed_gts: g.max_speed,
                        pcie_max_width: g.max_width,
                        pcie_current_speed_gts: g.cur_speed,
                        pcie_current_width: g.cur_width,
                        pcie_max_bw_gbs,
                    }
                } else {
                    let suffix = if g.runtime_status == "suspended" {
                        " [D3cold]"
                    } else {
                        " [NVML unavailable]"
                    };
                    GpuProfile {
                        index: idx,
                        bus_id: g.bus_id.clone(),
                        vendor_id: g.vendor_id,
                        device_id: g.device_id,
                        vendor_name: "NVIDIA".into(),
                        name: format!("NVIDIA GPU ({}){suffix}", g.bus_id),
                        backend: GpuBackendKind::Cuda,
                        cuda_usable: false,
                        is_unified_memory: false,
                        runtime_status: g.runtime_status,
                        total_vram_mib: 0.0,
                        free_vram_mib: 0.0,
                        used_vram_mib: 0.0,
                        driver_version: None,
                        temperature_c: None,
                        power_draw_w: None,
                        power_limit_w: None,
                        pcie_max_speed_gts: g.max_speed,
                        pcie_max_width: g.max_width,
                        pcie_current_speed_gts: g.cur_speed,
                        pcie_current_width: g.cur_width,
                        pcie_max_bw_gbs,
                    }
                }
            }
            "0x1002" => GpuProfile {
                index: idx,
                bus_id: g.bus_id.clone(),
                vendor_id: g.vendor_id,
                device_id: g.device_id.clone(),
                vendor_name: "AMD".into(),
                name: format!("AMD GPU ({} {})", g.bus_id, g.device_id),
                backend: GpuBackendKind::Rocm,
                cuda_usable: false,
                is_unified_memory: is_integrated,
                runtime_status: g.runtime_status,
                total_vram_mib: g.amd_vram_total_mib,
                free_vram_mib: round1((g.amd_vram_total_mib - g.amd_vram_used_mib).max(0.0)),
                used_vram_mib: g.amd_vram_used_mib,
                driver_version: None,
                temperature_c: None,
                power_draw_w: None,
                power_limit_w: None,
                pcie_max_speed_gts: g.max_speed,
                pcie_max_width: g.max_width,
                pcie_current_speed_gts: g.cur_speed,
                pcie_current_width: g.cur_width,
                pcie_max_bw_gbs,
            },
            "0x8086" => GpuProfile {
                index: idx,
                bus_id: g.bus_id.clone(),
                vendor_id: g.vendor_id,
                device_id: g.device_id.clone(),
                vendor_name: "Intel".into(),
                name: format!(
                    "Intel {}GPU ({} {})",
                    if is_integrated { "i" } else { "d" },
                    g.bus_id,
                    g.device_id
                ),
                backend: GpuBackendKind::Vulkan,
                cuda_usable: false,
                is_unified_memory: is_integrated,
                runtime_status: g.runtime_status,
                total_vram_mib: 0.0,
                free_vram_mib: 0.0,
                used_vram_mib: 0.0,
                driver_version: None,
                temperature_c: None,
                power_draw_w: None,
                power_limit_w: None,
                pcie_max_speed_gts: g.max_speed,
                pcie_max_width: g.max_width,
                pcie_current_speed_gts: g.cur_speed,
                pcie_current_width: g.cur_width,
                pcie_max_bw_gbs,
            },
            _ => GpuProfile {
                index: idx,
                bus_id: g.bus_id.clone(),
                vendor_id: g.vendor_id,
                device_id: g.device_id,
                vendor_name: "Other".into(),
                name: format!("PCI GPU ({})", g.bus_id),
                backend: GpuBackendKind::Unknown,
                cuda_usable: false,
                is_unified_memory: is_integrated,
                runtime_status: g.runtime_status,
                total_vram_mib: 0.0,
                free_vram_mib: 0.0,
                used_vram_mib: 0.0,
                driver_version: None,
                temperature_c: None,
                power_draw_w: None,
                power_limit_w: None,
                pcie_max_speed_gts: g.max_speed,
                pcie_max_width: g.max_width,
                pcie_current_speed_gts: g.cur_speed,
                pcie_current_width: g.cur_width,
                pcie_max_bw_gbs,
            },
        };
        out.push(profile);
    }

    out.sort_by(|a, b| {
        (!a.cuda_usable)
            .cmp(&(!b.cuda_usable))
            .then_with(|| a.is_unified_memory.cmp(&b.is_unified_memory))
            .then_with(|| a.bus_id.cmp(&b.bus_id))
    });
    for (idx, g) in out.iter_mut().enumerate() {
        g.index = idx;
    }
    out
}

pub fn gpu_vendor_summary(gpus: &[GpuProfile]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for g in gpus {
        set.insert(format!("{}:{:?}", g.vendor_name, g.backend));
    }
    set.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn separates_nvidia_d3cold_amd_and_intel_igpu_honestly_and_reads_max_pcie() {
        let tmp = TempDir::new().unwrap();
        let nv = tmp.path().join("0000:01:00.0");
        fs::create_dir_all(nv.join("power")).unwrap();
        fs::write(nv.join("vendor"), "0x10de\n").unwrap();
        fs::write(nv.join("device"), "0x25a0\n").unwrap();
        fs::write(nv.join("class"), "0x030000\n").unwrap();
        fs::write(nv.join("power/runtime_status"), "suspended\n").unwrap();
        fs::write(nv.join("max_link_speed"), "16.0 GT/s PCIe\n").unwrap();
        fs::write(nv.join("max_link_width"), "4\n").unwrap();
        fs::write(nv.join("current_link_speed"), "2.5 GT/s PCIe\n").unwrap();
        fs::write(nv.join("current_link_width"), "4\n").unwrap();

        let igpu = tmp.path().join("0000:00:02.0");
        fs::create_dir_all(igpu.join("power")).unwrap();
        fs::write(igpu.join("vendor"), "0x8086\n").unwrap();
        fs::write(igpu.join("device"), "0x9a49\n").unwrap();
        fs::write(igpu.join("class"), "0x030000\n").unwrap();
        fs::write(igpu.join("power/runtime_status"), "active\n").unwrap();

        let amd = tmp.path().join("0000:03:00.0");
        fs::create_dir_all(amd.join("power")).unwrap();
        fs::write(amd.join("vendor"), "0x1002\n").unwrap();
        fs::write(amd.join("device"), "0x744c\n").unwrap();
        fs::write(amd.join("class"), "0x030000\n").unwrap();
        fs::write(amd.join("power/runtime_status"), "active\n").unwrap();
        fs::write(amd.join("mem_info_vram_total"), "8589934592\n").unwrap();
        fs::write(amd.join("mem_info_vram_used"), "1073741824\n").unwrap();

        let gpus = discover_gpus_from(tmp.path(), false);
        assert_eq!(gpus.len(), 3);
        let nv_g = gpus.iter().find(|g| g.vendor_id == "0x10de").unwrap();
        assert_eq!(nv_g.backend, GpuBackendKind::Cuda);
        assert!(!nv_g.cuda_usable);
        assert_eq!(nv_g.pcie_max_speed_gts, 16.0);
        assert_eq!(nv_g.pcie_current_speed_gts, 2.5);
        assert!(nv_g.pcie_max_bw_gbs > 6.0);

        let intel_g = gpus.iter().find(|g| g.vendor_id == "0x8086").unwrap();
        assert_eq!(intel_g.backend, GpuBackendKind::Vulkan);
        assert!(!intel_g.cuda_usable);
        assert!(intel_g.is_unified_memory);

        let amd_g = gpus.iter().find(|g| g.vendor_id == "0x1002").unwrap();
        assert_eq!(amd_g.backend, GpuBackendKind::Rocm);
        assert!(!amd_g.cuda_usable);
        assert!((amd_g.total_vram_mib - 8192.0).abs() < 0.2);
        assert!((amd_g.free_vram_mib - 7168.0).abs() < 0.2);
    }
}
