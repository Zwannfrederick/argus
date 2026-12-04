# ARGUS v2.4.0 — AMD Instinct MI300X (ROCm / HIP Wave64) Verification Plan

> [!IMPORTANT]
> **Current Status:** `COMPILE_VERIFIED / HW_PENDING` (`[DOĞRULANDI]` for `rocm/dev-ubuntu-24.04:6.3.3` `hipcc` compilation targeting `gfx942` Wave64 & `gfx1100` Wave32; `[TEST EDİLMEDİ]` for physical GPU execution).
> **Release Gate:** ROCm **MUST NOT** be declared production-ready until Gates G1–G6 below pass on physical AMD hardware with measured artifacts committed under `docs/measurements/rocm-mi300x-YYYY-MM-DD/`. Zero paid instances are provisioned automatically.

## Harness & Entry Point

- Headless SSH/local harness: [rocm_headless_bench.sh](file:///home/zwannfrederick/Masaüstü/Sektor/Coding/mamba%20fix/scripts/rocm_headless_bench.sh)
- Remote build script: [build_backend.sh](file:///home/zwannfrederick/Masaüstü/Sektor/Coding/mamba%20fix/scripts/build_backend.sh)
- Container reference: [Dockerfile.rocm](file:///home/zwannfrederick/Masaüstü/Sektor/Coding/mamba%20fix/docker/Dockerfile.rocm)
- Invocation (once free AMD Developer Cloud credits or SSH MI300X host are active):
  ```bash
  ./scripts/rocm_headless_bench.sh \
    --ssh root@<mi300x-ip> \
    --model /workspace/models/Qwen4-35B-A3B-Q4_K_M.gguf \
    --mtp-model /workspace/models/mtp-Qwen4-35B-A3B-Q4_K_M.gguf \
    --amdgpu-targets gfx942
  ```
- **Cost-safety rule:** Immediately **Destroy** (not merely Power Off) any AMD Developer Cloud Droplet once `scp` completes artifact retrieval.

## Verification Gates (G1–G6)

| Gate | Target Subsystem | Exact Verification Method | Pass Criteria |
|---|---|---|---|
| **G1** | ROCm Runtime & Discovery | `rocm-smi`, `rocminfo`, `argus doctor --json`, `/props["argus"]["backend"]` | `gfx942` (`Wavefront Size: 64`) detected; `argus-core` `providers.rs` parses `rocm-smi` VRAM accurately; `/props["argus"]["backend"] == "rocm"`; zero silent CPU fallback. |
| **G2** | Wave64 Kernel Correctness | Compile & run `ggml_cuda_external.cu` + `ggml_split_attention.cu` (`ARGUS_WARP_SIZE=64`, 64-bit ballot/shfl mask via `argus_gpu_runtime.h`) on `gfx942` | Zero HIP illegal memory access or warp-mask truncation; bit-exact greedy (`temp=0, seed=42`) SHA256 parity across Stock upstream, ARGUS-disabled, ARGUS R3 Full-GPU, and forced-hetero S1+P3 arms. |
| **G3** | Memory Transfer (H2D/D2H) | `ARGUS_DECODE_PROFILE=2` telemetry during forced-hetero (`-ncmoe 8`) + full-GPU runs | `hipHostMalloc` pinned transfers succeed cleanly; `h2d_copy_us`, `d2h_copy_us`, `logits_d2h_hw_us` non-zero and bounded; zero HIP async event ring overflow (`event_ring_overflows == 0`). |
| **G4** | S1 Host KV Mirror on HIP | Force `-nkvo` + `ARGUS_AUTO=1` on `Qwen4-35B-A3B` (`ctx=32768`) | `kv_mirror_cells > 0` in `/props["argus"]`; mirror refresh on slot restore passes; 100% greedy token parity vs GPU-resident KV; zero VRAM leak on repeated requests. |
| **G5** | P3 Double-Buffered DMA Prefill | Force `-ncmoe 8` + `ARGUS_AUTO=1` + `ARGUS_P3_BUFFERS=2` (`pp@4096`) | `p3_ready == true`; async HIP copy stream overlaps compute without deadlock; prefill throughput improves over single-buffer / non-P3 CPU-MoE baseline; greedy parity matches G2. |
| **G6** | R3 Full-GPU Execution (Default MI300X Path) | `argus plan --device rocm` selects `R3HighFullFit` (`n_cpu_moe=0`, `kv_offload=true`, `p3_buffers=0`, `use_libargus_auto=false`) | 3-arm A/B/A (`Stock` vs `ARGUS-disabled` vs `ARGUS Auto`) shows zero regression (`>= 0.98×` stock); MTP OFF vs Fixed (`n=1..6`) vs Adaptive MTP measured on HBM3 across 5 workloads; `128K` context + `-np 4` concurrent cancel + KV isolation PASS. |

## Expected Artifacts After Physical Execution

All raw evidence pulled to `docs/measurements/rocm-mi300x-YYYY-MM-DD/`:
- `rocm_smi.json`, `rocminfo_summary.txt`, `hipcc_version.txt`
- `argus_doctor.json`, `argus_plan_r3.json`
- `rocm_mi300x_validation.json` + per-arm server logs (`*.log`)
- Updated hardware status table promoting ROCm from `COMPILE_VERIFIED / HW_PENDING` to `HW_VERIFIED` **only** if G1–G6 all pass.
