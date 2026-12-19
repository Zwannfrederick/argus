# Troubleshooting

## Native Engine Cannot Locate `libzwaan_native_engine.so`

`--engine-backend native` strictly refuses to fall back to `libzwaan_engine.so` or `llama-server`.
Set the explicit library path or add its directory to `LD_LIBRARY_PATH`:

```bash
export ZWAAN_NATIVE_ENGINE_LIB=/path/to/libzwaan_native_engine.so
export LD_LIBRARY_PATH=/path/to/dir-with-libggml:$LD_LIBRARY_PATH
```

## `ZWAAN_STATUS_UNSUPPORTED` on Native Backend

The native runtime currently validates and executes **Qwen2 dense** (`F16`, `Q4_0`, `Q4_K_M`) GGUF models (single-sequence and static single-graph batched multi-sequence execution; continuous batching and paged KV are not yet implemented). For Gemma 4, Qwen4, or other architectures prior to native G4 support, use the temporary reference backend (`--engine-backend reference`).

## Admission Rejected Before Model Load

Zwaan checks free VRAM, host `MemAvailable`, swap, cgroup limits, and Linux PSI before allocating large buffers.
Inspect the rejection reason with:

```bash
zwaan plan --model /path/to/model.gguf
```

Common fixes:
- Lower context length (`--num-ctx 8192` or `--num-ctx auto`).
- Use quantized KV (`--kv-cache-type q8_0` or `q4_0`) on constrained 4 GB GPUs.
- Close GPU desktop consumers before large loads.

## Legacy ARGUS Config Not Picked Up?

`zwaan` automatically reuses `~/.argus_runtime` when `~/.config/zwaan` does not yet exist and never deletes or moves legacy files. If both exist, `~/.config/zwaan` takes precedence unless `ZWAAN_RUNTIME_DIR` or `ARGUS_RUNTIME_DIR` is explicitly set.

## Unsupported Platform / Source-Only `pip install`

Prebuilt native wheels target **Linux `x86_64`**. On macOS, Windows, or Linux ARM64, `pip install zwaan-inference` falls back to the source distribution (installing the pure-Python `ZwaanClient` HTTP/SSE SDK only); calling `NativeEngine()` or `zwaan` will report that prebuilt native binaries are unavailable on your host. Build from source on supported toolchains or point `ZwaanClient` at a remote `zwaand` instance.

## CUDA Not Detected in a CUDA Wheel

Zwaan wheels never redistribute proprietary NVIDIA CUDA runtime libraries (`libcudart`, `libcublas`, `libcublasLt`). On a Linux `x86_64` CUDA wheel, make sure either the system CUDA toolkit (`/usr/local/cuda/lib64` or `/opt/cuda/lib64`) or NVIDIA's official PyPI runtime packages (`pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12`) are available. If no CUDA runtime or GPU is present, Zwaan falls back cleanly to CPU without crashing.

## Diagnostics Snapshot & Privacy-Friendly Hardware Report

```bash
zwaan doctor --json
zwaan bench --share --hardware-only --markdown   # Local-only anonymized report (never uploads)
```
