# Troubleshooting

## Native Engine Cannot Locate `libzwaan_native_engine.so`

`--engine-backend native` strictly refuses to fall back to `libzwaan_engine.so` or `llama-server`.
Set the explicit library path or add its directory to `LD_LIBRARY_PATH`:

```bash
export ZWAAN_NATIVE_ENGINE_LIB=/path/to/libzwaan_native_engine.so
export LD_LIBRARY_PATH=/path/to/dir-with-libggml:$LD_LIBRARY_PATH
```

## `ZWAAN_STATUS_UNSUPPORTED` on Native Backend

The native runtime currently validates and executes **Qwen2 dense** GGUF models. For Gemma 4, Qwen4, or other architectures during the G4 transition, use the reference backend (`--engine-backend reference`).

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

## Diagnostics Snapshot

```bash
zwaan doctor --json
```
