# Quickstart

## Prerequisites

- Linux `x86_64` (tested primary environment)
- Rust `stable` (`cargo`, `rustc`) for `zwaan` CLI and `zwaand` daemon
- CMake `>= 3.18` and C++17 compiler (`g++` or `clang++`) for native shared libraries
- Optional: CUDA toolkit for GPU execution, Python `>= 3.10` for the stdlib SDK

## 1. Build and Install `zwaan` & `zwaand`

```bash
cargo build --manifest-path rust/Cargo.toml --release --bins
./scripts/install_zwaan.sh
```

Verify installation:

```bash
zwaan version
zwaan doctor --json
```

## 2. Preview Placement for Any GGUF Model

Before loading a model, inspect how Zwaan plans VRAM, host RAM, KV cache, and MoE offload on your machine:

```bash
zwaan plan --model /path/to/model.gguf
```

## 3. Native In-Process Execution (Zero `libllama`)

Supported architectures on the native backend currently include **Qwen2 dense** (`F16`, `Q4_0`, `Q4_K_M`).

1. Build `libzwaan_native_{core,runtime,engine}.so` (see [Building from Source](../installation/building-from-source.md)).
2. Point `ZWAAN_NATIVE_ENGINE_LIB` at `libzwaan_native_engine.so` (or place it beside `zwaan`).
3. Run:

```bash
zwaan chat --engine inprocess --engine-backend native --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

## 4. Start the OpenAI-Compatible Daemon

```bash
zwaan start --model /path/to/model.gguf --num-ctx auto
```

Query the running daemon:

```bash
curl -s http://127.0.0.1:8090/health
```

Or use the zero-dependency Python client:

```python
from zwaan import ZwaanClient

client = ZwaanClient("http://127.0.0.1:8090")
print(client.status())
```

## Systemd User Service (Optional)

```bash
install -Dm644 scripts/systemd/zwaand.service ~/.config/systemd/user/zwaand.service
systemctl --user daemon-reload
systemctl --user enable --now zwaand.service
```
