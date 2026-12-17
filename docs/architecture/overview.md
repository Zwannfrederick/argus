# Architecture Overview

Zwaan Inference separates **control plane policy** from **native data plane execution** behind a backend-independent C99 ABI ([`include/zwaan_engine.h`](../../include/zwaan_engine.h)).

## Layer Responsibilities

1. **Consumer Interfaces**
   - `zwaan` CLI and `zwaand` OpenAI-compatible HTTP/SSE gateway (`rust/crates/argus-cli`, `rust/crates/argusd`)
   - `zwaan` zero-dependency Python SDK (`zwaan/client.py`)
   - Public C99 ABI (`include/zwaan_engine.h`) with versioned POD structs and opaque handles
2. **Control Plane (`rust/crates/argus-core`)**
   - Physical hardware discovery with PCI bus deduplication across CUDA/Vulkan/ROCm backends
   - GGUF metadata inspection and 5-regime memory/offload planning
   - Safe RAII Rust FFI wrapper (`Send + !Sync` contexts, atomic cancellation, borrowed logits lifetimes)
3. **Native Core & Runtime (`engine/`)**
   - `libzwaan_native_core.so`: GGUF loader & validation, `ArgusBufferPool` ownership tracking, `ResidencyController` mmap/page-cache management
   - `libzwaan_native_runtime.so`: Architecture descriptors, weight materialization (zero-copy CPU mmap + GPU offload), contiguous KV cache, graph execution (`Qwen2Runner`), byte-level BPE tokenizer
   - `libzwaan_native_engine.so`: All 35 C99 ABI symbols (`zwaan_*` + transition `argus_*`), zero `libllama` dependency
4. **Compute Substrate**
   - `libggml` (CUDA, CPU, Vulkan, HIP backends) treated as a replaceable compute kernel substrate rather than an architectural owner
5. **Temporary Reference Backend**
   - `libzwaan_engine.so` and patched `llama-server` act as transition coverage and differential correctness oracle until G4/G5 complete native parity

For deep legacy subsystem documentation (P3 layer-major MoE prefill, S1/K1 KV tiers, HEA split attention), see [`docs/architecture.md`](../architecture.md).
