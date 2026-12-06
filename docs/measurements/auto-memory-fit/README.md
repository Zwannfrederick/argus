# Auto Memory Fit: first preflight experiment

Base: ARGUS `13b56289ae779700fe691681f422ff8c0b39d6ce`; no runtime defaults changed.
Enable `"memory_fit_preflight": true` in the ARGUS JSON config to test the new guard.
The existing planner keeps its known-architecture path. Before handing an unknown
GGUF layout to llama.cpp's upstream fit, the opt-in guard rejects model weights
that exceed host available RAM plus usable **discrete** VRAM after reserves. On
unified memory it does not add the same physical RAM twice. Unreadable GGUFs,
unknown RAM budget on the upstream fallback, and empty tensor inventory are
reported without guessing. The rejection gives the estimated minimum, budget,
and a smaller-quant alternative; it does not start a backend for the rejected
model or change the user's model, KV format, or context.

This is an intentionally narrow rejection gate, not proof a candidate that
passes will fit. KV/compute sizing for an unknown architecture is still upstream's
job. It does not introduce SSD streaming, storage throughput probing, or an
automatic context retry ladder. On a model switch, the existing service can
still restore the previous working backend. No new disk plan is inferred from
available storage.

Validation: the synthetic oversized GGUF has a sparse 1.2 TB logical payload
(an illustration of 2.4T parameters at 4 bits with no format overhead), with
a 32 GiB RAM / 4 GiB VRAM simulated budget. No actual oversized model is
downloaded or read. The current fallback emits a backend command for this
metadata; the opt-in version refuses. Smaller metadata still reaches upstream
fit without changes to fixed context and KV type; separate cases cover UMA and
missing telemetry. The managed-start test checks an instrumented executable
is not launched. This does not validate physical laptop performance.

## Real CPU baseline (not a 4 GB GPU benchmark)

Both llama-server binaries used upstream `1579b02545274244eb159d204218d8dfab37baf0`, with ARGUS's `argus.patch` applied only to the patched binary. ARGUS daemon was built from clean `13b5628`, not this experiment. Release CPU builds had `GGML_NATIVE=OFF`, OpenMP on, CUDA/HIP/Vulkan off. Machine: AMD EPYC 9V74, 9 available logical CPUs, ~9.7 GiB RAM.
Model: [ggml-org stories260K.gguf](https://huggingface.co/ggml-org/tiny-llamas/blob/6e091d8/stories260K.gguf), SHA-256 `047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b`.

Greedy, 32 completion tokens, realized prompts 15 and 69 tokens, five recorded runs per arm and prompt after warmup. Times are non-streaming HTTP round trip, not TTFT.

| Arm | Result | Short / longer median | Backend peak RSS |
|---|---|---|---|
| Stock default | Ready | 7.765 / 9.239 ms | 23,924 KiB |
| Stock explicit `--fit on` | Ready | 8.418 / 10.539 ms | 23,772 KiB |
| Stock `--fit off` (diagnostic) | Ready | 8.324 / 9.966 ms | 23,396 KiB |
| ARGUS default | Startup rejected: q4_0 block 32 does not divide K head dimension 8 | — | — |
| ARGUS CPU / 128 ctx / F16 KV / flash auto | Ready | 9.070 / 10.562 ms | 23,136 KiB |

The successful arms returned identical text hashes for 20 completions per prompt.
Stock defaults already enable fit, and all successful arms used F16 and an
effective 128-token slot. Stock used four slots and unified KV, ARGUS used one
slot and non-unified KV. Do not rank millisecond times across those setups or
extrapolate to 35B/GPU. ARGUS default emitted `-c 131072 -ctk q4_0 -ctv q4_0 -fa on`;
the measured error is KV shape compatibility, not lack of RAM. This branch does
not silently substitute F16 or elect a lower context.

Run [benchmark.py](benchmark.py) with a dedicated Linux work directory:
`python benchmark.py ROOT --replicates 5`. Put the verified GGUF at
`ROOT/stories260K.gguf`, CPU servers at `ROOT/stock/build/bin/llama-server` and
`ROOT/patched/build-cpu-portable/bin/llama-server`, clean ARGUS source at
`ROOT/argus`, and the daemon at `ROOT/rust-target/debug/argusd` (or pass
`--argusd`). It writes local logs and raw results. Inspect and redact paths
before sharing those files.

## Test record

- `cargo test --locked -p argus-core`: 29 tests passed.
- `cargo test --locked -p argusd --test hardening_integration`: 2 tests passed, including positive-control backend spawn on the legacy path.
- `cargo check --locked --workspace`: passed.
- `argus plan` with simulated 4 GiB VRAM and 32 GiB RAM: the synthetic excessive layout failed with a reason and the genuine tiny fixture passed planning in its compatible F16 config. Neither invocation starts the backend. No 3050 Ti run or measured SSD streaming.
