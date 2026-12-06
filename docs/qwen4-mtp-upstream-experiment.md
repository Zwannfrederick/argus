# Qwen4 MTP upstream backport experiment

The default ARGUS build and runtime are unchanged. To produce a separate test build:

```bash
bash scripts/build_qwen4_mtp_experiment.sh cpu --profile portable
# On the 3050 Ti, use the installed CUDA toolkit and build for sm_86:
ARGUS_CUDA_ARCH=86 bash scripts/build_qwen4_mtp_experiment.sh cuda --profile portable
```

The wrapper starts from ARGUS's pinned llama.cpp revision (`1579b025`),
applies upstream [projection batching](https://github.com/ggml-org/llama.cpp/pull/33702)
and [full-width draft RMS normalization](https://github.com/ggml-org/llama.cpp/pull/33778),
then uses the existing ARGUS builder. Each invocation creates a separate directory
under `scratch/llama.cpp-qwen4-mtp.*`, prints its path, and leaves it available for inspection.
The wrapper ignores `ARGUS_BUILD_DIR` so the experiment cannot replace a stock binary.
Point only a separate test invocation/profile at the generated server. No GGUF
re-conversion is needed by these two upstream commits.

### Acceptance test on the target laptop

Keep the same model shards, draft artifacts, context allocation, placement,
prompt/template, sampling (greedy), and generation limits. Record the main build
with MTP off as the local baseline (~20 tok/s reported), then compare these pairs:

1. Main vs experimental binary, both MTP off: identical greedy output, no material
   regression in prefill, decode, p95 latency, or peak host/GPU memory.
2. Main vs experimental binary with explicit MTP and default expert count: compare
   identical greedy target tokens, accepted draft tokens / proposed tokens, accepted
   span, prompt/first-token time, end-to-end p95, and peak memory. Hold the draft
   depth fixed in each round; compare depths 1–3 separately, if supported.
3. Compare the best experimental MTP setting to that same binary with MTP off, using
   interleaved repeats of short chat and long document/table prompts.

Do not combine low-K with MTP in this experiment. The wrapper does not enable
MTP or change the existing runtime guard. A CPU build verifies integration, not
CUDA performance, draft acceptance, or model parity.
