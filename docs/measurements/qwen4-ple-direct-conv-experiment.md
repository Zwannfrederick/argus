# Qwen4 direct PLE convolution experiment

Backports [llama.cpp #34164](https://github.com/ggml-org/llama.cpp/pull/34164) (`d820375bd384e53ccbe9b454620eb344b2c03556`) over ARGUS `77b83de92f139894281a6a95a2aedcfc6b8dea29`, without changing the llama.cpp pin `1579b02545274244eb159d204218d8dfab37baf0`.

The Qwen4 PLE graph can replace im2col + matrix multiplication with direct depthwise convolution when the scheduler probe places it on the layer device. Otherwise it retains the original graph. The upstream CPU and Metal BF16 support changes and upstream backend tests are included. CUDA's direct op accepts F16/F32 kernel weights, not BF16; do not assume the CUDA path is taken with a given GGUF. No MTP policy, KV placement, or KAT-LoRA change.

## Verified here

- The upstream patch applies after the original ARGUS patch; the combined patch applies to, and reverses on, clean pinned source. SHA-256: `45624f0fbf77693f024d5810de68f41ba59345aa4c73c9976e92b2ababba5129`.
- CPU-only `llama` and `test-backend-ops` builds passed. `test-backend-ops test -b CPU -o CONV_2D_DW` passed 18/18.
- In 12 synthetic PLE-shaped CPU cases (4 taps, 1/7/32 channels, 1/2 sequences, dilation 1/3, 19 tokens), the direct path agreed with the full-precision activation reference within `2.39e-7` and the 7+12 chunked control within `1e-6`. It is **not** numerically identical to the stock CPU path: max absolute difference was `0.004674`. The stock path matched the reference that rounds the activations to BF16; the direct path uses F32 activations with BF16 kernel weights.

## Deployment gate

No GPU build, driver dispatch, full-model logits/tokens, MTP acceptance, or real latency/VRAM was measured. Keep this on the experiment branch until verified on the intended GGUF and hardware. A/B with identical GGUF hash, device placement, quantization, context, batch/ubatch, KV type and seeds, forcing each comparison to ingest the same actual short and long prompts (including a chunked prefill and cached continuation). Capture the op type/device to establish dispatch. First compare greedy tokens, logits and held-out task outputs with MTP disabled; then compare MTP acceptance with MTP enabled at the same draft length. Report TTFT/prefill, decode tok/s and p50/p95, peak VRAM/RAM; retain the stock branch when output quality or latency regresses.
