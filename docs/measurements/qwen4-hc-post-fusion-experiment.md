# Qwen4 experimental CUDA/HIP HC-post fusion

This branch adds only the three CUDA/HIP source hunks from
[llama.cpp #33707](https://github.com/ggml-org/llama.cpp/pull/33707)
(`a8fd0643e0cb8055f97a0136e67e259b024606d8`) to the ARGUS integration
patch. The llama.cpp pin remains `1579b02545274244eb159d204218d8dfab37baf0`.
No change to Gemma KAT routing, KV, GGUF, or the MTP controller is intended.
The new match is for the three-op HC post gate in converted `qwen4exp`
checkpoints with merged `w_down_inject`.

## Verified here

On a clean copy of the pinned upstream tree, the normal ARGUS patch and
the added hunks applied separately. The combined patch also passed
`git apply --check`, applied in one pass, and passed
`git apply --reverse --check`. Combined patch SHA-256:
`12e402525e61b719790f37967989a8e90b0d5cd3c960e6a338fc30a27533512a`.

This environment had no CUDA compiler or GPU. No CUDA build, token/quality
parity, or speed gain was measured here. Upstream reports 19/19 HC-post
backend tests on AMD Instinct MI308X, not on an RTX 3050 Ti.

## Local A/B gate

1. Use separate clean llama.cpp checkouts/build directories for base
   `77b83de9` and this branch; both use the same pin. Build CUDA for
   architecture 86 with identical options.
2. Run `test-backend-ops test -b CUDA0 -o DSV4_HC_POST` on both. Then run
   fixed-seed greedy Qwen4 completions (same GGUF hash, KV type, allocated
   context, placements, prompts and output length). Compare exact token IDs;
   if they drift, record first divergence and inspect per-token logits and
   task outputs before recommending integration.
3. Start with MTP off to isolate the fusion; repeat with the same MTP
   config on both arms, logging accepted/proposed tokens. Record actual
   prompt token counts, TTFT, decode p50/p95, and peak VRAM. A CUDA trace
   can confirm whether the matched graph reduced kernel launches. Do not
   attribute changes to MTP acceptance unless measured. No speed claim
   without matched hardware runs.
