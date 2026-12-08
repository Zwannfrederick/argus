# Qwen4 CUDA sparse Q8_0 decode experiment

This isolated branch backports the two CUDA file diffs of [llama.cpp #33682](https://github.com/ggml-org/llama.cpp/pull/33682) (`9b2d8001a3c9a1451e5de7cc480833801b8f4b82`) onto ARGUS main `77b83de9`. The llama.cpp pin remains `1579b02545274244eb159d204218d8dfab37baf0`. The earlier HC-post fusion experiment is not included.

For eligible Qwen4 QSA Flash Attention decode on CUDA, Q8_0 K/V can take the sparse MMA path instead of scanning the whole cache. F16 already had a sparse route; Q4_0 is not enabled by this change. This is not an MTP algorithm change or a Gemma KAT-LoRA change. Actual benefit requires eligible CUDA-resident attention and should not be inferred for ARGUS CPU/RAM KV fallback or for a short prompt in a big allocation. The upstream guard for multiple separate K/V streams is retained.

## Verified

Downloaded the clean pinned llama.cpp source. Standalone patch check, combined ARGUS patch check, one-pass application, and reverse check passed. Combined patch SHA-256: `dfd6491cc8fa3d69cbee4d4b260f3aecfaa4d1c0d91ebf0f04d372a0653b525b`. No CUDA compiler or GPU here; no CUDA build, numerical comparison, or laptop speed measurement was run.

## Local acceptance checks

1. Build CUDA SM86 in separate clean directories from the base and this branch, with identical flags. Run `test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT`; additionally exercise two concurrent sequences on split K/V streams (`--no-kv-unified`).
2. Run matched Qwen4-35B-A3B A/B with the same GGUF hash, placement, prompt/batch, context allocation, and `-fa on -ctk q8_0 -ctv q8_0` in both arms. Pick the longest **actual** prompt that fits both arms on the 3050 Ti. Recheck actual placement and peak VRAM, including any scratch allocation. For a negative control, retest Q4_0 under the same settings; do not conflate quantization with this patch.
3. Start with MTP off; then repeat with identical MTP options if they fit, collecting accepted/proposed counts. Compare greedy token IDs and, if they diverge, inspect first differing logits and held-out task outputs before integration. Record TTFT, decode tok/s and latency p50/p95 from repeated runs, plus actual prompt length and peak VRAM/RAM. Confirm sparse dispatch with a CUDA trace where possible.
