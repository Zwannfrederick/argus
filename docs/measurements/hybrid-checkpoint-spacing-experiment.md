# Hybrid-model prompt checkpoint spacing experiment

Backport [llama.cpp #34101](https://github.com/ggml-org/llama.cpp/pull/34101) (`882eca0e008e73a3f475e86416c10d59c6c0ca90`) to ARGUS base `77b83de9`, keeping pin `1579b02545274244eb159d204218d8dfab37baf0`. The code change affects server prompt checkpoint retention, not KV precision/placement, KAT-LoRA, or the MTP controller. The experiment is separate from the CUDA HC-post and Q8_0 branches.

Hybrid models such as Qwen4 can keep full recurrent-state checkpoints for many turns. The backport drops nearby old checkpoints sooner, keeping the oldest, the recent window and current-task checkpoints in the thinning pass. The existing hard cap still applies. The intended gain is more cached conversations at the same prompt-cache budget and less re-prefill; an older edit can instead need more recomputation.

## Verified

On clean pinned source: the base and standalone patches checked and applied separately; the combined patch checked, applied and reversed cleanly; its resulting server source was byte-identical to sequential application. Combined SHA-256: `c89e1461fcae2d461c4f8a86b08a3e11fdbd04d2d8d066542190c8f9018cd5e3`. Six assertions using the extracted old and new loops passed in a standalone C++17 fixture: baseline dense-history retention, patched thinning, recent/oldest preservation, current-task preservation, empty storage and one checkpoint. This does not compile or exercise the real server.

## Acceptance on the target build

Use separate base and experiment servers with the same GGUF, seed, prompt-cache RAM, slot count, checkpoint spacing and memory placement. With MTP off, alternate several conversations long enough to reach prompt-cache pressure. Compare restored/reprocessed token counts, cache evictions/restarts, peak resident RAM/VRAM, TTFT and latency tails. Record actual prompt lengths. Compare deterministic output and inspect any divergence, include a recent edit/regeneration and an older edit, and check cross-slot isolation. Repeat with identical MTP settings if relevant, tracking accepted/proposed tokens. This branch has no measured ARGUS memory/speed or output-parity claim.
