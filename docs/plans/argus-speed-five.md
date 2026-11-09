# ARGUS speed work: five items (2026-11-09)

User asked for all of them. Order is cheapest-first; every item ends with a
before/after measurement on this laptop (RTX 3050 Ti 4 GB, PCIe Gen3 x4
3.14 GB/s, 31 GB RAM), GPU idle, MCP indexers SIGSTOPped.

| # | Item | Where | Expected gain | Cost / risk |
|---|------|-------|---------------|-------------|
| 1 | MTP / speculative decode A/B | config only (`spec_type`, model) | decode, unknown until measured | heretic model has no MTP head; switching model changes behaviour |
| 2 | Prefix / session KV never re-prefilled: wire `--slot-save-path`, save on idle, restore on resume | `argus_cache/adapters/llama_server.py`, Studio | 5K prefix 18 s -> ~0 on resume | disk-light rule: throttled writes, no decode-path reads |
| 3 | S1 mirror kept quantized (q8_0/q4_0) instead of F16 | `ggml_kv_tiers.cpp:52`, `ggml_split_attention.cu` (`decode_graph`, `dequant_mirror_kernel`, `tier_append`), E1/multipole | 128K fully in VRAM (F16 2560 MiB -> q4_0 ~720 MiB); decode at 128K | large CUDA change; bit-exact vs host values |
| 4 | P3 expert copies async + double buffered | `ggml_layer_prefill.cpp:410` (`argus_expert_cache_load`) | prefill: ~33 % ceiling at 5K, ~8 % at 32K (0.15 s copy/layer) | +1 layer of VRAM (~464 MiB) while mirrors are detached |
| 5 | Lossy experts (Q4_K -> IQ3/Q3_K) | new GGUF via `llama-quantize --tensor-type` | ~25 % less expert traffic (PCIe prefill, RAM decode) | quality: needle + perplexity + task eval before adopting |

Corrections to the external analysis this plan came from: the link is Gen3 x4
(not Gen4); the "25 % idle link" figure predates P3; S1 attention is 6–20 % of
a 32K decode step, so item 3's value is capacity at 128K, not 2x decode.

## Item 1 result (2026-11-09, `docs/measurements/speculative-ab-2026-11-09/`)

32K ctx, 384 tokens, temp 0, first run of each pair (the second run repeats the
first's text, which inflates ngram acceptance to ~100 %, an artifact):

| config | code tok/s | prose tok/s |
|---|---|---|
| MTP GGUF Q4_K_M, spec none | 24.6 | 25.0 |
| MTP GGUF, draft-mtp n2 | 30.3 (acc 79 %) | 23.5 (acc 48 %) |
| MTP GGUF, ngram-mod | 24.7 | 25.0 |
| heretic Q4_K_S, spec none | 29.3 | 28.7 |
| heretic Q4_K_S, ngram-mod (prod) | 29.3 | 29.1 |

Verdict: keep heretic + ngram-mod. MTP beats it only on code by ~3 % and loses
~20 % on prose; at 128K `draft-mtp` does not even fit (225 MiB cudaMalloc OOM)
and the MTP GGUF also loses P3 there (free 384 MiB < 754 MiB). Revisit after
item 3 frees VRAM. Caveat: the MCP-indexer SIGSTOP failed in this run (zsh did
not split `$PIDS`; use `${=PIDS}`), so indexers were live.

## Incremental prefill finding (2026-11-09, scratchpad `batch_ab.py`)

Prod config (heretic, 128K, ngram-mod), desktop apps closed, indexers stopped:

| step | tokens | s | tok/s | majflt | disk read |
|---|---|---|---|---|---|
| cold | 4985 | 18.9 | 264 | 0 | 0 |
| incremental | 462 | 6.7 | 69 | 0 | 0 |
| incremental | 997 | 13.4 | 75 | 0 | 0 |

Identical with `-b 2048` and `-b 131072` (n_batch is not the cause) and with
zero major faults (RAM is not the cause while apps are closed). Cause: the
server splits every prompt for hybrid-model checkpoints
(`tools/server/server-context.cpp:3550-3580`: at the last user message start,
at end-(4+n_ubatch), at end-4), and every split >= P3 min tokens is a full P3
pass that moves all 40 layers' experts (~17.4 GB, ~6 s) over PCIe. 997 tokens =
481 + 512 + 4 = two passes; a chat turn can be three.

Done: `integrations/llama.cpp/p3-coalesce.patch` + launcher sets
`ARGUS_P3_COALESCE=1` (`docs/measurements/p3-coalesce-2026-11-09/`). P3 passes
10 -> 6 for the same workload; cold 4985 tok 19.0 -> 13.1 s, +997 tok
13.4 -> 7.5 s, 7K chat turn 22.2 -> 16.1 s, chat turn +1060 tok 13.6 -> 7.6 s;
prompt_n per turn identical (prefix reuse intact). Not yet measured: editing
the last message / regenerate, where fewer checkpoints may cost a re-prefill.

Status lives in the measurement folders each item writes; update this table
as items land.

## Handoff 2026-11-09 night (1.0 track)

Done and committed: P3 coalesce (bbb661d), Ollama removed (dfcadf2), quantized S1 mirror
(48a1605), HF path removed (49e4f60), E1/Top-r/hot-expert removed + patches regenerated
(421d71d). In the working tree, to commit once the fresh build passes: v0.7 disk KV removed
(csrc, fork hooks, ggml-cpu accumulate, CUDA hook buffer param), one `argus.patch` replaces
host-kv/cuda-kv/v08-kv/p3-coalesce (verified: upstream 54315813 + argus.patch == fork, 20
files), mirror arena sized by `ggml_backend_buft_get_alloc_size` (q4_0 mirror crashed on
d=64 models), quantized-mirror stride check relaxed to 2 bytes, new end-to-end test
`tests/cpp/test_llama_kv_tiers.cpp` + `tests/test_native_libargus.py` (13 passed), CI job
`llama-cpp-patch-build`.

Open verification items:
- Mutation test: skipping `argus_kv_mirror_refresh` (or every host->mirror sync) did not
  change the end-to-end test's logits, although S1 kernels do run. Either another path keeps
  the mirror consistent or the schedule cannot expose staleness. Unexplained; report as risk.
- The earlier 4.66e-07 split-test error came from a libllama build whose inputs are gone;
  old and new sources give bit-identical outputs with harness and with CMake flags.

Next: README + README_TR + integrations/llama.cpp/README.md rewritten around the shipped path
(native GPU KV + P3 + coalesce; tiers only when KV does not fit), claims audit applied,
fresh 32K/64K/128K numbers; then release. Qwen3.8-27B DFlash2/DSpine smoke test after.
