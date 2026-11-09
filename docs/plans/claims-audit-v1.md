# Claims audit for v1.0 (2026-11-09)

Rule for 1.0: a claim stays in README/docs only if it is measured on the current code, on
this machine (RTX 3050 Ti Laptop 4 GB, PCIe Gen3 x4, i5-11300H, 31 GB RAM), under the
configuration the launcher actually ships, or it is labelled with the configuration it
was measured under. Labels: **[OK]** current and reproducible, **[STALE]** measured on code
that has since changed, **[NARROW]** true only for a configuration we do not ship or a model
we do not run, **[CONFLICT]** contradicted by a newer measurement, **[NONE]** no evidence.

## The finding that reframes the README

The shipped launcher runs Qwen3.6-35B-A3B at 128K with a **q4_0 KV cache that fits in VRAM
natively** (10 full-attention layers, ~720 MiB at 128K). It never passes `-nkvo`, so the
v0.8 KV tiers (K1 CPU attention, S1 GPU mirror, C1) are **not on the shipped path at all**.
Measured 2026-11-09 at 85,398 filled tokens: prefill 186 s (P3 + coalesce), decode
14.8–15.7 tok/s, needle found, no `ARGUS KV tiers` / `ARGUS S1` line in the log
(`docs/measurements/kv-mirror-2026-11-09/`). What ARGUS does on the shipped path is MoE
weight scheduling (P3 layer-major prefill, coalesced passes, `ncmoe` planning, page-cache
warming, `MADV_*` policy). The headline "6x decode at 128K vs stock" compares against
stock `-nkvo` with **f16** KV; with q4_0 KV stock does not need `-nkvo` at 128K.

## README claims

| # | Claim (README location) | Label | Evidence / reason | Action |
|---|---|---|---|---|
| 1 | Tagline: "outperforming host-offloaded baselines in both prefill and decode" | NARROW | true vs stock `-nkvo` f16; shipped config is not host-offloaded KV | rewrite around what the shipped path does |
| 2 | Status bullet "Heterogeneous scheduler": 32K compute buffer -80–85 %, prefill 431.93 tok/s (+49.1 %), decode 2.01x under pressure, 14.50–21.93 tok/s warm; 64K 100 % mirror | STALE + NARROW | `hetero_architecture_report.md` (2026-10-27), MTP GGUF, `-nkvo`; mixes pressure and warm runs in one sentence; predates P3 coalesce | remeasure on shipped config or drop |
| 3 | 64K/128K decode 6.6x / 6.0x vs stock `-nkvo` (12.31 vs 1.86, 6.18 vs 1.02 tok/s), "stock GPU KV cannot start" | NARROW | M1 report, f16 KV. With q4_0 KV stock fits 128K | keep only with "f16 KV, `-nkvo`" stated, and add the q4_0 native number |
| 4 | P3 prefill 1.93x (32K) / 1.86x (64K) | STALE | P3 report 2026-09-28; coalesce (bbb661d) changed prefill since | remeasure 32K/64K/128K on current code |
| 5 | "128K live P3 run Not measured" | CONFLICT | 85K live P3 measured today (186 s) | replace with the measurement |
| 6 | C1 + E1 on Qwen2.5-0.5B: 7.57x decode, 175.45 tok/s, -59.4 % host KV RAM | NARROW | 0.5B model, 8K, not the shipped model | move to a "component results" section with the model named, or drop |
| 7 | K1 synthetic kernel 9.9–10.1x, K1+E1 62.8x / 44.9x | NARROW | synthetic tensors without QK-Norm; E1 is approximate and off by default | keep exact K1 kernel numbers labelled synthetic; drop E1 speedups from headline |
| 8 | v0.7 direct-disk paged KV: prefill 1.29x/1.36x stock's time, decode 55.6/48.2 vs 37.5 tok/s | NARROW | 0.5B, 4K; path not used by the launcher; prefill is *slower* than stock | decide: prune path (see below) or label |
| 9 | Status table rows for K1/S1 exactness within 2e-6 | OK | `test_ggml_split_attention.cpp`, `test_ggml_decode_attention.cpp` pass today (2026-11-09) | keep; add quantized-mirror bit-identity |
| 10 | "Python 375 passed, 27 skipped" | STALE | today 357 passed before the HF removal; recount after it | update to the number from the release run |
| 11 | Known limit: prompts under 128 tokens run experts on CPU | CHECK | prod log shows a 31-token prompt in P3 (25 s) | verify P3 min-token behaviour, then fix text or code |
| 12 | Architecture "S1 F16 mirror" | STALE | mirror is now the host's q8_0/q4_0 blocks (bit-identical output) | update once the mirror change lands |
| 13 | Roadmap section (v0.8 current, Next: 128K P3, Gemma/UI-Mate) | STALE | superseded by the 1.0 plan | replace |
| 14 | E1/Multipole ablation table (8 modes × 2 contexts) | NARROW | approximate, off by default, quality cost (Top-r raises max logit error 1.06 → 2.44) | move out of README into the measurement folder |

## Pruning candidates (opt-in, off by default, no proven benefit on the shipped path)

| Feature | Evidence | Proposal |
|---|---|---|
| `ARGUS_TOP_R` | slower and less accurate on QK-Norm models (own report) | delete |
| `ARGUS_MOE_CACHE` hot-expert cache | +2.3 % at 32K, -3 % at 8K, needs raised `ulimit -l` (7 MiB pinned otherwise) | delete |
| E1 / Multipole approximate skipping | approximate; only pays on CPU K1, which the shipped path does not use | keep as experiment behind its flag, out of README headline — or delete |
| v0.7 direct-disk paged KV (`ARGUS_KV_DIR`, `host-kv.patch`/`cuda-kv.patch` paths) | not used by the launcher; prefill slower than stock | needs a dependency check against `v08-kv.patch` before deciding |
| HuggingFace path, torch extension, vLLM/Ollama adapters | — | **removed 2026-11-09** |

## Open measurement items before the README rewrite

1. Shipped config, current code: 32K / 64K / 128K filled — prefill, decode, needle.
2. Stock llama.cpp (same rev, same flags minus ARGUS) on the same config — the honest baseline.
3. Quantized vs F16 S1 mirror under `-nkvo` (running 2026-11-09).
