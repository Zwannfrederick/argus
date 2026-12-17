# G0.1 — Qwen4-35B-A3B P3 Numerical Divergence Root-Cause Audit

**Date:** 2026-12-17  
**Branch:** `faz0/engine-pivot` (baseline HEAD `2f3121c`)  
**Hardware:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (4,096 MiB VRAM), 32 GiB host RAM  
**Model:** `Qwen4-35B-A3B-Q4_K_M` (`40` layers: `30` DeltaNet recurrent + `10` QSA sparse-indexer attention, `hc=4`, `PLE` on layer `1`, `ncmoe=40`, `q8_0` GPU KV, FlashAttention ON)

## 1. Objective

Isolate the root cause of the numerical divergence previously observed in `qwen4_p3_correctness_v3`:
- `ubatch_exact_512` (`513 = 512 + 1` tokens): `first_max_abs_prob_diff = 0.0276`, `matched_steps_max_logprob_diff = 1.5486`
- `ubatch_plus_tail_525` (`525 = 512 + 13` tokens): `first_max_abs_prob_diff = 0.0442`, `matched_steps_max_logprob_diff = 4.0573`
- `ubatch_2x_1024` / `multifact_1800` / `long_needle_7389`: `first_max_abs_logprob_diff = 0.0305–0.0349`

Determine whether this stems from a state/graph execution bug (KV, DeltaNet, QSA `kpool`, PLE, or ubatch boundary) or from backend kernel floating-point differences.

## 2. Controlled Differential Matrix (`[VERIFIED]`)

Every mode ran in an isolated process via a native C++ `libllama` harness capturing `cb_eval` per-layer tensors (`hc_init`, `ple_embd`, `ple_conv_out-1`, `indexer_k/score/top_k/sel`, `ffn_out-il`, `l_last-il`, `result_norm`), full post-prefill sequence state (`llama_state_seq_get_data`), full-vocabulary step-0 logits, and 32 greedy decode steps.

| Comparison | Prompt / Split | Step-0 `max_abs_logit` | Step-0 `max_abs_prob` | Step-0 `top10 logprob` | 32-step Match & Max `logprob` | Post-Prefill State Diff |
|---|---|---|---|---|---|---|
| **GPU-vs-GPU Isolated (`G_auto1` vs `H`, `ARGUS_AUTO=1`, P3 OFF vs ON)** | `1024 = 512+512`, `last_n_logits=64` | **`0.000000`** | **`0.000000`** | **`0.000000`** | **`32/32`, `0.000000`** | **`0 / 80,135,308 B` (`0.000%`, byte-exact)** |
| **GPU-vs-GPU Prefill (`G` `AUTO=0` vs `H` `AUTO=1`, P3 OFF vs ON)** | `1024 = 512+512`, `last_n_logits=64` | **`0.000000`** | **`0.000000`** | **`0.000000`** | `32/32`, `0.9633` (step 17, `p=8e-6`)* | **`0 / 80,135,308 B` (`0.000%`, byte-exact)** |
| **Matched ubatch (`D` P3 OFF vs `C` P3 ON, `ub=256`) — `occ=0` (256 tok)** | `525 = 256+256+13` | Layer `0..39` `l_last`: **`0.000000e+00`** | — | — | — | `ple_conv_out-1`, `indexer_k/score/sel` (`il=3,39`): **`0.000000e+00`** |
| **Matched ubatch (`D` P3 OFF vs `C` P3 ON, `ub=256`) — `occ=1` (256 tok, post-boundary!)** | `525 = 256+256+13` | Layer `0..39` `l_last`: **`0.000000e+00`** | — | — | — | `ple_conv_out-1`, `indexer_k/score/sel` (`il=3,39`): **`0.000000e+00`** |
| **Matched ubatch (`D` P3 OFF vs `C` P3 ON, `ub=256`) — `occ=2` (13-tok tail)** | `525 = 256+256+13` | First diff at `ffn_out-0`: `5.57e-03` -> `l_last-39`: `1.82` | — | — | — | `indexer_sel-3/39`: `0.000000` (`inf_mismatch=0`) |
| **Matched ubatch (`A` P3 OFF vs `B` P3 ON, `ub=512`)** | `525 = 512+13` (`last_n_logits=1`) | `1.016352` (`L2=83.02`, `cos=0.99738`) | `0.009219` | `0.338943` | `32/32`, `0.9595` (step 17, `p=3e-6`) | `occ=0` (`512` tok) `0.000000` on all 40 layers; `occ=1` (`13` tok) diverges from `ffn_out-0` |
| **Tail `512+1` (`A513` P3 OFF vs `B513` P3 ON, `ub=512`)** | `513 = 512+1` | `0.312024` (`L2=31.86`, `cos=0.99962`) | `0.000095` | `0.138041` | `22/32`, `0.6626` | `53.17%` state bytes (from tail token on CPU vs CUDA) |
| **Stock `llama.cpp` ubatch baseline (`A` `ub=512` vs `D` `ub=256`, BOTH P3 OFF!)** | `525` tok | **`1.850468`** (`L2=153.31`, `cos=0.99134`) | `0.015231` | **`0.809202`** | `32/32`, **`1.4902`** | `76.46%` state bytes |
| **GPU-vs-GPU ubatch baseline (`B` `ub=512` vs `C` `ub=256`, BOTH P3 ON!)** | `525` tok | `1.065759` (`L2=106.96`, `cos=0.99571`) | `0.021267` | `0.764457` | `32/32`, `0.9075` | Matches `A vs D` `l_last-00..38` to 7 significant digits |

*\*In `G (AUTO=0)` vs `H (AUTO=1)`, prefill state (`80,135,308` B) and step-0 logits are `0.000000` bit-exact; step 1 diverges by `+0.26` logit purely because `ARGUS_AUTO=1` enables `ARGUS_MOE_SPLIT_OPT` (`cpu_moe_decode`) keeping 1-token MoE `swiglu`/`mul`/`sum` on CPU while `ARGUS_AUTO=0` runs them on CUDA. Holding `ARGUS_AUTO=1` constant (`G_auto1` vs `H`) produces `0.000000` bit-exactness across all 32 decode steps.*

## 3. Proven Root Cause (`[VERIFIED]`)

**Zero state corruption, zero KV/DeltaNet/QSA/PLE bug, and zero P3 graph bug.**

Every observed numerical discrepancy is completely explained by stock `llama.cpp`'s 32-token `op_offload` dispatch boundary for host-resident MoE `mul_mat_id`:

1. **Ubatches with `n_tokens >= 32` (all 40 layers, across ubatch boundaries):** Stock `P3 OFF` (`op_offload=true`) offloads `mul_mat_id` to CUDA0, and `P3 ON` stages the same weights to CUDA0. Both execute identical CUDA MMQ kernels and produce **`0.000000e+00` bit-exact** layer outputs (`l_last-00..39`), PLE conv outputs, QSA `indexer_k/score/top_k/sel`, full KV + DeltaNet + QSA `kpool` state (`0 / 80,135,308` differing bytes), and full-vocab logits.
2. **Prompts ending with a `>= 32`-token ubatch (`1024`, `1904`, `7394` with `last_n_logits=1`):** Layers `0..38` remain bit-exact `0.000000e+00`. At Layer `39`, `qwen4exp.cpp` (`crop_before_nextn`) crops `cur` to `n_outputs = 1 < 32` before `build_layer_ffn`. Thus Layer `39` MoE runs on **CPU AVX2** in `P3 OFF` vs **CUDA MMQ** in `P3 ON`, producing a constant `~0.030–0.035` top-10 logprob delta independent of prompt length.
3. **Prompts with a `< 32`-token tail ubatch (`513 = 512+1`, `525 = 512+13`):** All 40 layers of the tail ubatch run on **CPU AVX2** (`Q4_K x Q8_K`) in `P3 OFF` vs **CUDA MMQ** in `P3 ON`. First divergence occurs at `ffn_out-0` (`5.57e-03`) and accumulates across 40 layers of DeltaNet + HC to `max_abs_logit ≈ 1.0`, shifting probabilities by up to `~0.01–0.044` on competitive tokens and logprobs by `~1.0–4.0` on very low-probability tail tokens (`p ~ 1e-6`).
4. **Magnitude check:** This CPU-vs-CUDA kernel delta (`max_abs_logit = 1.016`, `L2 = 83.02`) is **smaller** than stock `llama.cpp`'s own `P3 OFF` sensitivity to changing `n_ubatch` from `512` to `256` (`max_abs_logit = 1.850`, `L2 = 153.31`).

## 4. Secondary Architectural Observation (`[VERIFIED]`)

During `g01_diag`, `CUDA0` compute buffer size dropped from **`519.62 MiB`** (`P3 OFF`, `ub=512`) to **`136.28 MiB`** (`P3 ON`, `ub=512`) — a **`383.34 MiB`** workspace reduction relevant to G0.4 dynamic VRAM admission.

## 5. Verdict

**G0.1 PASS.** No P3 numerical/state fix is required for Qwen4 prefill; proceed to **G0.2** (where code audit already identified two real bugs: missing CUDA-path `abort_callback` polling in `argus_prefill_layers` and ignored `memory->seq_rm()` failure on multi-turn recurrent/hybrid rollback).
