# Z0.1 CUDA microbatch investigation

## Result

Changing prefill shapes changes CUDA arithmetic on the measured RTX 3050 Ti. Layer 0 normalized input rows match exactly. The first observed difference precedes the KV write, in the Q projection at prompt position 0, with maximum absolute error `3.81e-6`. At position 199 the one-query tail also changes K, V and Q projections by up to `1.79e-3`, `9.51e-5` and `1.32e-3`, respectively. Nsight traces of the unmodified public runtime show different quantized GEMM tilings, `mul_mat_q` and its stream-K fixup, and the quantized vector path `mul_mat_vec_q`. The full 200-query graph showed the `mul_mat_q` width-112 kernel dominant by GPU time. The incremental graph showed width 24 dominant. Both graphs also use vector projections at selected output rows. The matched source for those dispatch choices is [GGML CUDA at 1579b02](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-cuda/ggml-cuda.cu#L2216).

The large Q4_0 difference in the one-query tail is independently reproduced by quantizing the attention query. On SM86 the tested one-query Q8_0 and Q4_0 paths launch `flash_attn_ext_vec`, while the larger query shapes launch `flash_attn_ext_f16` with MMA. The vector path rounds scaled queries to Q8_1 for a quantized K dot product. For Q4_0, it also uses the original block sum in the zero-point correction. This follows the pinned [vector kernel](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-cuda/fattn-vec.cuh) and [Q4_0 dot and query quantization](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-cuda/fattn-common.cuh#L208). The F16 trace did not launch the quantized vector attention kernel.

The layer-0 replay holds the captured query, packed K/V rows and causal visibility fixed. It changes query count by repeating the same query and mask. The full-precision CPU oracle uses FP64 dot, softmax and accumulation over the dequantized stored K/V values. A second CPU oracle rounds the scaled query in 32-element blocks and applies the vector zero-point formula. Both use the exact same KV bytes.

| KV | One-query CUDA maximum error vs FP64 | 17-query CUDA maximum error vs FP64 | One-query CUDA maximum error vs vector oracle |
| --- | ---: | ---: | ---: |
| F16 | 0.00004326 | 0.00005318 | Not applicable |
| Q8_0 | 0.00367607 | 0.00094027 | 0.000000861 |
| Q4_0 (experimental) | 0.06813165 | 0.00080809 | 0.000001824 |

For Q4_0, the FP64 oracle alone sees 30.18% relative L2 error at one query. The vector oracle predicts 30.18% and matches the production operator to `1.04e-5` relative L2. This identifies the large one-query component as the documented Q8_1 query approximation on this fixture. The uninstrumented and observed model logits match bit-for-bit within each schedule. The packed KV prefix was byte-identical across every append within a run in both schedules. Layer-0 K rows first differ at position 199 for F16/Q4_0 and remain exact for Q8_0. Layer-0 V rows first differ at 199 for all three. Those changes follow differences in the projected inputs at that position.

Q4_0 also diverges with multi-query shapes alone. For `[200]` versus `[64,64,64,8]`, position 199 has `5.64893` maximum logit delta. At layer 2 the two attention outputs differ by `0.073197`. Applying FP64 attention to the two arms' actual queries and dequantized KV rows predicts a difference of `0.073456`. Each CUDA result is within `0.001502` of its own oracle. The same comparison at layer 1 reproduces the observed `0.076769` difference to `0.075760` in the oracle. This locates the deeper amplification in the differing upstream tensors and quantized state; it does not require a one-query vector dispatch. CPU standard attention with F32 KV and the same quantized weights is bit-exact across the observed schedules, including every captured tensor and KV row. These controls provide no evidence of invalid reuse or KV write corruption on this fixture. They do not establish an error bound for other models, contexts or devices.

## Controlled matrix

Model Qwen2.5-0.5B-Instruct Q4_0 weights, [revision 9217f5d](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67), file SHA256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`. Runtime is the public `0.1.0a2` wheel, source tag commit `f1e949bcee8d662867618c3a8b98707dd58d69a6`, with GGML `1579b02`. Host is i5-11300H, Linux 7.3.8, RTX 3050 Ti SM86, NVIDIA driver 620.85.02 and CUDA runtime 12.9.79.

Each arm receives the same 200 prompt IDs and forced continuation IDs `576, 37611, 2038`. Greedy sampling uses no RNG. The canonical arm runs one 200-row prefill. The cold matrix independently builds KV at limits `1, 2, 8, 16, 17, 32, 64, 128, 200`. For each internal boundary, matched warm replay splits the call on the same microbatch boundary and requires exact logits and token IDs. All **24 CUDA and 8 CPU** matched controls pass bit-for-bit. There is no internal boundary at 200. All eight changed cold CUDA shapes exceed the existing diagnostic thresholds for each dtype. This reproduces the failure without warm KV reuse. CPU F16 standard is bit-exact at all nine cold limits. The intentional stale-prefix fault is detected for all four configurations.

The focused incremental arm uses a 63-token prefix, then a 17-token limit. This creates a final one-query prefill. Metrics are maxima over the four output positions. Relative error is L2 divided by the reference row's L2.

| Backend / KV | Absolute logit Δ | Relative logit L2 | Absolute log-prob Δ, all IDs | Absolute log-prob Δ, cold top-1 |
| --- | ---: | ---: | ---: | ---: |
| CUDA F16 | 0.521450 | 0.033376 | 0.576569 | 0.058169 |
| CUDA Q8_0 | 0.557347 | 0.034664 | 0.633795 | 0.018064 |
| CUDA Q4_0 | 9.121599 | 0.515110 | 9.037038 | 1.072507 |
| CPU F16 standard | 0 | 0 | 0 | 0 |

At output position 200 in CUDA Q4_0, the cold top-1/top-2 pair is `9282/2038` with a margin of 1.02587. The incremental arm reverses the pair with a margin of 0.66170. Both arms consumed the same previous token ID `576`. The output at position 199 remains top-1 `576`, with a margin of 1.46476 cold and 0.76658 incremental. Changed-shape Q4_0 reaches a maximum logit delta of 15.25702 over the tested matrix. The Nsight files establish dispatch occurrence, not performance comparisons.

## Validation policy

- Require bit-exact logits and IDs for identical microbatch schedules, placement, backend and arithmetic mode. Require invariance of retained KV bytes across append in the diagnostic trace. Keep the stale-prefix fault and lifecycle tests as independent gates.
- For a new or changed kernel, replay frozen operands against an unquantized FP64 oracle and an oracle of the actual arithmetic. Use the former to characterize precision loss and the latter to detect wrong math. The measured Q8_1 replay residual is below `2e-6` absolute for Q8_0 and Q4_0 on this fixture. Treat this as an observation rather than a portable kernel threshold.
- Preserve the existing 0.2 logit and 0.05 cold-top-1 log-probability diagnostic limits. Changed-shape CUDA arms remain failing diagnostics. Record max absolute and relative error, log-probability differences, top-1/top-2 margins and changed token positions. A top-1 margin greater than twice the per-row max absolute delta certifies that the top token cannot change for that row. Smaller margins alone do not diagnose the cause of a change.
- Keep Q4_0 experimental. A cross-shape quality contract needs a held-out prompt corpus and an independent task-quality budget across devices. The current single model and prompt cannot establish a portable acceptance bound.

## Reproduction and handoff

Use the existing [validation CLI](testing.md#5-shared-validation-cli) with `--matrix-ubatches 1 2 8 16 17 32 64 128 200 --teacher-token-ids 576 37611 2038`. Run F16, Q8_0 and Q4_0 individually with `--backend cuda`; use `--backend cpu --no-flash-attn` for the CPU control. Keep the failing JSON outcomes. Their per-position rows record the evidence alongside the exact warm controls.

The local ignored evidence directory `scratch/z01-evidence/` contains the matrix JSON, prompt IDs, layer traces, CPU oracles, Nsight reports and CSV summaries, and `shape_trace.cpp` and `profile_driver.py` for reproduction. The C++ diagnostic links the public wheel's native runtime/core and GGML libraries. Compile it as C++17 with `engine/include_internal`, `argus_cache/csrc`, and the pinned GGML include directory. Link `libzwaan_native_runtime.so.1`, `libzwaan_native_core.so.1`, `libggml.so.1` and `libggml-base.so.1` from the wheel, with the CPU and CUDA plugin directories in `ZWAAN_BACKEND_DIR` and the wheel's NVIDIA runtime directories on the library path. Device names are supplied explicitly. The focused arguments after the model and prompt CSV are `<device> q4_0 1 200 17,17,17,12,17,17,17,17,17,17,17,17,1 0,62,63,198,199`. The multi-query control replaces the candidate schedule with `64,64,64,8`. The optional final argument selects the layer for replay. Use `cpu f32 0` for the CPU F32 KV standard-attention trace. The staged Z0 SHA256 manifest rechecked all original evidence byte-for-byte.

The next Z0.1 action is to validate this diagnostic on a second accelerator and a held-out prompt set. Compare the matched-schedule oracle there before expanding any cross-shape quality policy. The manual CI CPU model job uses the pinned, SHA256-verified GGUF. A real Colab execution needs a running runtime. CLI 0.8.1 authenticated successfully against the existing desktop Secret Service, and the server reported no active sessions.
