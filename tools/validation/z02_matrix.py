"""Z0.2 cross-shape numerical validation metrics, kernel dispatch metadata, and matrix runner."""

from __future__ import annotations

import heapq
import math
from array import array
from operator import itemgetter

PROMPT_TEMPLATES = {
    "observatory_needle": (
        "The observatory log lists weather, telescope repairs, and handwritten measurements. ",
        "The calibration code is ORBIT-7319. What is the calibration code?",
        "ORBIT-7319",
    ),
    "code_lookup": (
        "def compute_hash(seed, count):\n"
        "    acc = seed ^ 0x9E3779B9\n"
        "    for i in range(count):\n"
        "        acc = (acc * 33 + i) & 0xFFFFFFFF\n"
        "    return acc\n",
        "What hex constant XORs seed in compute_hash? Answer with the hex literal:",
        "9E3779B9",
    ),
    "multilingual_turkish": (
        "İstanbul gözlemevi kayıtları hava durumu, teleskop onarımları ve el yazısı ölçümleri içerir. ",
        "Doğrulama kodu KUZEY-4821 olarak kaydedildi. Doğrulama kodu:",
        "KUZEY-4821",
    ),
}


def pci_id(value):
    domain, sep, bus_slot = value.lower().strip().partition(":")
    if sep and ":" in bus_slot:
        return f"{int(domain, 16):04x}:{bus_slot}"
    return value.lower().strip()


def describe_kernel_dispatch(spec, hw_info, kv_type, n_queries):
    backend = spec["backend"]
    fa = bool(spec["flash_attn"])
    info = {
        "attention_op": "ggml_flash_attn_ext" if fa else "ggml_standard",
        "backend": backend,
        "kv_dtype": kv_type,
        "query_shape": "single_query" if n_queries == 1 else "multi_query",
        "n_queries": n_queries,
        "device_kernel": None,
        "inferred_ggml_rule": None,
    }
    if backend == "cpu":
        info["inferred_ggml_rule"] = "cpu_flash_attn_ext" if fa else "cpu_standard_mul_mat"
        return info
    gpus = (hw_info or {}).get("nvidia", {}).get("gpus", [])
    cc = None
    if gpus:
        selected = pci_id(spec["pci"]) if spec.get("pci") else gpus[0].get("pci")
        for gpu in gpus:
            if gpu.get("pci") == selected:
                cc = gpu.get("compute_capability")
                break
    info["compute_capability"] = cc
    if not fa:
        info["inferred_ggml_rule"] = "cuda_standard_mul_mat_f32"
        return info
    cc_num = None
    if cc:
        try:
            major, _, minor = cc.partition(".")
            cc_num = int(major) * 100 + int(minor) * 10
        except ValueError:
            cc_num = None
    quant_kv = kv_type in ("q8_0", "q4_0")
    if cc_num is not None and cc_num >= 750:
        if quant_kv and (n_queries == 1 or (cc_num >= 890 and n_queries <= 2)):
            info["inferred_ggml_rule"] = "cuda_fattn_vec_q8_1_query"
        elif not quant_kv and cc_num >= 890 and n_queries == 1:
            info["inferred_ggml_rule"] = "cuda_fattn_vec_f16"
        else:
            info["inferred_ggml_rule"] = "cuda_fattn_mma_f16"
    elif quant_kv and n_queries <= 2:
        info["inferred_ggml_rule"] = "cuda_fattn_vec_q8_1_query"
    else:
        info["inferred_ggml_rule"] = "cuda_fattn_tile"
    return info


def top_ranked(logits, k=10):
    ranked = heapq.nlargest(min(k, len(logits)), enumerate(logits), key=lambda p: (p[1], -p[0]))
    highest = ranked[0]
    second = ranked[1] if len(ranked) > 1 else highest
    top_info = {"top1": highest[0], "top2": second[0], "margin": highest[1] - second[1]}
    ids = [idx for idx, _ in ranked]
    return top_info, ids[:5], ids[:10]


def row_metrics(index, position, expected, actual):
    token, a = expected
    cand_token, b = actual
    n = len(a)
    max_abs_d = 0.0
    sum_abs_d = 0.0
    sum_d2 = 0.0
    sum_a2 = 0.0
    max_a = a[0]
    max_b = b[0]
    for x, y in zip(a, b, strict=True):
        if x > max_a:
            max_a = x
        if y > max_b:
            max_b = y
        d = x - y
        ad = d if d >= 0.0 else -d
        if ad > max_abs_d:
            max_abs_d = ad
        sum_abs_d += ad
        sum_d2 += d * d
        sum_a2 += x * x
    log_z_a = max_a + math.log(math.fsum(math.exp(x - max_a) for x in a))
    log_z_b = max_b + math.log(math.fsum(math.exp(y - max_b) for y in b))
    log_partition_delta = log_z_a - log_z_b

    max_abs_lp = 0.0
    sum_abs_lp = 0.0
    for x, y in zip(a, b, strict=True):
        lp_d = abs((x - y) - log_partition_delta)
        if lp_d > max_abs_lp:
            max_abs_lp = lp_d
        sum_abs_lp += lp_d

    cold_top, top5_a, top10_a = top_ranked(a, 10)
    cand_top, top5_b, top10_b = top_ranked(b, 10)
    return {
        "output_index": index,
        "position": position,
        "abs_logit_delta": max_abs_d,
        "mean_abs_logit_delta": sum_abs_d / n,
        "relative_logit_l2": math.sqrt(sum_d2) / max(math.sqrt(sum_a2), 1e-12),
        "abs_logprob_delta": max_abs_lp,
        "mean_abs_logprob_delta": sum_abs_lp / n,
        "abs_cold_token_logprob_delta": abs((a[token] - b[token]) - log_partition_delta),
        "greedy_match": token == cand_token,
        "top1_margin_delta": abs(cold_top["margin"] - cand_top["margin"]),
        "top5_agreement": len(set(top5_a) & set(top5_b)) / max(1, len(top5_a)),
        "top10_agreement": len(set(top10_a) & set(top10_b)) / max(1, len(top10_a)),
        "cold": cold_top,
        "candidate": cand_top,
    }


def compare(expected, actual, spec):
    pairs = list(zip(expected, actual, strict=True))
    exact = all(array("f", a).tobytes() == array("f", b).tobytes() for (_, a), (_, b) in pairs)
    start = spec.get("prompt_tokens", 1) - 1
    rows = [row_metrics(i, start + i, a, b) for i, (a, b) in enumerate(pairs)]
    max_logit_delta = max(row["abs_logit_delta"] for row in rows)
    max_logp_delta = max(row["abs_cold_token_logprob_delta"] for row in rows)
    expected_ids = [token for token, _ in expected]
    actual_ids = [token for token, _ in actual]
    greedy_matches = sum(1 for e, a in zip(expected_ids, actual_ids, strict=True) if e == a)
    equal = (expected_ids == actual_ids and max_logit_delta <= spec["logit_atol"]
             and max_logp_delta <= spec["logprob_atol"])
    return equal, {
        "bit_exact_logits": exact, "greedy_token_ids": actual_ids,
        "greedy_agreement": greedy_matches / max(1, len(expected_ids)),
        "max_abs_logit_delta": max_logit_delta,
        "mean_abs_logit_delta": math.fsum(row["mean_abs_logit_delta"] for row in rows) / len(rows),
        "max_abs_cold_token_logprob_delta": max_logp_delta,
        "max_relative_logit_l2": max(row["relative_logit_l2"] for row in rows),
        "mean_relative_logit_l2": math.fsum(row["relative_logit_l2"] for row in rows) / len(rows),
        "max_abs_logprob_delta": max(row["abs_logprob_delta"] for row in rows),
        "mean_abs_logprob_delta": math.fsum(row["mean_abs_logprob_delta"] for row in rows) / len(rows),
        "mean_top5_agreement": math.fsum(row["top5_agreement"] for row in rows) / len(rows),
        "mean_top10_agreement": math.fsum(row["top10_agreement"] for row in rows) / len(rows),
        "positions": rows,
    }


def evaluate_task_quality(model, config, tokens, n_ubatch, marker, max_gen=24, prefix_len=0):
    with model.create_context(n_ubatch=n_ubatch, **config) as ctx:
        if prefix_len > 0:
            ctx.prefill(tokens[:prefix_len], compute_last_logits=False)
            ctx.prefill(tokens[prefix_len:], pos_start=prefix_len, compute_last_logits=True)
        else:
            ctx.prefill(tokens, pos_start=0, compute_last_logits=True)
        generated_ids = []
        pos = len(tokens)
        for step in range(max_gen):
            tok = ctx.sample_greedy()
            if model.is_eog(tok):
                break
            generated_ids.append(tok)
            if step + 1 < max_gen:
                ctx.decode(tok, pos=pos, compute_logits=True)
                pos += 1
        text = model.detokenize(generated_ids)
        return {
            "expected_marker": marker,
            "generated_token_ids": generated_ids,
            "generated_text": text,
            "task_pass": marker in text,
        }


def run_z02_matrix(report, model, info, spec, *, abi_position, check, continuation, fixture_tokens, record):
    kv_list = spec.get("matrix_kv") or [spec["kv"]]
    prompts = spec.get("prompts") or ["observatory_needle"]
    contexts = spec.get("matrix_contexts") or [spec["prompt_tokens"]]
    ubatches = spec.get("matrix_ubatches") or [1, 17, 64]
    decode_tokens = spec["decode_tokens"]
    check_task = bool(spec.get("check_task_quality"))
    summary_cells = []

    for kv_type in kv_list:
        for prompt_name in prompts:
            _, _, expected_marker = PROMPT_TEMPLATES[prompt_name]
            for prompt_len in contexts:
                ctx_cap = max(spec["context"], prompt_len + decode_tokens + 64)
                if ctx_cap > info.n_ctx_train:
                    continue
                tokens = fixture_tokens(model, prompt_len, prompt_name=prompt_name)
                cfg = {
                    "n_ctx": ctx_cap, "n_threads": spec["threads"], "kv_type": kv_type,
                    "kv_offload": spec["backend"] == "cuda", "flash_attn": spec["flash_attn"],
                }
                cell_spec = dict(spec, prompt_tokens=prompt_len)
                cell_tag = f"z02_{kv_type}_{prompt_name}_p{prompt_len}"
                try:
                    with model.create_context(n_ubatch=prompt_len, **cfg) as ctx:
                        check(abi_position(ctx) == -1, "Z0.2 cold context not empty")
                        ctx.prefill(tokens)
                        cold_full = continuation(ctx, model, prompt_len, decode_tokens, info.vocab_size)
                except (RuntimeError, ValueError) as exc:
                    status = getattr(exc, "status", None)
                    record(report, cell_tag, "SKIP" if status == 8 else "FAIL", detail=str(exc))
                    continue
                cold_ids = [tok for tok, _ in cold_full]
                teacher_ids = cold_ids[:-1]
                cold_dispatch = describe_kernel_dispatch(spec, report.get("hardware"), kv_type, prompt_len)
                cold_task = (
                    evaluate_task_quality(model, cfg, tokens, prompt_len, expected_marker)
                    if check_task else None
                )
                cell_entry = {
                    "kv_type": kv_type,
                    "prompt": prompt_name,
                    "prompt_tokens": prompt_len,
                    "n_ctx": ctx_cap,
                    "cold_dispatch": cold_dispatch,
                    "cold_task": cold_task,
                    "lanes": {},
                }

                for ub in ubatches:
                    if ub > prompt_len:
                        continue
                    lane_cold = f"{cell_tag}_cold_ub{ub}"
                    with model.create_context(n_ubatch=ub, **cfg) as ctx:
                        ctx.prefill(tokens)
                        shaped = continuation(ctx, model, prompt_len, decode_tokens, info.vocab_size,
                                              teacher_ids=teacher_ids)
                    equal, details = compare(cold_full, shaped, cell_spec)
                    disp = describe_kernel_dispatch(spec, report.get("hardware"), kv_type, ub)
                    task_res = (
                        evaluate_task_quality(model, cfg, tokens, ub, expected_marker)
                        if check_task and ub in (1, 17) else None
                    )
                    details["kernel_dispatch"] = disp
                    if task_res is not None:
                        details["task_quality"] = task_res
                    record(report, lane_cold, "PASS" if equal else "FAIL", **details)
                    cell_entry["lanes"][f"cold_ub{ub}"] = {
                        "outcome": "PASS" if equal else "FAIL",
                        "bit_exact_logits": details["bit_exact_logits"],
                        "max_abs_logit_delta": details["max_abs_logit_delta"],
                        "mean_abs_logit_delta": details["mean_abs_logit_delta"],
                        "max_relative_logit_l2": details["max_relative_logit_l2"],
                        "greedy_agreement": details["greedy_agreement"],
                        "mean_top5_agreement": details["mean_top5_agreement"],
                        "kernel_dispatch": disp,
                        "task_quality": task_res,
                    }

                    if ub < prompt_len:
                        prefix = max(ub, (prompt_len // 3) // ub * ub)
                        if 0 < prefix < prompt_len:
                            lane_warm = f"{cell_tag}_matched_warm_ub{ub}"
                            with model.create_context(n_ubatch=ub, **cfg) as ctx:
                                ctx.prefill(tokens[:prefix], compute_last_logits=False)
                                observed = abi_position(ctx)
                                check(observed == prefix - 1, "Z0.2 matched prefix mismatch")
                                ctx.prefill(tokens[prefix:], pos_start=prefix)
                                warm = continuation(ctx, model, prompt_len, decode_tokens, info.vocab_size,
                                                    teacher_ids=teacher_ids)
                            _, wdetails = compare(shaped, warm, cell_spec)
                            w_exact = (wdetails["bit_exact_logits"]
                                       and [t for t, _ in shaped] == wdetails["greedy_token_ids"])
                            wdetails["retained_last_position"] = observed
                            wdetails["kernel_dispatch"] = disp
                            record(report, lane_warm, "PASS" if w_exact else "FAIL", **wdetails)
                            cell_entry["lanes"][f"matched_warm_ub{ub}"] = {
                                "outcome": "PASS" if w_exact else "FAIL",
                                "bit_exact_logits": w_exact,
                                "max_abs_logit_delta": wdetails["max_abs_logit_delta"],
                                "mean_abs_logit_delta": wdetails["mean_abs_logit_delta"],
                                "max_relative_logit_l2": wdetails["max_relative_logit_l2"],
                                "greedy_agreement": wdetails["greedy_agreement"],
                            }

                inc_specs = [("inc_single_query_tail", prompt_len - 1, min(64, prompt_len - 1))]
                mq_tail = min(17, max(2, prompt_len // 4))
                if prompt_len - mq_tail > 0:
                    inc_specs.append(("inc_multi_query_tail", prompt_len - mq_tail, min(64, prompt_len - mq_tail)))
                for inc_name, inc_prefix, inc_ub in inc_specs:
                    tail_len = prompt_len - inc_prefix
                    lane_inc = f"{cell_tag}_{inc_name}"
                    with model.create_context(n_ubatch=inc_ub, **cfg) as ctx:
                        ctx.prefill(tokens[:inc_prefix], compute_last_logits=False)
                        observed = abi_position(ctx)
                        check(observed == inc_prefix - 1, "Z0.2 incremental prefix mismatch")
                        ctx.prefill(tokens[inc_prefix:], pos_start=inc_prefix)
                        inc_rows = continuation(ctx, model, prompt_len, decode_tokens, info.vocab_size,
                                                teacher_ids=teacher_ids)
                    equal, idetails = compare(cold_full, inc_rows, cell_spec)
                    disp = describe_kernel_dispatch(spec, report.get("hardware"), kv_type, tail_len)
                    task_res = (
                        evaluate_task_quality(model, cfg, tokens, inc_ub, expected_marker, prefix_len=inc_prefix)
                        if check_task else None
                    )
                    idetails["retained_last_position"] = observed
                    idetails["tail_tokens"] = tail_len
                    idetails["kernel_dispatch"] = disp
                    if task_res is not None:
                        idetails["task_quality"] = task_res
                    record(report, lane_inc, "PASS" if equal else "FAIL", **idetails)
                    cell_entry["lanes"][inc_name] = {
                        "outcome": "PASS" if equal else "FAIL",
                        "bit_exact_logits": idetails["bit_exact_logits"],
                        "max_abs_logit_delta": idetails["max_abs_logit_delta"],
                        "mean_abs_logit_delta": idetails["mean_abs_logit_delta"],
                        "max_relative_logit_l2": idetails["max_relative_logit_l2"],
                        "greedy_agreement": idetails["greedy_agreement"],
                        "mean_top5_agreement": idetails["mean_top5_agreement"],
                        "kernel_dispatch": disp,
                        "task_quality": task_res,
                    }
                summary_cells.append(cell_entry)
    report["z02_matrix"] = summary_cells
