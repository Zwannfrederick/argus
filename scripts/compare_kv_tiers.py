#!/usr/bin/env python3
"""Compare ARGUS KV placement evidence without running a model. See docs/kv-tier-evidence.md."""
import argparse
import json
import math
import re
import sys

ARMS = ("native", "s1-same", "s1-f16")
COUNTERS = ("s1_gpu_calls", "s1_split_calls", "k1_cpu_calls")
METRICS = ("ttft_ms", "wall_ms", "peak_vram_mib", "peak_rss_mib")
QUANTS = ("q4_0", "q8_0")
SHA = re.compile(r"^[0-9a-f]{64}$")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def sha(value):
    return isinstance(value, str) and bool(SHA.fullmatch(value))


def placement(row):
    name = row["arm"]
    evidence = row["evidence"]
    argv = evidence["argv"]
    require(isinstance(argv, list) and all(isinstance(x, str) for x in argv), "expected actual server argv")
    for option, key, cast in (("-ctk", "ctk", str), ("-ctv", "ctv", str), ("-c", "ctx", int)):
        require(argv.count(option) == 1 and argv.index(option) + 1 < len(argv), f"record one {option}")
        require(cast(argv[argv.index(option) + 1]) == row[key], f"effective launch differs for {option}")
    nkvo = "-nkvo" in argv or "--no-kv-offload" in argv
    if "ARGUS_KV_MIRROR_F16" not in evidence:
        raise ValueError("record effective ARGUS_KV_MIRROR_F16 or null")
    force = evidence["ARGUS_KV_MIRROR_F16"]
    require(force in (None, "0", "1"), "ambiguous F16 override")
    logs = evidence["startup"]
    require(isinstance(logs, list) and all(isinstance(x, str) for x in logs), "missing startup log lines")
    before, after = (evidence[k]["argus"] for k in ("before", "after"))
    require(before["enabled"] is True and after["enabled"] is True,
            "run on the instrumented ARGUS backend")
    require(after.get("moe_top_k", 0) in (0, row["k"]) and not after.get("moe_top_k_per_layer", False),
            "reported expert routing differs from the fixed-K test")
    for props in (before, after):
        require(all(type(props[k]) is int and props[k] >= 0 for k in (*COUNTERS, "kv_mirror_cells", "kv_total_cells")),
                "invalid /props ARGUS counters")
        require(number(props["kv_mirror_mib"]), "invalid mirror allocation")
    delta = {k: after[k] - before[k] for k in COUNTERS}
    require(min(delta.values()) >= 0, "counters reset during request")
    active = delta["s1_gpu_calls"] + delta["s1_split_calls"]
    cells, total, mib = (after[k] for k in ("kv_mirror_cells", "kv_total_cells", "kv_mirror_mib"))
    require(all(before[k] == after[k] for k in ("kv_mirror_cells", "kv_total_cells", "kv_mirror_mib")),
            "mirror allocation changed during the sampled request")
    require(all(type(row[k]) is str and row[k] in QUANTS for k in ("ctk", "ctv")),
            "this comparison requires Q4_0/Q8_0 for both host codecs")
    if name == "native":
        require(not nkvo and force != "1" and cells == 0 and mib == 0 and not any(delta.values()),
                "native arm used host/S1 KV")
        require(any(re.search(r"\bCUDA\d+\s+KV buffer size\s*=", x) for x in logs),
                "no native CUDA KV buffer startup line")
        require(not any(re.search(r"\b(?:CPU|CUDA_Host)\s+KV buffer size\s*=", x) for x in logs),
                "native arm has a host KV buffer")
    else:
        require(nkvo and (force == "1") == (name == "s1-f16"), "S1 arm argv or F16 setting mismatch")
        require(active > 0 and 0 < cells <= total and mib > 0, "S1 mirror allocated but not exercised")
    return {"mirror_cells": cells, "total_cells": total, "mirror_mib": mib, **delta}


def read_rows(rows):
    require(isinstance(rows, list) and rows, "expected nonempty JSON array")
    normalized = {}
    for row in rows:
        require(isinstance(row, dict) and row.get("arm") in ARMS, "unknown arm")
        for key in ("model_sha256", "server_sha256", "workload_sha256", "request_sha256", "output_sha256"):
            require(sha(row.get(key)), f"missing or invalid {key}")
        for key in ("ctx", "prompt_tokens", "output_tokens", "seed", "k", "repeat"):
            require(type(row[key]) is int and row[key] >= 0, f"invalid integer {key}")
        require(0 < row["prompt_tokens"] < row["ctx"] and row["output_tokens"] > 0 and row["k"] > 0,
                "empty or impossible context; record measured prompt/output tokens and effective K")
        require(row["prompt_tokens"] + row["output_tokens"] <= row["ctx"],
                "context shift/truncation: keep total measured tokens within capacity")
        require(type(row["retrieval_ok"]) is bool, "retrieval_ok must be independently graded boolean")
        for key in METRICS:
            require(row.get(key) is None or number(row[key]), f"invalid {key}")
        key = (row["ctx"], row["workload_sha256"], row["repeat"], row["arm"])
        require(key not in normalized, "duplicate capacity/workload/repeat/arm")
        normalized[key] = {**row, "placement": placement(row)}
    return normalized


def pairs(rows):
    matching = ("model_sha256", "server_sha256", "request_sha256", "seed", "k", "ctk", "ctv", "prompt_tokens")
    for key, native in sorted(rows.items()):
        if key[-1] != "native":
            continue
        other_rows = [rows.get((*key[:-1], arm)) for arm in ARMS[1:]]
        for row in filter(None, other_rows):
            mismatch = [f for f in matching if row[f] != native[f]]
            require(not mismatch, f"unmatched same-capacity pair at {key[:-1]}: {', '.join(mismatch)}")
        same, f16 = other_rows
        if f16:
            require(same is not None, "F16 arm needs a same-codec S1 reference")
            p, q = same["placement"], f16["placement"]
            # /props rounds MiB to 0.1. Require nonoverlapping rounding intervals.
            require((q["mirror_mib"] - .05) / q["mirror_cells"] >
                    (p["mirror_mib"] + .05) / p["mirror_cells"],
                    "F16 mirror bytes per cell not distinguishable from same-codec S1")
        for reference, row in [(native, x) for x in other_rows if x] + ([(same, f16)] if f16 else []):
            yield {
                "ctx": key[0], "workload_sha256": key[1], "repeat": key[2], "arm": row["arm"],
                "reference": reference["arm"], "prompt_tokens": native["prompt_tokens"],
                "exact_output_text": row["output_sha256"] == reference["output_sha256"],
                "retrieval_reference": reference["retrieval_ok"], "retrieval_arm": row["retrieval_ok"],
                "output_tokens_reference": reference["output_tokens"], "output_tokens_arm": row["output_tokens"],
                "placement": row["placement"], "reference_placement": reference["placement"],
                "delta_vs_reference": {
                    metric: row[metric] - reference[metric]
                    if row.get(metric) is not None and reference.get(metric) is not None else None
                    for metric in METRICS
                },
            }


def analyze(rows, mode, caps):
    rows = read_rows(rows)
    arm_groups = {}
    pins = set()
    workload_pins = {}
    for key, row in rows.items():
        arm_groups.setdefault(key[:-1], set()).add(key[-1])
        argv = list(row["evidence"]["argv"])
        ctx_i = argv.index("-c")
        del argv[ctx_i:ctx_i + 2]
        stable_argv = tuple(x for x in argv if x not in ("-nkvo", "--no-kv-offload"))
        pins.add((*[row[x] for x in ("model_sha256", "server_sha256", "k", "ctk", "ctv")], stable_argv))
        workload_pins.setdefault(key[1:3], set()).add(
            tuple(row[x] for x in ("request_sha256", "seed", "prompt_tokens")))
    require(len(pins) == 1 and all(len(options) == 1 for options in workload_pins.values()),
            "mixing models, binaries, settings, or request/seed/token lengths for a workload")
    if mode == "paired":
        require(all({"native", "s1-same"} <= found for found in arm_groups.values()),
                "paired mode requires native and same-codec S1 at every capacity/workload/repeat")
        return {"mode": mode, "pairs": list(pairs(rows))}
    # Honor budget limits without turning unobserved conditions into rejections.
    # Require a matched at-capacity S1 reference to prove F16 placement before counting that row.
    for key, row in rows.items():
        if key[-1] == "s1-f16":
            same = rows.get((*key[:-1], "s1-same"))
            require(same is not None, "frontier F16 needs matching same-codec S1 evidence")
            p, q = same["placement"], row["placement"]
            require((q["mirror_mib"] - .05) / q["mirror_cells"] >
                    (p["mirror_mib"] + .05) / p["mirror_cells"], "F16 allocation not distinguished")
    frontier = {}
    for row in rows.values():
        frontier.setdefault(row["arm"], {}).setdefault((row["ctx"], row["workload_sha256"]), []).append(row)
    output = []
    for arm, cases in sorted(frontier.items()):
        for (ctx, workload), trials in sorted(cases.items()):
            n = trials[0]["prompt_tokens"]
            require(all(t["prompt_tokens"] == n for t in trials), "frontier repeats need the same prompt length")
            complete = all(t.get(metric) is not None for t in trials for metric in caps)
            verdict = ("unmeasured" if not complete else
                       "observed_within_budget" if all(t["retrieval_ok"] and
                           all(t[m] <= cap for m, cap in caps.items()) for t in trials)
                       else "observed_failed")
            output.append({"arm": arm, "ctx": ctx, "workload_sha256": workload, "prompt_tokens": n,
                           "repeats": len(trials), "verdict": verdict,
                           "exact_comparison": "not inferred from different capacities",
                           "worst_observed": {m: max((t[m] for t in trials if t.get(m) is not None), default=None)
                                              for m in METRICS}})
    return {"mode": mode, "caps": caps, "observations": output}


def self_test():
    from copy import deepcopy

    def fake(arm, *, ctx=8192):
        native = arm == "native"
        same = arm == "s1-same"
        base = {"enabled": True, "kv_mirror_cells": 0 if native else 4096,
                "kv_mirror_mib": 0 if native else 45 if same else 160, "kv_total_cells": ctx,
                **{counter: 0 for counter in COUNTERS}}
        after = {**base, "s1_gpu_calls": 0 if native else 2}
        return {"arm": arm, "model_sha256": "a"*64, "server_sha256": "b"*64,
                "workload_sha256": "c"*64, "request_sha256": "d"*64, "output_sha256": "e"*64,
                "ctx": ctx, "prompt_tokens": 512, "output_tokens": 32, "seed": 2026, "k": 8,
                "repeat": 0, "ctk": "q4_0", "ctv": "q4_0", "retrieval_ok": True,
                "wall_ms": 100 if native else 115, "peak_vram_mib": 1000,
                "evidence": {"argv": ["llama-server", "-c", str(ctx), "-ctk", "q4_0", "-ctv", "q4_0"]
                             + ([] if native else ["-nkvo"]), "ARGUS_KV_MIRROR_F16": "1" if arm == "s1-f16" else None,
                             "startup": ["llama_kv_cache: CUDA0 KV buffer size = 64.0 MiB"] if native else [],
                             "before": {"argus": base}, "after": {"argus": after}}}

    fixtures = [fake(a) for a in ARMS]
    result = analyze(fixtures, "paired", {})
    assert len(result["pairs"]) == 3
    assert result["pairs"][0]["delta_vs_reference"]["wall_ms"] == 15
    assert result["pairs"][0]["delta_vs_reference"]["ttft_ms"] is None
    assert result["pairs"][1]["exact_output_text"]
    frontier = analyze(fixtures + [fake("native", ctx=16384)], "frontier",
                       {"peak_vram_mib": 4096, "peak_rss_mib": 32000})
    assert len(frontier["observations"]) == 4 and all(x["verdict"] == "unmeasured" for x in frontier["observations"])
    for mutate in (
        lambda x: x[1].update(prompt_tokens=511),
        lambda x: x[1]["evidence"]["argv"].extend(["-ngl", "99"]),
        lambda x: x[1]["evidence"]["after"]["argus"].update(s1_gpu_calls=0),
        lambda x: x[2]["evidence"].update(ARGUS_KV_MIRROR_F16=None),
        lambda x: x[0]["evidence"]["startup"].append("llama_kv_cache: CPU KV buffer size = 2 MiB"),
    ):
        bad = deepcopy(fixtures)
        mutate(bad)
        try:
            analyze(bad, "paired", {})
        except ValueError:
            continue
        raise AssertionError("invalid placement/input accepted")
    print("PASS: paired, frontier, and five rejection fixtures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_path", nargs="?")
    parser.add_argument("--mode", choices=("paired", "frontier"), default="paired")
    parser.add_argument("--max-vram-mib", type=float)
    parser.add_argument("--max-rss-mib", type=float)
    parser.add_argument("--max-wall-ms", type=float)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.json_path:
        parser.error("JSON path is required")
    caps = {metric: value for metric, value in (
        ("peak_vram_mib", args.max_vram_mib), ("peak_rss_mib", args.max_rss_mib),
        ("wall_ms", args.max_wall_ms)
    ) if value is not None}
    try:
        if args.mode == "frontier":
            require({"peak_vram_mib", "peak_rss_mib"} <= caps.keys() and
                    all(number(n) and n > 0 for n in caps.values()),
                    "frontier requires positive VRAM/RSS budgets; optional wall budget must be positive")
        else:
            require(not caps, "budget caps apply to frontier mode only")
        if args.json_path == "-":
            rows = json.load(sys.stdin)
        else:
            with open(args.json_path, encoding="utf-8") as stream:
                rows = json.load(stream)
        print(json.dumps(analyze(rows, args.mode, caps), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
