#!/usr/bin/env python3
"""Score frozen KAT-LoRA VoC thresholds on paired K=2/4/8 measurements.

Each split is a JSON array of {"id": "stable-prompt-id", "voc": -14,
"fixed": {"2": {"passed": true, "wall_ms": 100}, "4": {"passed": true},
"8": {"passed": false}}, "probe_ms": 20}. All fixed outcomes must use
the same prompt, model, adapter, thinking preset, seed and success grader;
only K changes. Collect one independent prompt per ID and partition before
tuning. Optional times must be end-to-end in milliseconds. Adaptive latency
is an additive estimate, not a measurement of the actual KV-reusing path.
"""
import argparse
import json
import math
from pathlib import Path

KS = (2, 4, 8)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_rows(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty array of paired prompt rows")
    seen = set()
    for i, row in enumerate(rows, 1):
        prefix = f"{path}: row {i}"
        if not isinstance(row, dict):
            raise ValueError(f"{prefix}: expected an object")
        pid = row.get("id")
        if not isinstance(pid, str) or not pid.strip() or pid in seen:
            raise ValueError(f"{prefix}: missing or duplicate prompt ID")
        seen.add(pid)
        if not finite(row.get("voc")):
            raise ValueError(f"{prefix}: missing or nonfinite VoC score")
        fixed = row.get("fixed")
        for k in KS:
            outcome = fixed.get(str(k)) if isinstance(fixed, dict) else None
            if not isinstance(outcome, dict) or type(outcome.get("passed")) is not bool:
                raise ValueError(f"{prefix}: missing Boolean fixed-K={k} result")
            validate_time(outcome, "wall_ms", prefix)
        validate_time(row, "probe_ms", prefix)
    return rows, seen


def validate_time(obj, key, prefix):
    value = obj.get(key)
    if value is not None and (not finite(value) or value < 0):
        raise ValueError(f"{prefix}: {key} must be finite and nonnegative")


def upper_binomial(events, trials):
    """Exact one-sided 95% Clopper-Pearson upper bound, or None for no trials."""
    if not trials:
        return None
    if events == trials:
        return 1.0
    if not events:
        return -math.expm1(math.log(0.05) / trials)
    logs = [
        math.lgamma(trials + 1) - math.lgamma(i + 1) - math.lgamma(trials - i + 1)
        for i in range(events + 1)
    ]
    lo, hi = 0.0, 1.0
    for _ in range(53):
        mid = (lo + hi) / 2
        tail = math.fsum(
            math.exp(coef + i * math.log(mid) + (trials - i) * math.log1p(-mid))
            for i, coef in enumerate(logs)
        )
        if tail > 0.05:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def latency(values):
    observed = sorted(v for v in values if v is not None)
    n = len(observed)
    return {
        "n": n,
        "missing": len(values) - n,
        "p50_ms": observed[math.ceil(0.50 * n) - 1] if n else None,
        "p95_ms": observed[math.ceil(0.95 * n) - 1] if n else None,
    }


def summarize(rows, tau4, tau8):
    n = len(rows)
    fixed = {k: [row["fixed"][str(k)] for row in rows] for k in KS}
    routes = [8 if row["voc"] >= tau8 else 4 if row["voc"] >= tau4 else 2 for row in rows]
    chosen = [fixed[k][i] for i, k in enumerate(routes)]
    low = [i for i, k in enumerate(routes) if k != 8]
    comparisons = {}
    for k in KS:
        harmful = [ref["passed"] and not opt["passed"] for ref, opt in zip(fixed[k], chosen)]
        reverse = [opt["passed"] and not ref["passed"] for ref, opt in zip(fixed[k], chosen)]
        comparisons[str(k)] = {
            "harmful_flips": sum(harmful),
            "reverse_flips": sum(reverse),
            "net_accuracy_delta": (sum(reverse) - sum(harmful)) / n,
        }
        if k == 8:
            events = sum(harmful[i] for i in low)
            comparisons["8"]["low_k_only"] = {
                "n": len(low),
                "harmful_flips": events,
                "reverse_flips": sum(reverse[i] for i in low),
                "harmful_rate_upper95": upper_binomial(events, len(low)),
            }
    estimates = []
    for row, outcome in zip(rows, chosen):
        probe, fixed_wall = row.get("probe_ms"), outcome.get("wall_ms")
        estimates.append(None if probe is None or fixed_wall is None else probe + fixed_wall)
    return {
        "n": n,
        "fixed": {
            str(k): {"accuracy": sum(x["passed"] for x in fixed[k]) / n,
                     "wall_latency": latency([x.get("wall_ms") for x in fixed[k]])}
            for k in KS
        },
        "adaptive": {
            "accuracy": sum(x["passed"] for x in chosen) / n,
            "routes": {str(k): routes.count(k) for k in KS},
            "probe_plus_fixed_wall_estimate": latency(estimates),
            "versus_fixed": comparisons,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--tau-k4", type=float, required=True)
    parser.add_argument("--tau-k8", type=float, required=True)
    args = parser.parse_args()
    if not (finite(args.tau_k4) and finite(args.tau_k8) and args.tau_k4 < args.tau_k8):
        parser.error("thresholds must be finite and tau-k4 < tau-k8")
    try:
        calibration, cal_ids = read_rows(args.calibration)
        test, test_ids = read_rows(args.test)
        if cal_ids & test_ids:
            raise ValueError("calibration and test prompt IDs overlap")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = {
        "thresholds": {"tau_k4": args.tau_k4, "tau_k8": args.tau_k8},
        "notes": {
            "calibration": "Descriptive only if thresholds were tuned on these rows.",
            "test": "Bound assumes independent test prompts and a policy frozen before test access; not a production safety claim.",
            "latency": "Adaptive estimate is probe + selected fixed wall time, not measured adaptive latency. Partial timing samples need not align across policies.",
            "quality": "Only K varies; does not estimate the effect of changing thinking mode together with K.",
        },
        "calibration": summarize(calibration, args.tau_k4, args.tau_k8),
        "test": summarize(test, args.tau_k4, args.tau_k8),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
