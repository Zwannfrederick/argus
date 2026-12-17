#!/usr/bin/env python3
"""G2.9 Native GGUF Loader, Residency, and BufferPool Benchmark Suite.

Compares strictly like-for-like paths (metadata-only vs metadata-only; full mmap+registry
vs reference llama_model_load_from_file), separating cold vs warm runs and balancing arm
order across repeats to neutralize thermal & page-cache ordering bias.
"""

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path


def run_json_cmd(cmd: list[str], env: dict | None = None) -> dict:
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr[-1500:]}")
    for line in reversed(res.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"no JSON output from {' '.join(cmd)}:\n{res.stdout[-800:]}")


def summarize(records: list[dict], keys: list[str]) -> dict:
    out = {}
    for k in keys:
        vals = [r[k] for r in records if k in r and isinstance(r[k], (int, float))]
        if vals:
            out[k] = {
                "median": round(statistics.median(vals), 4),
                "min": round(min(vals), 4),
                "max": round(max(vals), 4),
                "n": len(vals),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-bin", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="tag=path[:ngl] entries")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    result = {
        "schema": "argus_g29_loader_bench_v1",
        "repeats": args.repeats,
        "order_policy": "balanced_ab_ba_interleaved",
        "models": {},
        "buffer_pool_lifecycle": None,
    }

    # 1. BufferPool repeated lifecycle benchmark (25 cycles x 20 iterations = 1,500 GPU/pinned/CPU ops)
    result["buffer_pool_lifecycle"] = run_json_cmd([args.bench_bin, "pool_lifecycle", "25"])

    # 2. Per-model like-for-like benchmarks (balanced order across repeats)
    for spec in args.models:
        tag, rest = spec.split("=", 1)
        if ":" in rest:
            mpath, ngl_s = rest.rsplit(":", 1)
            ngl = int(ngl_s)
        else:
            mpath, ngl = rest, 0

        # Cold first touch (first run of native_inspect before warming the model)
        cold_inspect = run_json_cmd([args.bench_bin, "native_inspect", mpath])

        # Warm balanced A/B/C/D repeats (interleaving order to avoid ordering bias)
        # Note: metadata-only comparison = native_inspect vs llama_vocab;
        #       mapped load comparison   = native_mmap    vs llama_full (for <= 6 GiB models).
        size_bytes = Path(mpath).stat().st_size
        run_full_llama = size_bytes <= (6 * 1024 * 1024 * 1024)
        base_arms = ["native_inspect", "llama_vocab", "native_mmap"] + (["llama_full"] if run_full_llama else [])

        by_arm: dict[str, list[dict]] = {a: [] for a in base_arms}
        for r in range(args.repeats):
            # Reverse order on odd repeats (ABBA balancing)
            order = list(base_arms) if (r % 2 == 0) else list(reversed(base_arms))
            for arm in order:
                if arm == "llama_full":
                    rec = run_json_cmd([args.bench_bin, arm, mpath, str(ngl)])
                else:
                    rec = run_json_cmd([args.bench_bin, arm, mpath])
                rec["repeat"] = r + 1
                by_arm[arm].append(rec)

        result["models"][tag] = {
            "filename": Path(mpath).name,
            "ngl_for_llama_full": ngl if run_full_llama else None,
            "cold_first_inspect": cold_inspect,
            "warm_summary": {
                "native_inspect": summarize(by_arm["native_inspect"], ["parse_ms", "first_access_ms", "cleanup_ms", "rss_mib", "pss_mib", "majflt_delta", "minflt_delta"]),
                "llama_vocab": summarize(by_arm["llama_vocab"], ["load_ms", "cleanup_ms", "rss_mib", "pss_mib", "vram_delta_mib", "majflt_delta", "minflt_delta"]),
                "native_mmap": summarize(by_arm["native_mmap"], ["load_map_ms", "first_access_ms", "cleanup_ms", "rss_mib", "pss_mib", "file_resident_mib", "majflt_delta", "minflt_delta"]),
                **(
                    {"llama_full": summarize(by_arm["llama_full"], ["load_ms", "cleanup_ms", "rss_mib", "pss_mib", "vram_delta_mib", "majflt_delta", "minflt_delta"])}
                    if run_full_llama else {}
                ),
            },
            "raw": by_arm,
        }
        wi = result["models"][tag]["warm_summary"]
        print(
            f"[{tag}] inspect={wi['native_inspect']['parse_ms']['median']:.2f}ms vs "
            f"llama_vocab={wi['llama_vocab']['load_ms']['median']:.2f}ms | "
            f"native_mmap={wi['native_mmap']['load_map_ms']['median']:.2f}ms (pss={wi['native_mmap']['pss_mib']['median']:.1f} MiB)"
            + (f" vs llama_full={wi['llama_full']['load_ms']['median']:.2f}ms (vram={wi['llama_full']['vram_delta_mib']['median']:.1f} MiB)" if run_full_llama else "")
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote G2.9 benchmark JSON -> {out_path}")


if __name__ == "__main__":
    main()
