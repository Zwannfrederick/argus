#!/usr/bin/env python3
"""Quantized vs F16 S1 mirror at ~96K filled context: mirrored cells, VRAM, decode, needle. Port 8081."""
import json, os, re, signal, subprocess, sys, time
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import httpx  # noqa: E402
from batch_ab import PORT, ROOT, vram_used  # noqa: E402
from scripts.argus_service import apply_config, plan_llama_server_launch  # noqa: E402

OUT = Path(__file__).with_name("mirror_ab_nkvo_results.json")
LOG = OUT.with_suffix(".log")
CONFIGS = [("nkvo + quantized mirror", {}), ("nkvo + f16 mirror", {"ARGUS_KV_MIRROR_F16": "1"})]
TARGET_CHARS = int(os.environ.get("AB_CHARS", "330000"))
NEEDLE = "IMPORTANT NOTE: the secret release code is 739215."


def corpus():
    parts, total = [], 0
    for f in sorted((ROOT / "argus_cache").rglob("*")):
        if f.suffix in (".py", ".cpp", ".h", ".cu") and total < TARGET_CHARS:
            t = f.read_text(errors="ignore")
            parts.append(f"\n# FILE {f.name}\n{t}")
            total += len(t)
    text = "".join(parts)[:TARGET_CHARS]
    cut = int(len(text) * 0.3)
    return text[:cut] + "\n" + NEEDLE + "\n" + text[cut:]


def one(label, extra_env, text):
    args = apply_config(Namespace(llama_server_port=PORT))
    cmd, env, _, summary = plan_llama_server_launch(args)
    cmd = cmd + ["-nkvo"]
    env = {**env, **extra_env}
    print(f"== {label}: {summary}", flush=True)
    start = LOG.stat().st_size if LOG.exists() else 0
    with open(LOG, "ab") as log:
        log.write(f"\n===== {label} =====\n".encode())
        log.flush()
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            t0 = time.time()
            while True:
                if proc.poll() is not None:
                    return {"error": f"exited rc={proc.returncode}"}
                try:
                    if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                if time.time() - t0 > 900:
                    return {"error": "never healthy"}
                time.sleep(2)
            r = httpx.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", timeout=3600, json={
                "messages": [{"role": "user", "content": text + "\n\nWhat is the secret release code? "
                              "Answer with the number first, then describe in a few sentences what this code base does."}],
                "max_tokens": 160, "temperature": 0, "seed": 2026, "chat_template_kwargs": {"enable_thinking": False}})
            r.raise_for_status()
            j = r.json()
            t = j["timings"]
            answer = j["choices"][0]["message"]["content"]
            vram = vram_used()
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=60)
    logtext = LOG.read_bytes()[start:].decode(errors="ignore")
    tiers = re.findall(r"ARGUS KV tiers: .*", logtext)
    s1 = re.findall(r"ARGUS S1: .*", logtext)
    res = {"prompt_n": t["prompt_n"], "prompt_s": round(t["prompt_ms"] / 1000, 1),
           "decode_tok_s": round(t["predicted_per_second"], 2), "predicted_n": t["predicted_n"],
           "vram_mib_end": vram, "needle_found": "739215" in answer, "answer_head": answer[:160],
           "tiers": tiers, "s1": s1}
    print("  ", json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main():
    text = corpus()
    results = {}
    for label, extra in CONFIGS:
        results[label] = one(label, extra, text)
        OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        time.sleep(5)


if __name__ == "__main__":
    main()
