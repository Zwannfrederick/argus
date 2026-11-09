#!/usr/bin/env python3
"""MTP / speculative A/B on the production launch plan, port 8081, config.json untouched."""
import json, os, signal, subprocess, sys, time
from argparse import Namespace
from pathlib import Path

ROOT = Path("/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix")
sys.path.insert(0, str(ROOT))
import httpx  # noqa: E402
from scripts.argus_service import apply_config, plan_llama_server_launch  # noqa: E402

M = ROOT / "scratch" / "models"
MTP = str(M / "Qwen3.6-35B-A3B-UD-Q4_K_M-MTP.gguf")
HER = str(M / "Qwen3.6-35B-A3B-uncensored-heretic.i1-Q4_K_S.gguf")
CONFIGS = [  # (label, model, spec_type, n_max)
    ("mtp-gguf none", MTP, "none", 4),
    ("mtp-gguf draft-mtp n2", MTP, "draft-mtp", 2),
    ("mtp-gguf ngram-mod n4", MTP, "ngram-mod", 4),
    ("mtp-gguf draft-mtp,ngram-mod n2", MTP, "draft-mtp,ngram-mod", 2),
    ("heretic none", HER, "none", 4),
    ("heretic ngram-mod n4 (prod)", HER, "ngram-mod", 4),
]
PROMPTS = {
    "code": "Python ile LRU Cache veri yapısını O(1) get ve put karmaşıklığıyla OrderedDict kullanmadan, "
            "çift yönlü bağlı liste ve hash table ile sıfırdan implement et. Kod temiz ve type-hintli olsun.",
    "prose": "Bir dizüstü bilgisayarda büyük dil modeli çalıştırırken VRAM, RAM ve PCIe bant genişliğinin "
             "rolünü teknik olmayan birine anlatan dört paragraflık bir yazı yaz.",
}
PORT, N_PRED, RUNS = 8081, 384, 2
OUT = Path(__file__).with_name("mtp_ab_results.json")


def launch(model, spec, n_max, log):
    args = apply_config(Namespace(llama_server_model=model, spec_type=spec, spec_draft_n_max=n_max,
                                  llama_server_port=PORT, num_ctx=int(os.environ.get("AB_CTX", "32768"))))
    cmd, env, _, summary = plan_llama_server_launch(args)
    print("  launch:", summary, flush=True)
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def wait_healthy(proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited rc={proc.returncode}")
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                return time.time() - t0
        except httpx.HTTPError:
            pass
        time.sleep(2)
    raise TimeoutError("server never became healthy")


def run(prompt, n_pred):
    r = httpx.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", timeout=900, json={
        "messages": [{"role": "user", "content": prompt}], "max_tokens": n_pred,
        "temperature": 0, "seed": 2026, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    t = r.json()["timings"]
    return {k: t.get(k) for k in ("predicted_n", "predicted_per_second", "prompt_per_second",
                                  "draft_n", "draft_n_accepted")}


def main():
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for label, model, spec, n_max in CONFIGS:
        if label in results:
            continue
        print(f"== {label}", flush=True)
        with open(OUT.with_suffix(".log"), "ab") as log:
            proc = launch(model, spec, n_max, log)
            try:
                load_s = wait_healthy(proc)
                run("Merhaba", 16)  # warmup
                runs = {p: [run(PROMPTS[p], N_PRED) for _ in range(RUNS)] for p in PROMPTS}
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=60)
        results[label] = {"load_s": round(load_s, 1), "runs": runs}
        for p, rs in runs.items():
            print(f"  {p}: " + ", ".join(f"{r['predicted_per_second']:.2f} tok/s"
                                         f" acc {r['draft_n_accepted']}/{r['draft_n']}" for r in rs), flush=True)
        OUT.write_text(json.dumps(results, indent=1))
        time.sleep(3)


if __name__ == "__main__":
    main()
