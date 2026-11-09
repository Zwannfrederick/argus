#!/usr/bin/env python3
"""ARGUS_P3_COALESCE A/B: raw completion steps + a 3-turn chat (prefix reuse visible in prompt_n)."""
import json, os, signal, subprocess, sys, time
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import httpx  # noqa: E402
from batch_ab import P0, P1, P2, PORT, TEXT, complete, proc_stats, server_pid  # noqa: E402
from scripts.argus_service import apply_config, plan_llama_server_launch  # noqa: E402

OUT = Path(__file__).with_name("coalesce_ab_results.json")
LOG = OUT.with_suffix(".log")
CONFIGS = [("coalesce=0", "0"), ("coalesce=1", "1"), ("coalesce=0 again", "0")]
DOC = TEXT[20000:34000]
USER2 = "Şimdi şu ek bilgiyi de dikkate al:\n" + TEXT[34000:35200] + "\nKısaca özetle."
USER3 = "Son olarak bunu da ekle:\n" + TEXT[35200:38200] + "\nTek paragrafta yorumla."


def chat(messages):
    r = httpx.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", timeout=1800, json={
        "messages": messages, "max_tokens": 48, "temperature": 0, "seed": 2026,
        "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    j = r.json()
    return j["choices"][0]["message"]["content"], j["timings"]


def one(label, flag):
    args = apply_config(Namespace(llama_server_port=PORT))
    cmd, env, _, summary = plan_llama_server_launch(args)
    env = {**env, "ARGUS_P3_COALESCE": flag}
    print(f"== {label}: {summary}", flush=True)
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
            pid = server_pid(proc)
            steps = []

            def record(name, fn):
                f0, _, _ = proc_stats(pid)
                n, ms = fn()
                f1, _, _ = proc_stats(pid)
                s = {"step": name, "prompt_n": n, "prompt_s": round(ms / 1000, 2), "majflt": f1 - f0}
                steps.append(s)
                print("  ", s, flush=True)

            record("raw cold", lambda: complete(P0))
            record("raw +~300", lambda: complete(P1))
            record("raw +~750", lambda: complete(P2))
            msgs = [{"role": "system", "content": "Sen yardımcı bir asistansın."},
                    {"role": "user", "content": "Bu belgeyi oku:\n" + DOC}]
            for name, nxt in (("chat turn1", None), ("chat turn2", USER2), ("chat turn3", USER3)):
                if nxt:
                    msgs.append({"role": "user", "content": nxt})
                holder = {}

                def go():
                    holder["reply"], t = chat(msgs)
                    return t["prompt_n"], t["prompt_ms"]
                record(name, go)
                msgs.append({"role": "assistant", "content": holder["reply"]})
            return {"steps": steps}
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=60)


def main():
    results = {}
    for label, flag in CONFIGS:
        results[label] = one(label, flag)
        OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        time.sleep(5)


if __name__ == "__main__":
    main()
