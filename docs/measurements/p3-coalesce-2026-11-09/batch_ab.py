#!/usr/bin/env python3
"""-b A/B on the production launch plan: prefill time, major faults, disk reads. Port 8081."""
import json, os, signal, subprocess, sys, time
from argparse import Namespace
from pathlib import Path

ROOT = Path("/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix")
sys.path.insert(0, str(ROOT))
import httpx  # noqa: E402
from scripts.argus_service import apply_config, plan_llama_server_launch  # noqa: E402

PORT = 8081
OUT = Path(__file__).with_name("batch_ab_results.json")
LOG = OUT.with_suffix(".log")
TEXT = (ROOT / "README.md").read_text() + (ROOT / "CHANGELOG.md").read_text()
P0 = TEXT[:14000]                 # ~3.5K tokens: cold prefill, > default n_batch 2048
P1 = TEXT[:15200]                 # +~300 tokens incremental
P2 = TEXT[:18200]                 # +~750 tokens incremental
CONFIGS = [("b2048 (default)", None), ("b131072", 131072), ("b2048 again", None)]


def proc_stats(pid):
    majflt = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[9])
    io = dict(l.split(": ") for l in Path(f"/proc/{pid}/io").read_text().splitlines())
    mem = dict(l.split(":") for l in Path("/proc/meminfo").read_text().splitlines())
    return majflt, int(io["read_bytes"]), int(mem["MemAvailable"].split()[0]) // 1024


def vram_used():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.strip() or 0)


def server_pid(proc):  # launcher may exec; the server is the session leader or its child
    kids = subprocess.run(["pgrep", "-s", str(proc.pid), "-x", "llama-server"],
                          capture_output=True, text=True).stdout.split()
    return int(kids[0]) if kids else proc.pid


def complete(prompt):
    r = httpx.post(f"http://127.0.0.1:{PORT}/completion", timeout=1800, json={
        "prompt": prompt, "n_predict": 8, "temperature": 0, "cache_prompt": True})
    r.raise_for_status()
    t = r.json()["timings"]
    return t["prompt_n"], t["prompt_ms"]


def one(label, batch):
    args = apply_config(Namespace(llama_server_port=PORT))
    cmd, env, _, summary = plan_llama_server_launch(args)
    if batch:
        cmd = cmd + ["-b", str(batch)]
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
            res = {"load_s": round(time.time() - t0, 1), "vram_mib_after_load": vram_used(), "steps": []}
            for name, prompt in (("cold P0", P0), ("incr P1", P1), ("incr P2", P2)):
                f0, r0, _ = proc_stats(pid)
                n, ms = complete(prompt)
                f1, r1, avail = proc_stats(pid)
                step = {"step": name, "prompt_n": n, "prompt_s": round(ms / 1000, 2),
                        "tok_s": round(n / (ms / 1000), 1), "majflt": f1 - f0,
                        "disk_read_mib": round((r1 - r0) / 2**20, 1), "mem_avail_mib": avail}
                res["steps"].append(step)
                print("  ", step, flush=True)
            res["vram_mib_peak_end"] = vram_used()
            return res
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=60)


def main():
    results = {}
    for label, batch in CONFIGS:
        results[label] = one(label, batch)
        OUT.write_text(json.dumps(results, indent=1))
        time.sleep(5)


if __name__ == "__main__":
    main()
