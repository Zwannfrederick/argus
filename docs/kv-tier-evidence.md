# KV placement evidence, before a new tier policy

This is a local experiment worksheet, not a placement change. The public [November mirror ledger](measurements/kv-mirror-2026-11-09/README.md) is useful prior evidence, not a new A/B: it lacks request and binary hashes, per-request telemetry deltas, and true memory peaks. Its archived launcher also depends on older tooling. This worksheet uses the existing patched llama-server, /props, startup logs, and needle workload instead.

## Same-capacity comparison

Use one physical CUDA machine and one pinned ARGUS llama-server build. Keep the same model file and quant, experts, layer placement, threads, batch size, flash attention, prompt, seed, generation budget, and server port. Run at a context capacity that fits in **all** arms first. Start a fresh server for each trial, with one slot, no other requests, and no unrelated GPU work. Alternate arm order and repeat the same cases, e.g. 3+ trials of each short and long case. Use temperature 0, fixed K, no VoC/MTP, no KV reuse, no context shifting, and the same LoRA/template (or neither). Use synthetic material with exact needle answers at multiple depths; include non-needle correctness checks separately. A single successful needle is not proof of general quality.

Adjust the model, K, expert offload, layer/thread counts and context for your hardware; **keep them identical across arms**. If the build will not accept these placements or report the required evidence, record the arm unsupported rather than substituting a different backend.

~~~sh
SERVER="$(realpath /path/to/argus-patched/llama-server)"
MODEL="$(realpath /path/to/model.gguf)"  # single-shard example
CTX=8192; K=8; SEED=2026; PORT=17081
COMMON=("$SERVER" -m "$MODEL" --host 127.0.0.1 --port "$PORT" \
        -c "$CTX" -np 1 -ngl 99 -ncmoe 30 -t 4 -tb 6 \
        -fa on -ctk q4_0 -ctv q4_0 --no-context-shift -lv 4)
export ARGUS_AUTO=1 ARGUS_ADAPTIVE_MTP=0
unset ARGUS_VOC_DIR
ASSET_ID=$(sha256sum "$MODEL" | awk '{print $1}')
SERVER_ID=$(sha256sum "$SERVER" | awk '{print $1}')
# For sharded models hash a manifest of every shard checksum in model order.
# For each trial choose one arm, not all concurrently:
ARM=native   # native | s1-same | s1-f16
EXTRA=(); FORCE=0
case "$ARM" in
  native)   ;;
  s1-same) EXTRA=(-nkvo) ;;
  s1-f16)  EXTRA=(-nkvo); FORCE=1 ;;
  *) echo "Unknown arm" >&2; exit 2 ;;
esac
OUT="local-kv-results/$ARM-$CTX-case1-r${REPEAT_ID:-0}"; mkdir -p "$OUT"
printf '%s\0' "${COMMON[@]}" "${EXTRA[@]}" | jq -Rs 'split("\u0000") | map(select(length>0))' > "$OUT/argv.json"
ARGUS_KV_MIRROR_F16="$FORCE" "${COMMON[@]}" "${EXTRA[@]}" > "$OUT/server.log" 2>&1 &
PID=$!
URL="http://127.0.0.1:$PORT"
# Allow up to 15 minutes, but stop immediately when the child exits.
ready=false
for _ in $(seq 1 450); do
  if curl -fsS "$URL/health" >/dev/null 2>&1; then ready=true; break; fi
  kill -0 "$PID" 2>/dev/null || break
  sleep 2
done
if [ "$ready" != true ]; then kill -TERM "$PID" 2>/dev/null; echo "Not ready: $OUT/server.log" >&2; exit 1; fi
curl -fsS "$URL/props" > "$OUT/before.json"
# case1.txt is UTF-8 and includes an expected needle answer; keep it locally.
jq -n --rawfile prompt case1.txt --argjson k "$K" --argjson seed "$SEED" \
   '{prompt:$prompt,temperature:0,seed:$seed,moe_top_k:$k,n_predict:128,
     cache_prompt:false,stream:false}' > "$OUT/request.json"
curl -fsS -H 'Content-Type: application/json' --data-binary @"$OUT/request.json" \
     -o "$OUT/result.json" -w '%{time_total}\n' "$URL/completion" > "$OUT/wall_s"
curl -fsS "$URL/props" > "$OUT/after.json"
jq -rj '.content' "$OUT/result.json" | sha256sum    # exact UTF-8 output, without an appended newline
jq '.timings | {prompt_n,predicted_n}' "$OUT/result.json"
grep '^VmHWM:' "/proc/$PID/status"                 # server's peak RSS in KiB, ÷ 1024 for MiB
kill -TERM "$PID"; wait "$PID" || :
~~~

Record GPU memory consistently (baseline and sampling interval in your notes; ideally process-attributed peak). End-of-request VRAM is **not** peak. Non-streaming curl's time_total is end-to-end for this single request. Only record TTFT if you measure monotonic time to the first generated token in a separate but equivalently configured streaming capture; do not relabel prefill ms or time to HTTP headers. Leave unavailable values absent/null. Always inspect that actual prompt and generated counts fit the allocation; do not run overflowing inputs with context shift and call them matched.

Collect one JSON record per arm/case/repeat, using the same workload hash and repeat ID across placements. Example row assembly (set RETRIEVAL_OK to the independently scored true/false before running; set the optional numeric peak variables when measured):

~~~sh
: "${RETRIEVAL_OK:?set independently to true or false after inspecting the answer}"
jq -n --arg arm "$ARM" --arg model "$ASSET_ID" --arg server "$SERVER_ID" \
  --arg work "$(sha256sum case1.txt | awk '{print $1}')" \
  --arg req "$(sha256sum "$OUT/request.json" | awk '{print $1}')" \
  --arg answer "$(jq -rj '.content' "$OUT/result.json" | sha256sum | awk '{print $1}')" \
  --argjson ctx "$CTX" --argjson k "$K" --argjson seed "$SEED" --argjson repeat "${REPEAT_ID:-0}" \
  --argjson correct "$RETRIEVAL_OK" --argjson vram "${PEAK_VRAM_MIB:-null}" --argjson rss "${PEAK_RSS_MIB:-null}" \
  --arg force "$FORCE" --rawfile startup "$OUT/server.log" --rawfile wall "$OUT/wall_s" \
  --slurpfile before "$OUT/before.json" --slurpfile after "$OUT/after.json" \
  --slurpfile argv "$OUT/argv.json" --slurpfile result "$OUT/result.json" \
  '{arm:$arm,ctx:$ctx,k:$k,seed:$seed,repeat:$repeat,ctk:"q4_0",ctv:"q4_0",
    model_sha256:$model,server_sha256:$server,workload_sha256:$work,request_sha256:$req,
    output_sha256:$answer,retrieval_ok:$correct,prompt_tokens:$result[0].timings.prompt_n,
    output_tokens:$result[0].timings.predicted_n,wall_ms:(($wall|tonumber)*1000),
    peak_vram_mib:$vram,peak_rss_mib:$rss,
    evidence:{argv:$argv[0],ARGUS_KV_MIRROR_F16:$force,startup:($startup|split("\n")),
    before:$before[0],after:$after[0]}}' > "$OUT/row.json"
# Give every measured trial a unique directory; include only the selected experiment's rows.
jq -s . local-kv-results/*/row.json > paired-rows.json
~~~

Required fields:

| fields | capture |
|---|---|
| arm, ctx, k, ctk, ctv, seed, repeat | actual trial settings, repeat is an integer |
| model_sha256, server_sha256 | checksums above |
| workload_sha256, request_sha256 | sha256sum of case file and exact request.json respectively |
| prompt_tokens, output_tokens | result.json timings.prompt_n and timings.predicted_n |
| output_sha256, retrieval_ok | output digest above and independent Boolean grade against the case answer |
| evidence.argv, evidence.ARGUS_KV_MIRROR_F16, evidence.startup | argv.json array, exact "0"/"1" override (or null if unset), startup log lines array |
| evidence.before, evidence.after | unmodified /props JSON objects, each with its full argus object |
| ttft_ms, wall_ms, peak_vram_mib, peak_rss_mib | optional independent measurements; convert seconds to milliseconds |

The comparator rejects mismatched binaries/model, request/seed/K/codecs, prompt token counts, noncontrollable launch changes, absent native CUDA KV allocation, and S1 that was allocated but not exercised. F16 is used only where Q4_0/Q8_0 host KV is supported; require both the actual override and an observed increase in mirror bytes/cell over the same-codec S1 arm. This is corroboration of the source-controlled override, not a directly exported runtime tensor dtype. Hash parity means exact **output text**, not token IDs or quality equivalence. Positive latency or memory deltas mean the tested arm used more of that metric. Counters are per-request deltas, not whole-server totals. Do not publish requests, logs, credentials, or private file paths.

~~~sh
python3 scripts/compare_kv_tiers.py --self-test
python3 scripts/compare_kv_tiers.py paired-rows.json > paired-report.json
~~~

## Fixed-budget frontier (separate experiment)

Choose RAM/VRAM caps before measuring, e.g. 3.6 GiB allocated device-memory cap (3686 MiB) and 25 GiB process-RSS cap (25600 MiB). Increase **measured filled prompt length** separately from allocated context; record both. Run the same cases, allocation sweep, grading, and greedy generation budget across arms wherever feasible. Include enough headroom for generation and the desktop. Keep request cases and their hashes pinned at each prompt length. Record start failures, OOMs, drops and unsupported arms in a separate ledger (the comparator takes completed rows and never counts an absent case as passed/failed).

~~~sh
python3 scripts/compare_kv_tiers.py --mode frontier \
  --max-vram-mib 3686 --max-rss-mib 25600 frontier-rows.json > frontier-report.json
~~~

Each observed result must retrieve correctly in **all** repeats and meet all provided caps to be marked within budget. Missing peaks leave the group unmeasured. Cross-capacity results are not output-parity tests or evidence that one arm is intrinsically faster. Start with equal-capacity latency/quality and measured memory; advance any new hot/cold KV work only if that evidence or a reproducible fixed-budget capacity win justifies it.
