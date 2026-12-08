#!/usr/bin/env bash
# E1-E3 on the dev split in one restartable run: baselines (E1), every strategy with and
# without the residual LLM pass (E2) and the router next to all strategies it can pick (E3).
#
# Rerun this script at any time (after a crash, Ctrl-C or a reboot): it continues where it
# stopped and redoes only missing or failed (task, matcher) pairs. It also restarts the run
# by itself if it stops, e.g. because Ollama went away, up to MAX_ATTEMPTS times.
#
#   scripts/e1_dev.sh                         # defaults below
#   MODEL=qwen2.5:7b THINK= scripts/e1_dev.sh # a non-thinking model: leave THINK empty
#   .venv/Scripts/semjoin status runs/e1-dev  # progress and health checks, any time
#   OUT=runs/e1-test-script EXTRA_ARGS="--max-tasks-per-type 1 --max-right 10" scripts/e1_dev.sh
#   OUT=runs/h1-dev MATCHERS="hybrid;cascade" scripts/e1_dev.sh   # any matcher set (router reports only if it has router)
#   SPLIT=test OUT=runs/e4-test scripts/e1_dev.sh                 # the final test run (E4/E5)
#
# Output: runs/e1-dev/ (results, summary.md, routing.md, tune.md) and runs/e1-dev.log.
set -u
cd "$(dirname "$0")/.."

MODEL=${MODEL-qwen3.6:35b-a3b}
THINK=${THINK-off}
OUT=${OUT-runs/e1-dev}
SPLIT=${SPLIT-dev}   # test: run once, after tuning on dev
MAX_ATTEMPTS=${MAX_ATTEMPTS-20}
EXTRA_ARGS=${EXTRA_ARGS-}   # e.g. "--max-tasks-per-type 1 --max-right 10" for a quick test
if [ -z "${SEMJOIN-}" ]; then
    if [ -x .venv/Scripts/semjoin ]; then SEMJOIN=.venv/Scripts/semjoin; else SEMJOIN=.venv/bin/semjoin; fi
fi

STRATS="acronym:residual=true;llm_gen:residual=true;transform:residual=true;autofj:residual=true;llm"
MATCHERS=${MATCHERS-"exact;normalized;fuzzy;autofj;transform;acronym;llm_gen;cascade;router;$STRATS"}
THINK_ARGS=()
[ -n "$THINK" ] && THINK_ARGS=(--ollama-think "$THINK")

mkdir -p "$(dirname "$OUT")"
exec > >(tee -a "$OUT.log") 2>&1
echo "=== $(date -Iseconds) e1_dev.sh: split=$SPLIT model=$MODEL think=${THINK:-unset} out=$OUT"

code=1
for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
    "$SEMJOIN" run --split "$SPLIT" --llm ollama --ollama-model "$MODEL" "${THINK_ARGS[@]}" \
        --out "$OUT" --resume --no-summary --matchers "$MATCHERS" $EXTRA_ARGS
    code=$?
    [ "$code" -eq 0 ] && break
    if [ "$code" -ge 2 ]; then
        echo "=== $(date -Iseconds) run failed with exit $code; a restart will not fix it, stopping"
        exit "$code"
    fi
    echo "=== $(date -Iseconds) run stopped (exit $code), attempt $attempt/$MAX_ATTEMPTS; restarting in 60 s"
    sleep 60
done
[ "$code" -eq 0 ] || { echo "=== giving up after $MAX_ATTEMPTS attempts"; exit "$code"; }

echo "=== $(date -Iseconds) run complete; summarizing"
if [[ ";$MATCHERS;" == *";router;"* ]]; then
    "$SEMJOIN" summarize "$OUT" --router router --strategies "$STRATS" > "$OUT/summarize.txt"
    "$SEMJOIN" tune "$OUT" > "$OUT/tune.md"
else
    "$SEMJOIN" summarize "$OUT" > "$OUT/summarize.txt"
fi
"$SEMJOIN" status "$OUT"
echo "=== $(date -Iseconds) done: $OUT/summary.md"
