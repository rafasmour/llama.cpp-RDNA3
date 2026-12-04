#!/bin/bash
# usage:  BLOCK_TIMEOUT=7200 ./gpublock.sh bash ab.sh <bin dir with llama-bench and llama-server>
# Interleaved A/B of ROCm runtime knobs on tg128 (llama-bench -p 0 -n 128 -r 5), one model after the other, inside ONE gpublock.
#   phase 1 screen  : every knob on the SCREEN model (Nemotron, the most launch bound), base - knob - base - knob - ... - base
#   phase 2 confirm : the knobs that moved the screen model by >= SCREEN_MIN_PCT, on all MODELS, same interleave
#   phase 3 combo   : the winners of phase 2 together (best value per knob name, at most 5) vs base on all MODELS
#   phase 4 hash    : specbench.py --modes greedy on Nemotron-DFlash: base twice, then every winner and the combination;
#                     text hashes must be identical (a debug knob that corrupts or hangs shows up here)
# Every run is wrapped in timeout 600; a hung run is killed (docker rm -f kern-ab) and recorded as rc!=0.
# Env: MODELS="nem gem q38 q4"  SCREEN_MODEL=nem  KNOBS="K=V K=V ..." (override the list)  REPS=5  RUN_TIMEOUT=600
#      SCREEN_MIN_PCT=0.5  MIN_PCT=1.0 (win threshold, ab-stats.py)  CONFIRM_ALL=1 (confirm every knob, long)  NO_EXTRAS=1
#      CONFIRM_MAX=6 (at most this many screen survivors, best first)  SKIP_HASH=1  OUT=<dir>  DRYRUN=1 (print the commands, run nothing; works without the GPU and without a lock)
# Results: $OUT/runs.jsonl (per run), $OUT/summary.txt (tables and the final line), $OUT/*.err (llama-bench stderr).
# HIP_FORCE_DEV_KERNARG=1 is the baseline (hardcoded in gpurun.sh, as in production). A per-run knob is given with gpurun.sh -e, which
# docker applies AFTER the hardcoded -e, so '-e HIP_FORCE_DEV_KERNARG=0' really overrides it. (GPURUN_OPTS would NOT: it comes
# before the hardcoded -e's on the docker command line, so HIP_FORCE_DEV_KERNARG=0 given there is silently ignored.)
R=/home/tom/docker/projects/llama.cpp-RDNA3; K=${AB_KERN:-$R/build-bins/kern}; TB=${AB_TB:-$R/build-bins/tools/bench}   # AB_* only for the CPU self test with a fake gpurun.sh
W=$(cd "$(dirname "$0")" && pwd)
BIN=$1
[ -n "$BIN" ] && [ -d "$BIN" ] && BIN=$(cd "$BIN" && pwd)
if [ -z "$DRYRUN" ]; then
    [ -x "$BIN/llama-bench" ] && [ -x "$BIN/llama-server" ] || { echo "usage: $0 <bin dir with llama-bench and llama-server>" >&2; exit 2; }
fi
[ -n "$DRYRUN" ] && [ -z "$BIN" ] && BIN=/path/to/bin
OUT=${OUT:-$W/results/$(date -u +%Y%m%d-%H%M)}
REPS=${REPS:-5}; RUN_TIMEOUT=${RUN_TIMEOUT:-600}
SCREEN_MODEL=${SCREEN_MODEL:-nem}; MODELS=${MODELS:-nem gem q38 q4}; SCREEN_MIN_PCT=${SCREEN_MIN_PCT:-0.5}
export MIN_PCT=${MIN_PCT:-1.0} GPURUN_MEM=${GPURUN_MEM:-12g}
mkdir -p "$OUT"; RUNS=$OUT/runs.jsonl; SUM=$OUT/summary.txt; : > $RUNS
say() { echo "[$(date -u '+%F %T')] $*" | tee -a $SUM; }

# ---- models (paths relative to /models; same as the tonight preamble) ----
Q4P=qwen/qwen-4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
declare -A MP MA
MP[nem]=nemotron/nemotron-3.5-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q5_K_XL.gguf; MA[nem]='-ctk f16 -ctv f16 -b 2048 -ub 1024'
MP[gem]=gemma/gemma-4-31b-it/gemma-4-31B-it-UD-IQ3_XXS.gguf;                          MA[gem]='-ctk q8_0 -ctv q8_0 -b 1024 -ub 512'
MP[q38]=qwen/qwen-3.8-27b/Qwen3.8-27B-Q4_0.gguf;                                      MA[q38]='-ctk q8_0 -ctv q8_0 -b 1024 -ub 512'
MP[q4]=$Q4P;                                                                          MA[q4]='-ctk q8_0 -ctv q8_0 -ncmoe 11 -b 1024 -ub 512'
MD=/home/tom/docker/homelab/llama-cpp/models

model_ready() {   # the file exists and (Qwen4) both splits are complete: no download in progress
    [ -n "$DRYRUN" ] && return 0
    [ -f "$MD/${MP[$1]}" ] || return 1
    if [ "$1" = q4 ]; then
        [ -f "$MD/${Q4P/00001-of/00002-of}" ] || return 1
        [ -z "$(find "$MD/qwen/qwen-4-35b-a3b" -name '*.incomplete' -o -name '.*.parts' -type d 2>/dev/null | head -1)" ] || return 1
    fi
    return 0
}

# ---- knob list (task list + extras found in the library) ----
KNOBS_DEFAULT="HIP_FORCE_DEV_KERNARG=0
DEBUG_CLR_AQL_BARRIER_OPT=0
DEBUG_CLR_AQL_BARRIER_OPT=1
DEBUG_CLR_DIRECT_DOORBELL=1
DEBUG_CLR_DOORBELL_SKIP=1
ROC_USE_FGS_KERNARG=0
ROC_USE_FGS_KERNARG=1
DEBUG_CLR_BLIT_KERNARG_OPT=1
ROC_SKIP_KERNEL_ARG_COPY=1
GPU_USE_DEVICE_QUEUE=1
ROC_AQL_QUEUE_SIZE=4096
ROC_AQL_QUEUE_SIZE=16384
ROC_AQL_QUEUE_SIZE=65536
DEBUG_CLR_BATCH_CPU_SYNC_SIZE=0
DEBUG_CLR_BATCH_CPU_SYNC_SIZE=1
DEBUG_CLR_MAX_BATCH_SIZE=256
DEBUG_CLR_MAX_BATCH_SIZE=1024
ROC_SYSTEM_SCOPE_SIGNAL=0
ROC_CPU_WAIT_FOR_SIGNAL=0
GPU_MAX_HW_QUEUES=1
GPU_MAX_HW_QUEUES=4"
# found by strings in the same libs, not in the task list; semantics/defaults unknown (names only), so values are a guess
KNOBS_EXTRA="DEBUG_CLR_AQL_DEV_QUEUE=1
AMD_DIRECT_DISPATCH=1
DEBUG_HIP_GRAPH_CLASSIC_PATH=1"
if [ -n "$KNOBS" ]; then KL=$(echo "$KNOBS" | tr ' ' '\n')
else KL=$KNOBS_DEFAULT; [ -z "$NO_EXTRAS" ] && KL="$KL
$KNOBS_EXTRA"; fi
# skip knobs whose name is not in this ROCm
KNOB_LIST=()
while read -r kv; do
    [ -z "$kv" ] && continue
    if grep -qx "${kv%%=*}" $W/knobs.txt; then KNOB_LIST+=("$kv"); else say "skip $kv: not in knobs.txt (not present in this ROCm)"; fi
done <<< "$KL"

# ---- one llama-bench run: run_bench <phase> <model key> <label: base | K=V [K=V...]> ----
SEQ=0; BASE_FAIL=0
run_bench() {
    local phase=$1 m=$2 label=$3 envs=() k tag f rc t0
    if [ "$label" != base ]; then for k in $label; do envs+=(-e "$k"); done; fi
    SEQ=$((SEQ + 1)); tag=ab-$phase-$m-$SEQ; f=$OUT/$tag
    local cmd=($K/gpurun.sh -n kern-ab "${envs[@]}" $BIN/llama-bench -lm dio -m /models/${MP[$m]} -ngl 99 -fa on ${MA[$m]} -p 0 -n 128 -r $REPS -o jsonl)
    if [ -n "$DRYRUN" ]; then echo "DRYRUN #$SEQ $phase $m [$label]: timeout -k 20 $RUN_TIMEOUT ${cmd[*]}"; return 0; fi
    t0=$(date +%s)
    timeout -k 20 $RUN_TIMEOUT "${cmd[@]}" > $f.jsonl 2> $f.err; rc=$?
    if [ $rc -ne 0 ]; then docker rm -f kern-ab > /dev/null 2>&1; fi   # our own container only
    python3 -I - "$f.jsonl" "$RUNS" "$SEQ" "$phase" "$m" "$label" "$rc" <<'PY'
import sys, json, statistics as st
f, runs, seq, phase, m, label, rc = sys.argv[1:]
s = []
try:
    for l in open(f):
        if l.startswith('{'):
            s += json.loads(l).get('samples_ts') or []
except Exception:
    pass
rec = dict(seq=int(seq), phase=phase, model=m, label=label, rc=int(rc))
if s and int(rc) == 0:
    rec.update(median=st.median(s), mean=st.mean(s), stdev=st.stdev(s) if len(s) > 1 else 0.0, samples=s)
else:
    rec['rc'] = int(rc) or 1
open(runs, 'a').write(json.dumps(rec) + '\n')
print('%-8s %-4s %-40s rc=%s %s' % (phase, m, label, rec['rc'], ('median %.2f t/s [%s]' % (rec['median'], ' '.join('%.1f' % x for x in s))) if 'median' in rec else 'NO RESULT'))
PY
    tail -n1 $RUNS | grep -q '"rc": 0' && { [ "$label" = base ] && BASE_FAIL=0; return 0; }
    if [ "$label" = base ]; then BASE_FAIL=$((BASE_FAIL + 1)); fi
    if [ $BASE_FAIL -ge 2 ]; then say "two baseline runs failed in a row: aborting (GPU or image problem, see $f.err)"; exit 3; fi
    return 1
}

# ---- interleaved sweep: sweep <phase> <model> <label>... : base, l1, base, l2, ..., base ----
sweep() {
    local phase=$1 m=$2; shift 2
    [ $# -eq 0 ] && return 0
    run_bench $phase $m base
    for l in "$@"; do run_bench $phase $m "$l"; run_bench $phase $m base; done
}

say "ROCm knob A/B: bin=$BIN out=$OUT models='$MODELS' reps=$REPS min=${MIN_PCT}% screen_min=${SCREEN_MIN_PCT}% ${DRYRUN:+DRYRUN}"
say "knobs (${#KNOB_LIST[@]}): ${KNOB_LIST[*]}"
READY=(); for m in $MODELS; do if model_ready $m; then READY+=($m); else say "skip model $m: GGUF missing or download in progress"; fi; done
[ ${#READY[@]} -eq 0 ] && { say "no model available"; exit 4; }
case " ${READY[*]} " in *" $SCREEN_MODEL "*) ;; *) SCREEN_MODEL=${READY[0]}; say "screen model not available, using $SCREEN_MODEL";; esac

# ---- phase 1: screen ----
say "== phase 1: screen on $SCREEN_MODEL"
sweep screen $SCREEN_MODEL "${KNOB_LIST[@]}"
if [ -n "$DRYRUN" ]; then SURV=("${KNOB_LIST[@]:0:2}")
else
    python3 -I $W/ab-stats.py $RUNS table screen | tee -a $SUM
    if [ -n "$CONFIRM_ALL" ]; then SURV=("${KNOB_LIST[@]}"); else mapfile -t SURV < <(python3 -I $W/ab-stats.py $RUNS screen $SCREEN_MIN_PCT ${CONFIRM_MAX:-6}); fi
fi
say "screen survivors (${#SURV[@]}): ${SURV[*]}"

# ---- phase 2: confirm on every model ----
WIN=""
if [ ${#SURV[@]} -gt 0 ]; then
    say "== phase 2: confirm"
    for m in "${READY[@]}"; do sweep confirm $m "${SURV[@]}"; done
    if [ -n "$DRYRUN" ]; then WIN="${KNOB_LIST[0]} ${KNOB_LIST[1]}"
    else python3 -I $W/ab-stats.py $RUNS table confirm | tee -a $SUM; WIN=$(python3 -I $W/ab-stats.py $RUNS winners 2>> $SUM); fi
fi
say "winners (> ${MIN_PCT}% beyond spread, no model loses): ${WIN:-none}"

# ---- phase 3: combination ----
if [ -n "$WIN" ]; then
    say "== phase 3: combination [$WIN]"
    for m in "${READY[@]}"; do sweep combo $m "$WIN"; done
    [ -z "$DRYRUN" ] && python3 -I $W/ab-stats.py $RUNS combo | tee -a $SUM
fi

# ---- phase 4: greedy text hash on Nemotron-DFlash (the 392-launches-per-token case) ----
hash_run() {   # hash_run <tag> <knob list: "" | "K=V K=V">
    local tag=$1 knobs=$2 k opts="" sbe=""
    for k in $knobs; do if [ "${k%%=*}" = HIP_FORCE_DEV_KERNARG ]; then sbe=$k; else opts="$opts -e $k"; fi; done   # gpurun.sh -e (SB_ENV) is the only way past the hardcoded =1
    local args=(); mapfile -t args < <(python3 -I $TB/preset2args.py nemotron-3.5-bolt-e4b-dflash --set parallel=1 --set ctx-size=16384 --unset mmproj)
    if [ -n "$DRYRUN" ]; then echo "DRYRUN hash $tag [$knobs]: GPURUN_OPTS='$opts' SB_ENV='$sbe' timeout -k 30 $((RUN_TIMEOUT * 2)) python3 -I $TB/specbench.py $tag $BIN --n 128 --modes greedy --out $OUT/hash.jsonl -- ${args[*]}"; return 0; fi
    GPURUN_OPTS="$opts" SB_ENV="$sbe" timeout -k 30 $((RUN_TIMEOUT * 2)) python3 -I $TB/specbench.py $tag $BIN --n 128 --modes greedy --out $OUT/hash.jsonl -- "${args[@]}" > $OUT/$tag.log 2>&1
    local rc=$?; [ $rc -ne 0 ] && { docker rm -f rdna3-spec-srv > /dev/null 2>&1; say "$tag: specbench rc=$rc (see $OUT/$tag.log)"; }   # rdna3-spec-srv = specbench's own container name
    return 0
}
if [ -z "$SKIP_HASH" ] && [ -n "$WIN" ] && model_ready nem; then
    say "== phase 4: greedy hash (Nemotron DFlash, specbench --modes greedy --n 128)"
    : > $OUT/hash.jsonl
    hash_run hash-base1 ""; hash_run hash-base2 ""
    for k in $WIN; do hash_run "hash-$k" "$k"; done
    [ $(echo $WIN | wc -w) -gt 1 ] && hash_run hash-combo "$WIN"
    [ -z "$DRYRUN" ] && python3 -I - $OUT/hash.jsonl <<'PY' | tee -a $SUM
import sys, json
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
base = [r for r in rows if r['tag'] in ('hash-base1', 'hash-base2')]
ref = base[0]['hashes'] if base else None
if len(base) == 2 and base[0]['hashes'] != base[1]['hashes']:
    print('HASH: the baseline is not deterministic between two runs (%s vs %s): the check is inconclusive' % (base[0]['hashes'], base[1]['hashes']))
for r in rows:
    same = ref is not None and r['hashes'] == ref
    print('HASH %-40s tps %7.2f  hashes %s  %s' % (r['tag'], r['tps'], ' '.join(r['hashes']), 'IDENTICAL' if same else 'DIFFERENT'))
PY
else
    say "== phase 4 skipped (no winner, SKIP_HASH, or no Nemotron)"
fi

say "== FINAL"
if [ -n "$DRYRUN" ]; then say "DRYRUN done"; exit 0; fi
python3 -I - $OUT/hash.jsonl "$WIN" <<'PY' | tee -a $SUM
import sys, json, os
win = sys.argv[2]
if not win:
    print('BEST: no knob beats the baseline by more than the threshold and the run-to-run spread. Keep production as is.'); sys.exit(0)
ok = None
if os.path.exists(sys.argv[1]):
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
    base = [r for r in rows if r['tag'].startswith('hash-base')]
    ok = {r['tag']: base and r['hashes'] == base[0]['hashes'] for r in rows if not r['tag'].startswith('hash-base')}
print('BEST combination candidate: %s' % win)
print('  greedy hash: %s' % ('NOT CHECKED' if not ok else ('ALL IDENTICAL' if all(ok.values()) else 'DIFFERENT -> DO NOT USE: ' + ', '.join(k for k, v in ok.items() if not v))))
print('  Decision (README): adopt only if tg > 1% beyond spread on the models above AND every hash IDENTICAL, and only with the user approval.')
PY
