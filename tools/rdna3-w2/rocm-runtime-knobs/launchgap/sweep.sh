#!/bin/bash
# usage: ./gpublock.sh bash sweep.sh [N=2000] [reps=5]   launchgap for the baseline and every knob (extra knobs: KNOBS="K=V K=V")
# Prints one block per knob; the 'gap med' column of the stream rows is the per-launch idle this ROCm adds. Each run has timeout 120.
# Output also in build-bins/tools/launchgap/results/<date>.txt. Takes no lock itself: run it inside gpublock.sh (or gpusmall.sh).
R=/home/tom/docker/projects/llama.cpp-RDNA3; K=$R/build-bins/kern; D=$R/build-bins/tools/launchgap
N=${1:-2000}; REPS=${2:-5}
[ -x $D/launchgap ] || { echo "build it first: $D/build.sh" >&2; exit 2; }
KN=${KNOBS:-"HIP_FORCE_DEV_KERNARG=0 DEBUG_CLR_AQL_BARRIER_OPT=0 DEBUG_CLR_AQL_BARRIER_OPT=1 DEBUG_CLR_DIRECT_DOORBELL=1 DEBUG_CLR_DOORBELL_SKIP=1 ROC_USE_FGS_KERNARG=0 ROC_USE_FGS_KERNARG=1 DEBUG_CLR_BLIT_KERNARG_OPT=1 ROC_SKIP_KERNEL_ARG_COPY=1 GPU_USE_DEVICE_QUEUE=1 ROC_AQL_QUEUE_SIZE=4096 ROC_AQL_QUEUE_SIZE=65536 DEBUG_CLR_BATCH_CPU_SYNC_SIZE=0 DEBUG_CLR_BATCH_CPU_SYNC_SIZE=1 DEBUG_CLR_MAX_BATCH_SIZE=256 DEBUG_CLR_MAX_BATCH_SIZE=1024 ROC_SYSTEM_SCOPE_SIGNAL=0 ROC_CPU_WAIT_FOR_SIGNAL=0 GPU_MAX_HW_QUEUES=1 GPU_MAX_HW_QUEUES=4 DEBUG_CLR_AQL_DEV_QUEUE=1 AMD_DIRECT_DISPATCH=1 DEBUG_HIP_GRAPH_CLASSIC_PATH=1"}
mkdir -p $D/results; OUT=$D/results/$(date -u +%Y%m%d-%H%M).txt
run() {   # run <label> [-e K=V]
    local label=$1; shift
    echo "=== $label" | tee -a $OUT
    # gpurun.sh -e is applied after the hardcoded HIP_FORCE_DEV_KERNARG=1, so it can override it (GPURUN_OPTS could not)
    timeout -k 10 120 $K/gpurun.sh -n kern-launchgap "$@" $D/launchgap $N $REPS 2>&1 | tee -a $OUT
    [ ${PIPESTATUS[0]} -ne 0 ] && { docker rm -f kern-launchgap > /dev/null 2>&1; echo "(failed or timed out)" | tee -a $OUT; }
}
run base
for kv in $KN; do run "$kv" -e "$kv"; run base; done
