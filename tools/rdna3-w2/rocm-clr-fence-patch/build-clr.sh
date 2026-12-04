#!/bin/bash
# Build rdna3-clr-fence:local (patched libamdhip64.so.7 on top of rdna3-build:local).
# CPU only, long, needs network (GitHub). Never touches llama-cpp-rocm:* images or production.
#   bash build-clr.sh           build the image
#   bash build-clr.sh --check   only fetch the pinned CLR sources and git-apply --check the patch
set -euo pipefail
R=/home/tom/docker/projects/llama.cpp-RDNA3
HERE=$(dirname "$(readlink -f "$0")")
SHA=${ROCM_SYSTEMS_SHA:-7da43026e4f2ef7600433c38c820732f7a205d22}
TAG=${CLR_IMAGE_TAG:-rdna3-clr-fence:local}
JOBS=${JOBS:-6}                       # host: 15 GB RAM, Zen1 8C/16T; do not go above 6
case "$TAG" in llama-cpp-rocm:*) echo "refusing to tag $TAG" >&2; exit 2;; esac
[ "$JOBS" -le 6 ] || { echo "JOBS capped at 6" >&2; JOBS=6; }

if [ "${1:-}" = "--check" ]; then
    T=$(mktemp -d "$HERE/chk.XXXXXX"); trap 'rm -rf "$T"' EXIT
    cd "$T" && git init -q . && git remote add origin https://github.com/ROCm/rocm-systems.git
    git sparse-checkout init --cone && git sparse-checkout set projects/clr projects/hip
    git fetch -q --depth 1 --filter=blob:none origin "$SHA" && git checkout -q FETCH_HEAD
    git apply --check "$HERE/clr-agent-scope-fence.patch" && echo "patch applies to rocm-systems@$SHA"
    exit 0
fi

free_gb=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge 10 ] || { echo "only ${free_gb} GB free on /, need >= 10" >&2; exit 1; }
docker image inspect rdna3-build:local >/dev/null

flock "$R/build-bins/.build.lock" nice -n 19 \
    docker build -f "$HERE/Dockerfile.clr-patched" -t "$TAG" \
        --build-arg "ROCM_SYSTEMS_SHA=$SHA" --build-arg "JOBS=$JOBS" "$HERE"
echo "built $TAG; use it with GPURUN_IMAGE=$TAG (no GPU needed to build)"
