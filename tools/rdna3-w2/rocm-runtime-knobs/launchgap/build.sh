#!/bin/bash
# usage: build.sh   compiles launchgap.hip for gfx1100 in the rdna3-build:local container (no GPU devices, nothing is run).
# Output: build-bins/tools/launchgap/launchgap. Under the build lock, nice 19.
R=/home/tom/docker/projects/llama.cpp-RDNA3; D=$R/build-bins/tools/launchgap
flock $R/build-bins/.build.lock nice -n 19 docker run --rm --user 1000:1000 -e HOME=/tmp -v $R:$R --memory 4g rdna3-build:local \
    bash -c "cd $D && hipcc -O2 --offload-arch=gfx1100 -std=c++17 -Wall -Wextra launchgap.hip -o launchgap"
