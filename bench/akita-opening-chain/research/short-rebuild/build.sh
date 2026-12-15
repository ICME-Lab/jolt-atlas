#!/bin/sh
# Mac preparation. Run the trial from this output directory on Hopper.
set -eu
cd "$(dirname "$0")"
out=$1
SOURCE=../short-rebuild/short.cu sh ../warp-grid/build.sh "$out"
cp ../warp-grid/driver.py "$out/cuda_api.py"
cp ../warp-grid/arithmetic.py driver.py "$out/"
