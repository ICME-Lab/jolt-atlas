#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base="$here/../live-trace"
bash -c "$(sed 's|python3 -B "$here/source.py"|python3 -B "$here/../causal-maverick/source.py"|' "$base/build.sh")" "$base/build.sh" "$1" "$2"
