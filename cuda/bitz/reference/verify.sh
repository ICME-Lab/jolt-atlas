#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/upstream"
cargo test --locked --release --features common/opening-no-pow,pcs/ligerito-fold-pow-only \
    -p common -p transcript -p gkr -p post_gkr -p pcs -p tests "$@"
