#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "$0")" && pwd)"
checkout="$root/.upstream"
revision=266d87fa36328be31482acafd64a14dde6c862d4
pow_patch="$root/opening-no-pow.patch"
column_patch="$root/column-transcript.patch"
ligerito_patch="$root/ligerito-fold-pow-only.patch"

if [[ ! -e "$checkout" ]]; then
    git init --quiet "$checkout"
fi
if ! git -C "$checkout" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$checkout" fetch --quiet --depth=1 https://github.com/worldfnd/BitZ.git "$revision"
    git -C "$checkout" checkout --quiet --detach FETCH_HEAD
fi
if [[ "$(git -C "$checkout" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected World BitZ at $revision in $checkout" >&2
    exit 1
fi
if ! git -C "$checkout" apply --reverse --check "$column_patch" 2>/dev/null; then
    if ! git -C "$checkout" apply --reverse --check "$pow_patch" 2>/dev/null; then
        git -C "$checkout" apply "$pow_patch"
    fi
    git -C "$checkout" apply "$column_patch"
fi

if ! git -C "$checkout" apply --reverse --check "$ligerito_patch" 2>/dev/null; then
    git -C "$checkout" apply "$ligerito_patch"
fi

cd "$checkout"
cargo test --locked --release --features common/opening-no-pow,pcs/ligerito-fold-pow-only \
    -p common -p transcript -p gkr -p post_gkr -p pcs -p tests "$@"
