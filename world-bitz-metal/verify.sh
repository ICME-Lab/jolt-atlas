#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "$0")" && pwd)"
checkout="$root/.upstream"
build="$root/.build"
revision=266d87fa36328be31482acafd64a14dde6c862d4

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
for patch in "$root/../world-bitz-cpu/opening-no-pow.patch" "$root/flock-handoff.patch"; do
    if ! git -C "$checkout" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$checkout" apply "$patch"
    fi
done
cp "$root/metal_opening.rs" "$checkout/crates/tests/tests/metal_opening.rs"

mkdir -p "$build"
xcrun -sdk macosx metal -std=metal3.0 -c "$root/opening.metal" -o "$build/opening.air"
xcrun -sdk macosx metallib "$build/opening.air" -o "$build/opening.metallib"
xcrun -sdk macosx clang++ -std=c++17 -Wall -Wextra -fobjc-arc -O2 -dynamiclib \
    -framework Foundation -framework Metal "$root/metal.mm" -o "$build/libworld-bitz-metal.dylib"

export BITZ_METAL_LIBRARY="$build/libworld-bitz-metal.dylib"
export BITZ_METAL_SHADER="$build/opening.metallib"
cd "$checkout"
cargo test --locked --release --features common/opening-no-pow -p tests --test metal_opening -- --nocapture
