# Signed source price of the recurrent reads

Read [I0484](../../../../research/intents/I0484-recurrent-sources.md), [O0199](../../../../research/observations/O0199-recurrent-sources.md) and [the proof](../../../../research/Akita/RecurrentSources.lean). Use the pinned Akita b2a2506e0f3b4f86321106d253c4a8521c434e99 source as AKITA and a new absolute scratch directory WORK. From this directory, with Rust 1.99.1 and Python 3, run

```sh
export CARGO_TARGET_DIR="$WORK/target"
python3 -Bu plan.py "$AKITA" "$WORK/planner"
```

The temporary crate uses [the signed policy](../causal/layouts.rs) with a unique name per width and [the root reader](../weak-division/audit.rs). It obtains the actual signed reach of the producer contract and checks against the digit geometry. Every saved catalog is validated with its requested family. The listed SHA-256 is over its exact bytes.

In [profiles.csv](../../results/recurrent-sources/profiles.csv), root and total are the output witness lengths of the first fold and the complete sequence of folds. Setup is the planner's field element estimate. Payload is the estimated proof payload in bytes. The two remainder high digits use a centered shift by 23779. Their value range, every low remainder and the high correction list need separate proof.

The width-dependent digit count h and inner radix b give recompose=1+b+…+b^(h−1). Diameter is the full span of the scheduled fold words. Their product is z_bound. The challenge caps are twice the respective configured norms. Unit, high, bound, maxZ and margin are f, H, T, floor((P−1−κT)/D) and P−κT−DB. Possible requires positive margin, coefficient packing and honest fit. Direct uses the earlier F3300 cap. Check `lake build` and `#print axioms` in research.
