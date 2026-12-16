# Exact guarded pairs

In this directory with Python and NumPy run

```sh
python3 -B encode.py
```

[encode.py](encode.py) verifies both coordinates of every pair, counts collisions by integer box intersections, checks all targets and preimages at b=2,3, and samples uniform targets with NumPy's default generator and seed 65536256. The one and both columns count ordinary codes that require a smaller candidate high word on one or both coordinates in the search order. Switches count the enabled shift flags at edge pairs. Endpoint products are checked separately.

See [I0480](../../../../research/intents/I0480-guarded-pair.md), [O0194](../../../../research/observations/O0194-guarded-pair.md) and [the Lean module](../../../../research/Akita/GuardedPair.lean). Run `lake build` in research and inspect `#print axioms` for the eight theorems.
