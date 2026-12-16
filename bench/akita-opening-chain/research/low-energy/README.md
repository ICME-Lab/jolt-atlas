# Low energy and sparse guard counts

Use the ten inputs in the [guarded normalization setup](../guarded-norm/README.md) and the [short projection results](../short-rectangle/README.md). From this directory run

```sh
mkdir -p ../../results/low-energy
python3 -B scan.py "$ROOT"
```

[scan.py](scan.py) replays the complete old X planes, compares extrema and counts, and reconstructs every S from T and the sparse correction. It verifies the saved gain and Y caps. Deduplicate the endpoint marks over all stages in a request. For every recorded filter length, charge full ordinary ranges on a failed plane and keep all marks even where a fallback covers them. The upper count charges one per marked low. A separate public payload scenario discloses each such low and each needed T with the width in [O0204](../../../../research/observations/O0204-low-energy.md). The final two columns count candidate positions for encoding two words per response coefficient and three per extra T. Further checking those words, adding public choices and opening them is a different experiment.

See [the Lean module](../../../../research/Akita/LowEnergy.lean) for the arithmetic argument.
