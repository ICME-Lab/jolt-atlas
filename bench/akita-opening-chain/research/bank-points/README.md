# Model shapes and point groups

Use the same pinned Akita checkout and compiler as [the opening-chain project](../../README.md). From here run the two commands in separate fresh work directories with a FlashProve checkout at 9e2bdd8ff5bf9c62f18263d7dac189b0400b260c.

```sh
bash ../scale-screen/run.sh "$AKITA" "$FLASH" "$work/screen"
bash ../scale-screen/run.sh "$AKITA" "$FLASH" "$work/points" banks
```

The first command prices [unrestricted concatenation by height](../../../../research/intents/I0226-model-extent.md). It derives the model dimensions from the policies. The second enumerates [cuts preserving shared inputs](../../../../research/intents/I0229-bank-points.md). Both fix the 13-bit balanced source and the three-bit opening basis search. Each candidate must yield a trusted schedule artifact that loads and resolves its exact key. Successful rows are checkpointed outside the repository under a digest of the executable.

In the second output a zero width cap puts all polynomials at the same point in one group. Each root has its own schedule. Entries at the first and recursive outputs are witness lengths. A and the digit counts concern the respective ring decompositions. P is the position count, B the number of blocks per polynomial and W the physical opening width. S is the subring dimension, or zero for a trace. A column cut below zero means the row contraction has already gone too far. Hints count full base-field residues before decomposition. Terminal counts exclude intermediate claims outside the weight group. The payload estimate excludes application messages and public registration. Distinct roots may reuse setup. Sizes alone do not predict the time, memory peak or security of a proof.
