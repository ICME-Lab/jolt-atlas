# Directional integer output cover

Use the same SPLIT input as the [coarse winner study](../coarse-winner/README.md). Reproduce its control checks first. Run here using assertions, a C++17 compiler, Python and NumPy. LIB names a new local shared library in a scratch directory.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -fPIC -shared -Wall -Wextra -Werror census.cpp -o "$LIB"
python3 -Bu screen.py "$SPLIT" "$LIB"
```

Read [I0486](../../../../research/intents/I0486-directional-cover.md), [O0198](../../../../research/observations/O0198-directional-cover.md) and [the signed rule](../../../../research/Akita/DirectionalCover.lean). Use `lake build` and `#print axioms` in research.

- Candidate search uses binary64 normalized inputs zᵢ=yᵢ/‖yᵢ‖ and ratios hᵢ=Hᵢ/‖yᵢ‖. Merge the pair of nearest normalized means, preferring smaller matrix indices on ties, up to 128 members and similarity at least 0.90. Allow the old 693 groups separately, once with the previous owner's direction and once with the normalized sum of members. Round the proposal direction times 65536/(180+min hᵢ) to the nearest integer with halves up. These are heuristic choices. Only exact integer inequalities certify anything.
- The top-down min rule accepts the first available node with minimum over i of bᵢ hᵢ−√max(0,(1−bᵢ²)(1050²−hᵢ²)) at least the named number, with bᵢ the cosine to the proposed direction. Singletons are always available. The bottom-up price rule minimizes 151936+1024 per node, two per displacement and the indicated price per extra exact nonwinner. This is a relative objective. Each entry in panels counts selection and comparison panels under the assumption that direct winner scores are available. The audit itself evaluates all nodes and all 1001 exact rows for both steps.
- Use exact binary64 dot products with integer absolute product sums below 2⁵³ and checked i32 outputs. Bucket scores use Python integers including both floors. At each negative gap take its exact negative value as a displacement. For positive overflow subtract the largest multiple of 65536 leaving an unsigned low. Check each sparse incidence that exceeds its personal limit against the original tie rule. Unknown means absent from all 1024 embedding inputs. The [counts](../../results/directional-cover/cuts.csv) keep extra nonwinners, total selective incidences and full group incidences separate. Tests includes only dense ordinary pairs, auxiliary coordinates and two words per extra nonwinner. The 3 Gram entries have 2t+anchor_count distinct occurrences. Charge distinct unknown rows at the best power-of-two B in [1,1024] by 1024 times the sum of B per touched block and 2048/B per touched tile. This excludes any reduction of the sparse edge table. Overlap between the exact reads and the original input can change the price.
