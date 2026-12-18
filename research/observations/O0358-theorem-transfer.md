---
id: O0358
from: [I0658, F0002, F0058, F0313, F1114, F1961, F3020, F3100, F3878, F4497, E04690, E04691, E04692, E04693, E04695, E04699]
keywords: [proof term, Lean, theorem dependency, mathematical transfer, reference count, provenance, Cauchy-Schwarz, rank bound, candidate pairs]
---

# Which unreferenced results also lack an indirect use?

Freeze the library at Git revision `9e43c1aa7b066353fd3ffdafc1b8afba0fabc4fb`, through F4506, I0657 and O0357. Lean 4.29.1 loaded all 4,506 Fact declarations in 557 modules. Count each caller and callee once. File means the module that declared the constant. [Every Fact and its direct uses](../analysis/transfer/facts.tsv) and [all 886 candidate pairs](../analysis/transfer/pairs.tsv) are available.

| Relation | Pairs | Cross-file pairs | No external caller | Only local callers | No caller |
|---|---:|---:|---:|---:|---:|
| Constants in the proof value | 3,580 | 1,733 | 3,794 | 1,197 | 2,597 |
| Also follow helper bodies to the next Fact | 3,663 | 1,805 | 3,789 | 1,196 | 2,593 |
| Fact parents in the research graph | 6,987 | 3,739 | 2,926 | 1,425 | 1,501 |

The type expressions contain no direct Fact references. There are 48 proof pairs absent from the direct provenance links and 3,455 provenance pairs absent from direct proof values. For example, the general lifting step [F0058](../Akita/Parity.lean) has 110 direct external callers in 73 files. [F0313](../Akita/AffineBatch.lean) has none, yet reaches 72 external Facts through local results. Following all proof paths removes 245 entries from the 3,794. Including non-Fact bodies removes five more.

Among the 3,544 remaining, 796 have an external Fact child in provenance and 2,057 have an Intent or Observation child. Their intersection has 697 entries. The other 1,388 have neither kind of child. These can still have local uses, Event references, unrecorded influence or implementations. The sample mixes old and recent work with different exposure times.

## Two ways to find a candidate

- Follow provenance where the proof relation is absent. [F1114](../Akita/ScoreBounds.lean) inspired 17 external Facts in 16 files. It assumes two separate nonnegative radius bounds. In [F3020](../Akita/VirtualSwiGLU.lean) only their product needs to fit below the next square. Across all Facts, 43 directly use `Finset.sum_mul_sq_le_sq_mul_sq` in 37 files. The 1,388 include F2926, F3100 and F3325 from this group.
- Search the 1,388 using direct external library theorem constants. Apply the name filters in [scan.py](../analysis/transfer/scan.py). For different files with no shared Fact parent in provenance, require at least two shared constants each used by 2 to 40 Facts. For filtered constant sets X,Y sum log(41/frequency) over those shared constants and divide by (|X| |Y|)^(1/4). Break ties by ID. This exploratory score is sensitive to tactics and library versions.

The first three pairs certify primality. Ranks 4 and 6 connect routing, attention and matrix lower bounds. Rank 17 links [F3878](../Akita/JointColumn.lean) to [F4497](../Akita/SwapFold.lean) despite different applications of the extension field. Rank 38 connects [F0002](../Akita/Recovery.lean) with [F2199](../Akita/SharedFibers.lean). Only 13 pairs share a coarse outline of the conclusion after hiding project definitions, variables and numerals. This lossy outline is a separate diagnostic. No ranking measures the speed of a prover or establishes a mathematical implication.

## Reproduction

Use the two scripts from this study with the frozen research sources. Run from `research/` with `tools` set to the directory containing [Export.lean](../analysis/transfer/Export.lean) and [scan.py](../analysis/transfer/scan.py). No model data are involved.

```sh
lake build
out=$(mktemp -d)
lake env lean "$tools/Export.lean" > "$out/terms"
python3 -B "$tools/scan.py" "$out/terms" "$out"
cmp "$out/facts.tsv" "$tools/facts.tsv"
cmp "$out/pairs.tsv" "$tools/pairs.tsv"
```

The snapshot reader resolves F1065–F1069 in the nested Layout namespace and checks the exact name of F1372 against a same-named projection. The two exports with independent Python hash seeds agreed byte for byte. The tables retain only baseline IDs. Later edits to old proofs may change the results.
