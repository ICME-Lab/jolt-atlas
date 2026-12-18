---
id: O0372
from: [I0001, I0310, I0658, I0659, I0661, I0701, F0002, F2330, F3460, F3669, F4510, F4527, F4754, F4756, F5062, O0358, O0371, E04981, E04982]
keywords: [theorem transfer, proof dependency graph, direct reference, longitudinal snapshot, research provenance, hidden use, library review]
---

# Which of the original 3794 acquired new uses?

Compare [O0358](O0358-theorem-transfer.md) with the Lean environment at `39151d462` through F5062. Every original Fact has the same set of direct Fact parents. The additional 556 Facts span 117 files. They contain 869 distinct caller and callee pairs in their proof values. Of those, 75 invoke an original Fact, including 29 invocations of 20 different Facts in the original pool. Thirteen of the twenty had no original direct caller even locally.

| Original pool | Size | Direct new proof | Proof path including helpers | New Fact cites in provenance | Cited without a proof path |
|---|---:|---:|---:|---:|---:|
| No direct external proof user | 3794 | 20 | 30 | 78 | 54 |
| No external path even through helpers | 3544 | 18 | 21 | 69 | 48 |
| Also no original external Fact citation or Intent or Observation child | 1388 | 8 | 8 | 27 | 19 |

Each entry counts original Facts. The two middle relations can overlap. A proof path may use old local results before reaching a new one. A citation in this comparison is a direct `from` edge of a new Fact. See the [84 original Facts with any connection](../analysis/transfer/revisit.tsv).

[The split in F3669](../Akita/DirectionCover.lean) had one local caller and was in the last pool. It now occurs in five new proofs and reaches fourteen new files, from ternary capacity to transposed digits. The [packed projection F3460](../Akita/PackedFeedback.lean) reached the [exchange F5039](../Akita/RadixExchange.lean). F2330 reached a [strict rational alternative](../Akita/StrictAlternative.lean) for simultaneous rounding and F0002 reached a [linear summary criterion](../Akita/ProductCover.lean) on a fixed fiber. Among the new results, [F4510](../Akita/CenteredLift.lean) has eleven direct external users in seven files and [F4527](../Akita/ReadingClasses.lean) has nine in seven. The most frequent, F4754 with fourteen in ten, is denominator positivity. Counts alone cannot distinguish a convenience lemma from a new construction.

This is a retrospective comparison during a targeted search. Exposure times differ and the new research was chosen in part after inspecting the original data. It cannot estimate a discovery probability or an effect on GPU cost.

## Reproduction

From the research directory of the second snapshot, take the scripts and original tables from [analysis/transfer](../analysis/transfer). Supply their directory as `tools` and an empty local temporary directory as `out`.

```sh
lake build
lake env lean "$tools/Export.lean" > "$out/terms"
python3 -B "$tools/revisit.py" "$out/terms" "$out/revisit.tsv"
cmp "$out/revisit.tsv" "$tools/revisit.tsv"
```
