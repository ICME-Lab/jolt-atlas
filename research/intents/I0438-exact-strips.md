---
id: I0438
from: [I0001, I0149, I0169, I0216, I0284, I0338, I0371, I0432, I0433, I0434, I0436, F0687, F0919, F0920, F2556, F2948, F2950, F2953, O0161, O0163, E02685, E03057, E03060, E03061]
keywords: [exact length, causal attention, paired heads, dyadic strip, prefix retention, power of two, packed forest, linear transpose, Akita]
---

# Can the occurrence forest use exactly the observed length?

The [answer panel](../observations/O0163-sink-quality.md) shows how shorter masks can help live-pair counts and lose at the capacity of a single tree. First minimize proof work with every key preserved. A full head of arbitrary positive length T has T(T+1)/2 slots. Some previous schedules round T up, sometimes by nearly two. A quadratic occurrence stream magnifies this choice. The [existing transposes](I0149-causal-reads.md) and [packed forests](I0169-packed-forest.md) require structured weights, but only the low bit group of each strip must fill a power of two.

## Exact masks

Pair two heads with the same public length. A rectangle of T rows and T+1 columns covers both causal triangles including both diagonals. For 0≤i<T and 0≤c≤T take

    (head 0, query i, key c)                  if c≤i
    (head 1, query T−1−i, key T−c)             otherwise.

F2983–F2984 show both inverses. A masked head can keep the first S positions and the latest W with W>0 and B=S+W. For two such heads the first min(T,B) rows use the same paired rectangle. Each tail has T−B rows of width B when T>B. Use [the rotating slots](I0433-sink-slots.md) on the tail. F2985 supplies uniqueness and occupancy. B and T are arbitrary. For example S may be the length of the entire public prompt, preserving the original prefill and access to that prompt during decoding. Choosing S using future answers or their length would violate causality. Any quality comparison must use the actual resulting generations.

## The strip decomposition

For a nonempty rectangle let M be its longer side and h its other side. Choose d the largest power of two at most M. Take d adjacent positions from that longer axis, place their index in the low bits, and pair each of the h positions with the complete d-sized vector. Recurse on the remaining rectangle, swapping axes if necessary. The two axis lengths of the strip sum to d+h≤3d. The sum of the removed d is at most the original side sum. F2986–F2987 give exact area and a linear bound on the axis lengths visited. This is a bound on coefficient lengths, not on all field operations.

Sort strips across heads and masks by decreasing d. Every preceding area is a multiple of the next d, by [F2556](../Akita/AlignedRuns.lean). With a bit point split into x on the d low positions and y on the remaining coordinates, a strip beginning at k d has coefficient

    eq(x ‖ y, (k+j)d+i) = eq(x,i) eq(y,k+j).

F2988 proves this with h arbitrary. For each strip use these two vectors on the corresponding rectangle, with zeros off the strip. Each half of the paired domain uses a causal prefix or its reflected version. For a tail, initialize the h or d columns at the first active row. Only the rotating column of the new key can change on the next row. Thus a running weighted vector reads the public scores in work proportional to the two axis lengths times the channel width. Conversely [F2953](../Akita/SinkSlots.lean) gives the transposed coefficient of each active key by a prefix difference. One need only visit each initial column and the keys entering in these rows. This avoids scanning every position afresh at each narrow strip.

## Bound the live arrays

Take a power-of-two tree cap covering the largest d. At the start of each tree use the largest power of two below or equal to the remaining total and the cap. There is at least one entire width d remaining. F2990 and [F0919](../Akita/PackedForest.lean) ensure tree boundaries never split a low vector. F2989 charges d extra axis positions if a cut splits a strip, at most the maximum width for every tree boundary. Empty slots are unnecessary. If a reduction needs a minimum block size, require a multiple of it or add a few deterministic vacant positions. There are 224 pairs of query heads in Qwen3-0.6B. In the tested masks the resulting counts are divisible by at least 64.

The [two-pole proof](I0434-sink-proof.md) sends four root fields, then 2i+3 fields per level i=1,…,b−1 and another 2b+1 at the shared bottom for a 2ᵇ block. Hence f(b)=16(b²+4b+2) bytes before framing and the final table reduction. A parent saves 2f(b−1)−f(b)=16(b²−4) bytes over two children. Merge equal blocks up to the cap for minimal bytes at given capacity. For N slots consider the counts rounded up to a multiple of 2ᵏ for each k up to the cap exponent. For any larger count in the same cap interval, its highest differing bit from N is a one where N has a zero. Rounding N up at that bit gives a subset of its occupied bits or leaves N unchanged if all lower bits were zero. In either case the candidate is at most as large and uses at most as many bytes. Crossing another whole cap also costs at least the next full-cap rounding. This gives the count and communication frontier under these tree rules. The wire argument is separate from the Lean results.

[Lean proofs](../Akita/ExactStrips.lean) and [axiom checks](../../bench/akita-opening-chain/results/exact-strips/axioms.log) establish the layout facts. Variable-length commitments for projections, normalization, residuals and model openings have distinct requirements. The occurrence layout is only one part of proof time.
