---
id: I0526
from: [I0001, I0151, I0216, I0267, I0268, I0419, I0426, I0475, I0476, I0477, I0478, I0524, I0525, F1737, F3258, F3259, F3527, F3529, F3535, O0190, O0192, O0236, E02174, E03426, E03693, E03698, E03699, E03700, E03701]
keywords: [energy interval, head normalization, raw query, raw key, rotated projection, variable width, dyadic cover, signed digits, implicit low]
---

# Can the old Q/K head directory halve its energy tests at identical arithmetic?

The [raw-head directory](I0476-head-cells.md) used two 57-bit bounds after a table read. A special case of [selecting a score interval](I0525-score-window.md) has constant width at a fixed label. Keep the same Q/K projection grid, original cells, registered primes, rotation, gains and attention procedure.

For each nonempty inclusive cell [L,U] in [0,P) take F=U−L+1, k=floor(log₂ F) and N=2ᵏ. Make two labels with offsets L and U+1−N. Both return the original cell data. The one requirement on the canonical energy R is

    R = o + y in the field,     0≤y<N.

Since both endpoints of either translated interval are in the same canonical range as R, equality modulo P lifts. The overlap follows from N≤F≤2N. The two label choices have identical consequences for subsequent inference. An energy wrapping the prime would violate the premise. Require a [matrix bound](I0478-gram-cap.md), [lattice condition](I0477-norm-lattice.md) or a separate energy lift. An arbitrary scaled difference could wrap even when R itself is canonical.

## One implicit full word

On the original table 16≤k≤56. Put B=65536. Choose m,n,r by allocating k−16 high bits in order, up to 16 to each slot. The alphabet size of a slot with b bits is 2ᵇ. Thus N=B m n r. A missing digit is the singleton zero. Center every digit by its integer half, including the ordinary low. Put

    O = o + B/2 + B(⌊m/2⌋+B(⌊n/2⌋+B⌊r/2⌋))
    l = R − O − B(i+B(j+Bz)).

Store only the high digits i,j,z early. The fixed powers work because a shorter alphabet forces every more significant slot to zero. Use the [weak tags](I0524-weak-tags.md) on each early digit, including a new tag 16 with one possible zero for an empty slot. The combined range alphabet has 131071 entries. The ordinary low l always requests type 0 and requires no prior bound. The original 14297 labels double to 28594, fitting 15 bits.

## Projection

At a common row direction w let a,b,c,d be the four scalar weights of the range terminal and u,v,t the tags read from the chosen label. With K=2³² the linear expression at one row is

    aR + (b−aB)i + (c−aB²)j + (d−aB³)z
       + K(bu+cv+dt) − aO.

The last line is one function of the label at the drawn coefficients. A separate direction can be needed for the total positive-type count. Commit the labels and high words before the range challenges. Authenticate the tag map, offset and every other projected use of these labels with the same index. A [weighted lookup](I0426-unit-columns.md) has its own timing and independent binding requirements. Distinct row directions or a nonrectangular layout can change the cost. A head-wide fixed capacity can omit most significant digits that vanish at all registered energies of that head. An adaptive public schedule discloses lengths.

[F3538–F3543](../Akita/HeadTiles.lean) and [axioms](../../bench/akita-opening-chain/results/head-tiles/axioms.log) cover the canonical cell, centered decomposition and projection. They do not give the coefficient opening, establish the matching step or authenticate the moments. The [p1001 count](../observations/O0237-head-tiles.md) favors looking beyond the row portion to the two ranges per rotated coordinate.
