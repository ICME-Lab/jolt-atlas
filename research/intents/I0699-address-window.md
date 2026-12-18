---
id: I0699
from: [I0001, I0657, I0695, I0697, I0698, F4940, F4947, F4955, F4956, F4966, F4978, F4979, O0369, E04941, E04942, E04951, E04952]
keywords: [address translation, compensation window, endpoint flags, ratio normalization, integer direction, virtual low, public displacement]
---

# Can the direction bound shorten an already correct decoder?

The [joint direction](I0697-coupled-direction.md) uses all of a 16-bit upper word to absorb displacement. The [inner order](I0698-inner-order.md) shrinks the required denominator range and permits a tighter honest cap. Try to reuse the exact same equality flags, unit low and restoration rule by translating the first word. Distinguish the bound at the moment the reader lifts the energy from the smaller one already available to the author.

## A sharp clipping lemma

Start from an address u of size BK with k=⌊u/B⌋. For fixed endpoint e, suppose all directions are h=zₑ+d+bk with b positive and L≤d≤U. Put

    j = ⌊(R−zₑ−L)/b⌋
    s = max(0, min(K−T, j+1−T)).

If T≤K and bT≥2R+1+U−L then every old address producing |h|≤R satisfies s≤k<s+T. Subtract Bs from u. Conversely every shorter word in [0,BT) becomes a valid old word on adding Bs. [F4990–F4993](../Akita/AddressWindow.lean) work for any signed zₑ, L and U. If all displacements in the interval are allowed and the offset is arbitrary, the condition is also necessary at 0≤T<K. At z=−R−U, failure makes both k=0 and k=T usable. See [F4994](../Akita/WindowWidth.lean). This lower bound need not apply to a single fixed offset or one chosen encoding per pair.

## Where one bit disappears

Take R=8192, the strict order (2R−1)|bN−aD|<D and the least m≥2 with b≤2ᵐ. A reduced representative exists with b≤16383. In the notation of the old address, B=2^(m−2), K=2^(18−m). Take T=K/2, giving BT=32768. The old displacement spread is at most 6b. For m>2, bT>65536. This covers 16385+6b when b≤8192. Above that boundary m=14 and 8b≥16385+6b. For m=2 check b=1 through 4 directly. [F4995–F4997](../Akita/WindowWidth.lean) construct a suitable plan at every scale.

The direction and upper source change by bs and as. These terms are affine in exactly the two original equality flags and a constant. Their coefficients are public once the totals and plan are fixed. No bit of the shifted word is needed separately. [F4998–F5002](../Akita/WindowPair.lean) establish this identity, all-word validity and complete coverage. The last 16-bit word still has unit coefficient and can be read virtually.

The true direction bound used to encode a row is available before cutting the window. When reading a proposed row, first use |h|≤524288 to lift the energy modulo 2⁶⁴−59. Then use |h|≤8208 to recover X from the source congruence, and finally lift the undoubled dot. These steps do not require an order bound. Now [the inner comparison theorem](I0698-inner-order.md) uses the genuine totals. [F5003–F5006](../Akita/WindowLift.lean) and [F5007–F5010](../Akita/WindowPacket.lean) prove equivalence to [I0695](I0695-shift-cell.md) on the whole scale band with |Xᵢ|≤2⁶². Both presentations use 47 address bits. This one has no position list, even with many exact or perturbed ties.

## Fixed functions still matter

In the binary version, u supplies at most twelve low bits in addition to its own value. The second address w supplies three low bits and two endpoint indicators. [O0370](../observations/O0370-address-window.md) tests a different use of these functions. Split u into fixed digit widths and recover the last digit using u itself. Each row can assign its own order to the other digits and the two low bits of w. Use some to represent a residue and all remaining digits to compensate the direction. A single column can have different affine coefficients across rows without changing its contents.

The measured first-word partition cost decreased on allowing this permutation. A wider word also permitted fewer fixed functions. The 47-bit result above uses the original binary displacement, independent of those experiments. A universal bound on the grouped costs, the authenticated projection of the returns, the public moment price and the upstream source are separate questions. No GPU time, proof size or model quality is inferred.
