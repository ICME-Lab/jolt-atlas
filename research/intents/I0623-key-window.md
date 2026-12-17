---
id: I0623
from: [I0001, I0392, I0423, I0424, I0467, I0512, I0554, I0555, I0557, I0609, I0612, O0259, O0314, O0318, E03000, E04450, E04451]
keywords: [Gated DeltaNet, Qwen3.5-0.8B, Qwen4-35B-A3B, key precision, finite history, exponent window, innovation, unexpired comparison, gate radius]
---

# Can a shorter exponent window buy key precision at the same innovation prime?

The [fixed-drive controls](../observations/O0318-query-radius.md) suggest that the key direction matters more than final read rounding on dense patterns. The [original trade](I0423-window-radix.md) spent a shorter lifetime on the clock mantissa. Revisit lifetime with the later [wide primes](I0557-raised-clock.md) and [direct read](I0609-direct-query.md). Spend it instead on the resolution of the direction, keeping the gate map, clock and division labels fixed.

## A different integer recurrence

Take S in {1,2,4} with lifetime W in {9,7,5} respectively. Use exactly the retuned 257-row policy with (h,p), a=1. Put M=65536s for 257≤s≤511. Before the update, advance the bank by the old exponent rule, expiring earlier terms beyond W and right-shifting survivors. For key K and query Q require ‖K‖≤S h and ‖Q‖≤S R. Use

    m = (M h/128) g V − KᵀP⁻
    U = RN(m/p)
    P⁺ = P⁻ + 2ᵂ K Uᵀ
    l = QᵀP⁺

At age d≤W the new term has coefficient 2^(W−d), still integral. Interpret the live state as 128 S P/M. Since S²·2ᵂ=512, the feedback, effective gate 512h²/p and read denominator 512sR are unchanged in interpreted units. Only the lifetime and the resolution of K and Q change. The query does not feed this same state on fixed drives. No tokens or requested predictions are dropped. The old integer function need not give the same predictions.

## Reopen the old norm argument

The sufficient [band test](I0467-band-energy.md) fails for both shorter lifetimes at 511/257. Instead take the mathematical [unexpired comparison](I0424-window-envelope.md) with the realized forcing, including the at most half-unit innovation discrepancy. At most 4,096 positions with g≤16 and |V|≤4,096 leave room for the two extra deletion terms. Can the same conditional weak source and product caps still recover each code causally? The lift must hold before accepting the code. The enlarged state bound also affects [the query ceiling](I0612-query-radius.md). A common conservative R=896 permits comparison under one upper bound. Price the extra bits for K and Q separately.

At fixed drives isolate changed lifetime, key rounding and query rounding consecutively. Compare to both the original nine-band reference and a full-history floating calculation. Include repeated and weak writes and clocks with little or no expiration. A decoder protocol also needs to bind the choices of directions, the clocks, the exposure boundary and all cross-head uses. Neither the energy argument nor a synthetic layer replay establishes model quality or H100 cost.
