---
id: I0550
from: [I0001, I0071, I0268, I0522, I0527, I0537, I0544, I0545, I0546, I0548, I0549, F1749, F3548, F3670, F3673, F3687, F3688, F3689, F3690, F3691, F3692, F3693, O0240, E03844, E03846, E03848, E03849, E03850, E03851, E03852, E03854, E03855, E03857, E03859]
keywords: [truncated rectangle, missing corner, Euclidean algorithm, two strides, signed refinement, discrete normalization, Gated DeltaNet, tuple dictionary, Akita]
---

# Can removing one corner help the other direction precisions?

For a [six-bit direction refinement](I0546-direction-grid.md) the [three-plane construction](I0548-rectangular-stride.md) needs an upper alphabet of 1024 points. A 32 by 32 square fits, but every span 31(C+T) is divisible by 31. The 25 by 41 rectangle has one point too many. Omit its last point. With T≥C, the last row still realizes the upper endpoint but its two coefficients are now 23 and 40. They are coprime.

## Truncation rule

Let B=65536, 1≤j≤8, n=B/2ʲ, N=Bᵖ with the least p≥0 satisfying d≤nBN. At p>0 this gives d>nN. Write n=ab+c+1, 0≤c<a, b≥1. Use the same dictionary for every row at fixed j. Take 0≤i<a, 0≤k≤b and if k=b require i≤c. Include the full signed j-bit refinement J. The top indices i+ak are exactly 0,…,n−1. The combined alphabet has B entries.

For 0≤z<N, strides e,C,T and biased residual R use the virtual low R−ez−Ci−Tk. The z and low digits cover length W=B+(N−1)e when 0≤e≤B. Within each row require 0≤C≤W. To overlap successive rows and let the last row reach the maximum require

    (a−1−c)C ≤ T ≤ W+(a−1)C.

The union then has length W+cC+bT. Use e=u,C=Nu,T=aC on the top [ladder](I0522-radius-ladder.md) band d=B+(nN−1)u. At d<2B fix z=0, use the line i=⌈a/2⌉(k−k₀) with k₀ and k₀+1 both strictly below b. It forces the last difference to be zero or one, so use stride d−B on that difference. This needs an affine equality or an aligned virtual digit. The six-bit correction can use k₀=20 and multiplier 16 instead, with the centered coordinates i−16 and k−20.

## Lower bands

For 2B≤d≤nBN/2 obtain W from [F3688](../Akita/RectangularStride.lean). Write S=d−W, L=n−1, G=(a−1−c)b+c. Then B≤S and 2S≤LW. When gcd(c,b)=1 choose C as the least integer ≥S/L with cC≡S mod b, then T=(S−cC)/b.

* S≤LC<S+Lb. Thus C≤W if 2b≤W. More generally S≤L(W−b) suffices even at higher widths. Also T≤aC.
* When LG≤(c+1)B we have GC≤S. Indeed L−G=(c+1)b and G(LC)≤GS+GLb≤LS. Hence T≥(a−1−c)C.

The following choices use at most eight bits in either coordinate. Here cu+bv=1. The only shortened rows in this table remove one corner each.

| j | a | b | c | u | v | LG | (c+1)B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 255 | 127 | −2 | 1 | 4161409 | 8388608 |
| 2 | 145 | 112 | 143 | 47 | −60 | 4177665 | 9437184 |
| 3 | 64 | 127 | 63 | −2 | 1 | 516033 | 4194304 |
| 4 | 32 | 127 | 31 | 41 | −10 | 126945 | 2097152 |
| 5 | 32 | 63 | 31 | −2 | 1 | 63457 | 2097152 |
| 6 | 25 | 40 | 23 | 7 | −4 | 64449 | 1572864 |
| 7 | 16 | 31 | 15 | −2 | 1 | 7665 | 1048576 |
| 8 | 8 | 31 | 7 | 9 | −2 | 1785 | 524288 |

Use the [prime radix](I0549-prime-keys.md) only after checking the actual source bounds and word alignment. Keep the same quotient at both resolutions. At j=6 a tuple can use 5,6,6 physical bits and exactly 16 bits of valid keys. The invalid corner at each J is never an admissible match. Different j can need different tables. These are separate candidate schedules.

In [Gated DeltaNet](I0537-feedback-cover.md) a 512-point shape can also serve a 256-step gate with a seven-bit query remainder. The higher widths 131072g need their own top condition. For the new rectangle the interval construction alone does not give the same affine dependence on g as the older rule. Include the cost of any required coefficient table before preferring a new shape.

## Opening the top interval to arbitrary widths

An odd numerical refinement r=61 allows n=1074=18·59+11+1, only 65514 valid triples with −30≤J≤30. Take u=−16 and v=3. For every d between 2B and 1024BN use [F3688](../Akita/RectangularStride.lean) with b there equal to 1024, and N=1 or N≥B with d>4N. It gives W+B≤d≤1024W. Thus S≤1023W≤1073(W−59). The general stride argument reaches every width up to the old six-bit threshold. At smaller d use the binary slice. No primality condition is needed for the interval argument. This opens the separate question of choosing prime divisors to control the quotient itself.

[F3704–F3711](../Akita/CornerStride.lean) and the [axiom audit](../../bench/akita-opening-chain/results/corner-stride/axioms.log) establish the shortened-row union, the algebraic stride conditions, all nine parameter choices and the unrestricted band at 61. The choice of numerical rule and the actual root certificates remain separate.
