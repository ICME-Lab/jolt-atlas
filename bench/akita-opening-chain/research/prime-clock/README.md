# I0554 — rational scales in a synthetic value head

Use Python 3.12, NumPy and the Apple clang setup of [the control](../feedback-cover/README.md). Keep assertions and the undefined-behavior checks enabled.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -Bu screen.py "$WORK/prime-clock/cases"
```

[screen.py](screen.py) builds the historical C++ kernel with the innovation numerator multiplied by a and a new query divisor, keeping the same clock, bank, synthetic inputs and independent direct prefix checks. The previous control decisions are reproduced bit for bit. The gain-adjusted query in reference units is qY/(65536sg). Compare it with the raw l/(65536sg) separately. The columns angular and raw_angular are RMS Euclidean displacements after normalizing by √(‖x‖²+0.016384). They are distances, not angles.

## Prime grids

Use q=8380861, the largest prime of the form B+127T equal to 5 modulo 8 with 1≤T≤B. For N=256 or 512 enumerate the same class B+(N−1)C for the innovation, B=65536. Test primality by integer trial division and check the square roots of −1. Take minimum D=p/a to be 2¹⁷ or 2¹⁹ respectively. Require D≥512h². At gate zero set h=0,a=1 and take the largest prime.

At positive gate j choose a candidate integer h between ceil(√(j·min D/131072)) and floor(√(j·max p/131072)). Short takes the lower endpoint and max takes the upper. Joint searches at least 90% of the upper radius and fixed allows the entire interval with the largest prime only. Among the allowed choices minimize |131072ah²−jp|/(jp) for 1≤a≤128, breaking ties by larger h, then smaller a,p. The desired p for each h,a needs only its two neighbors on the allowed prime grid. Check both divisions independently by integer floor, both residual intervals and reconstruction. Digests cover signed little-endian i64 U and Y matrices in that order.

For 512 slots the lower bound on ρD doubles, so the honest code bound halves. Use radix 3200 on U and keep 6400 on Y. With D≤2²⁵, ρ≥1/2. When a≥4 one has D≤2²³ and ρ≥1. The same conservative numerator allowance follows. The half-unit comparison uses 2²³D≤(257B)². The actual first upper interval now has nine bits, the query seven. Include that extra commitment cost. All policy rows price their own p and radix with K=102 and short product limit 137000000. The code checks numerical inequalities only. The [narrow Lean results](../../../../research/Akita/PrimeClock.lean) use p≤2²⁴.

## Raw query diagnostic

Take ε=ceil((128Bsg)²/10⁶), R²=128·2048², and d the least positive integer with d²(R²+32)≥‖l‖²+ε. The unrounded score cannot cross at a smaller divisor. Compare the allowance (2³²−7)d with ceil(√128·6400000·2²⁵) and with 128 times the sum of 2^(9+nᵢ−nₜ)hᵢceil(‖Uᵢ‖) over the live writes including the present one. These are arithmetic screens. The live bound needs its own authenticated inputs. Columns short and large count d below 65536 and above 65536². See [O0256](../../../../research/observations/O0256-prime-clock.md).

## Recurrent schedules

Follow [the raised layout procedure](../raised-clock/README.md). [plan.py](plan.py) compares the first three combined layouts of [O0259](../../../../research/observations/O0259-raised-clock.md) as well as groups without the upper or second code plane. The prime-clock room file uses the conservative narrow contract of F3741 for guard and a profile-specific lift test for numeric. Both require complete carriers of width 64 or 128. Test upper pairs separately. A catalog output length is a size of a prover vector, distinct from a proof payload estimate.
