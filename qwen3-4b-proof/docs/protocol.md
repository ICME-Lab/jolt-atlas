# Proof reductions and packet formats

## Single vs. paired proofs

Both formats prove the same inference report. The paired format trades additional proving and verification work for a tighter statistical bound.

- Single (`Q4Head38`) uses one transcript continuation. This is the format measured at 1,141 TPS.
- Paired (`Q4Pair38`) shares the initial transcript prefix and checks two domain-separated continuations against the same report. Both must verify. Inference runs once.

| Format | GPU time | Proven TPS | Proof bytes | CPU check after registration |
|---|---:|---:|---:|---:|
| [Single][single] | 877.063 ms | 1,141.31 | 259,407 | 19.190 ms |
| [Paired][pair] | 1,516.799 ms | ~660 | 463,494 | [40.564 ms][reader] |

The single result is the median from launch A with three CPU workers for verification. The paired GPU result is one replay. At the same total query budget, pairing halves the leading statistical term in the false-acceptance bound. The security section explains why this gains one bit in that term alone.

## Checking normalization without storing every residual state

For integer [RMSNorm][rms], the [direction certificate][direction] relates the input X, divisor d, rounded output H and correction terms. The equations below let the verifier recover one digit. Tagged 16- and 20-bit ranges cover the remaining checks.

```text
d = 2¹⁶ + (2ᵏ − 1)c
X + floor(d/2) − dH = αC + βV
```

A residual state is the initial state plus all earlier updates. A weighted query on these states can instead weight each update by the sum of all later coefficients.

```text
X_t = X₀ + Σ_{i<t} Δ_i
Σ_t λ_t X_t = (Σ_t λ_t)X₀ + Σ_i (Σ_{t>i} λ_t)Δ_i
```

This [suffix sum][suffix] avoids storing every intermediate state for that query. A shared quadratic check covers norms and cross terms, including changes at the preceding divisor. [Row certificates][rows] check ordinary choices of normalization interval inside the proof.

## Finding the exact winning token

A coarse vector sQ approximates the final state Y. For vocabulary row Wᵢ, the [screen][screen] bounds score error by `‖Wᵢ‖₂ ‖Y − sQ‖₂`. It discards candidates only when the bound rules them out. Remaining uncertain candidates get exact scores, including tie handling. The proof binds the aggregate statistics behind the bounds. If too many candidates need exact evaluation, proving fails. See [maximum inner-product search][mips] and [FEXIPRO][fex].

## Checking repeated table accesses

At 1,024 positions the layout has 358,612,992 gate sites and 604,569,600 attention sites. A [weighted histogram][hist] groups equal values. Each table value tⱼ receives the sum hⱼ of the weights wᵢ of matching accesses xᵢ. At a challenge z the identity is

```text
Σᵢ wᵢ/(z − xᵢ) = Σⱼ hⱼ/(z − tⱼ)
```

At the [last fraction transition][last], the verifier receives cross terms before the projection challenge t. The expansion is `(A + tu)(B + tv) = AB + t(Av + Bu) + t²uv`. See [LogUp-GKR][logup] and [zkLLM][zkllm].

## Checking integer ranges

A value x can occur many times. [Binary count columns][columns] store bit j of its count mₓ as bₓⱼ. This lets the proof group repeated factors by bit position.

```text
mₓ = Σⱼ 2ʲ bₓⱼ
∏ₓ (z − x)^mₓ = ∏ⱼ (∏ₓ (1 + bₓⱼ(z − x − 1)))^(2ʲ)
```

The proof reveals how many bits are set in each of 32 columns (128 bytes). [Nine weighted statistics][nine] per aligned block support the last two rounds of the range check.

[single]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/reader-phases.csv
[pair]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/pair.log
[reader]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/bench/akita-opening-chain/results/qwen3-4b/run122/reader.log
[rms]: https://arxiv.org/abs/1910.07467
[direction]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0723-uniform-poles.md
[suffix]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0724-prefix-product.md
[rows]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0730-private-band.md
[screen]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0725-screen-product.md
[mips]: https://arxiv.org/abs/1202.6101
[fex]: https://www.cs.uoi.gr/~nikos/SIGMOD17.pdf
[hist]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0744-guarded-histogram.md
[last]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0749-scalar-leaf.md
[logup]: https://eprint.iacr.org/2023/1284
[zkllm]: https://arxiv.org/abs/2404.16109
[columns]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0743-bit-columns.md
[nine]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0763-weighted-grid.md
