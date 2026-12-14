---
id: I0143
from: [I0001, I0089, I0094, I0098, I0109, I0125, I0138, I0141]
keywords: [Qwen3-0.6B, public intermediates, Zstandard, Bitshuffle, QK products, verifier cost, long context, communication]
---

# How can we reduce public intermediate data and verification work separately?

For Qwen3-0.6B integer inference with T=P+R−1, the current public hints file has exactly the following length. E counts occasions across projections when a value outside −32767 to 32767 required an additional 32-bit value.

    2·1024·T + 28·6·1024·2·T + 4·E + 4·R

The first term covers vocabulary embeddings. Each layer has six vectors, two for Q and one each for K, V, O and down. The last term covers each winner’s score. Only the version using the cover in [I0131](I0131-head-cover.md) obtains scores separately, replacing the final 4·R with 2·R for references. [I0094](I0094-mlp.md) already excludes gate and up. At T=1,024, reads total at least 354,418,688 bytes plus the winners. At T=8,192 the minimum is 2,835,349,504 bytes and at T=32,768 at least 11,341,398,016 bytes. The two long cases extrapolate the format unchanged.

Meanwhile QK dot products require 28·16·128·T(T+1)/2 integer products. AV takes at most this many when skipping zero-weight terms. Even processing and immediately discarding each row of a layer’s causal mask leaves a quadratic time term. Normalization, positional rotation, residuals and contraction of each projection for checking remain linear.

Following [Zstandard](https://www.rfc-editor.org/rfc/rfc8878) and [Bitshuffle](https://github.com/kiyo-masui/bitshuffle), measure effective lossless size and reconstruction cost separately. Keep compressed bytes out of proof inputs. Uniquely reconstruct the original sequence and pass it into the proof. Disclosure semantics and recomputation volume remain unchanged. These figures provide no communication lower bound. Compare against moving further checks into the proof.

## Measurements

See the [breakdown](../../bench/akita-opening-chain/results/attention/public.csv) and [transfer volumes](../../bench/akita-opening-chain/results/attention/traffic.csv). We measured four variants using Blosc 1.11.4 and Zstandard 1.5.6 level 1 with frames containing the length every 8 MiB. Moving the sign to the low bit applied to the entire sequence of 16-bit words including escapes. Every method reproduced the original bytes exactly. We independently verified all 11 cases reconstructed by the final method. Reconstruction times are single in-memory reference measurements excluding file I/O, transfer and original verification time.

|Input|Uncompressed B|Zstd B|Byte shuffle B|Bit shuffle B|Also moving sign B|Final reconstruction s|
|---|---:|---:|---:|---:|---:|---:|
|38 + 17|18,824,780|15,997,799|15,832,471|16,983,885|14,982,083|0.011|
|209 + 8|75,295,500|64,017,461|63,370,781|68,211,278|60,096,616|0.047|
|1,017 + 8|356,882,372|302,643,400|299,514,150|322,978,298|284,067,695|0.214|
|24 + 1,001 with cover|356,592,414|302,195,470|298,862,909|321,854,541|283,283,762|0.208|
|WikiText start, 1,024 + 1|357,039,208|303,689,857|300,595,366|323,113,236|285,202,924|0.216|

In the last row, embeddings take 2,097,152 bytes, Q 119,460,700, K 59,200,712, V 58,765,748, O 58,726,676, down 58,788,216 and the winner 4. The 197,389-byte proof proper and request are separate. Even the final method cuts public value transfers by only about 20%. This measurement alone cannot establish potential cryptographic savings.

## Work to eliminate next

See [F0654](../Akita/Quotient.lean). There are about 30.1 billion QK integer products at 1,024 positions and about 1.9244 trillion at 8,192 positions. The latter extrapolates the current shape. Runtime for verifier computations without weights still needs separate measurement. Simply sending all differences in place of Q and K gives quadratic communication. Use [quotient and remainder reduction](I0144-quotient.md) to move differences, exponentials and multiply-adds into the proof. This alone leaves all six projections public. Investigate proving Q,K generation together or replacing them with earlier values while matching the original computation.
