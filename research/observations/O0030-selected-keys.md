---
id: O0030
from: [I0166, F0858, F0859, F0860, F0866, F0870, F0873, F0874, O0029]
keywords: [Qwen3-0.6B, causal attention, winning key, address bits, Akita, communication, verification, histogram]
---

# One set of addresses for the reference, swap and restoration

On [eight Qwen3-0.6B Q10 requests](../../bench/akita-opening-chain/results/selected-keys/compare.csv) the [selected-key proof](../intents/I0166-selected-keys.md) preserved the request and prediction bytes, model and digit material, high corrections, all public counts and the attention commitment from [the row control](O0029-norm-rows.md). The selected format carries no maximizing positions. The state commitment now includes the address bits. Its group and the original QA group each use a single opening point.

At height 1,024 the [byte comparison](../../bench/akita-opening-chain/results/selected-keys/sizes.csv) removes 917,504 bytes, adds 4,800 bytes to the attention reduction and 80 bytes to the state reduction. The variable opening lengths yield a net saving of 912,423 to 912,817 bytes. The five new 1,024-by-1,024 planes take 10,485,760 private signed-word bytes. At height 64 the three extra planes take 393,216 bytes to remove 57,344 public bytes before proof costs.

On the 24-token prompt and 1,001-prediction prefix the packet fell from 8,657,172 to 7,744,355 bytes. With 4,108 token bytes and 441,840 reusable bytes the example totals 8,190,303 bytes. Of the raw packet, 1,572,864 bytes are six full 16-bit histograms. One of these determines the order of weighted quotient residues.

[The independent verifier](../../bench/akita-opening-chain/results/selected-keys/portable.csv) used public artifacts alone. [The four additional runs](../../bench/akita-opening-chain/results/selected-keys/checked/compare.csv) recomputed the retained model contractions with all 16 public files identical in each case. [Fresh proofs](../../bench/akita-opening-chain/results/selected-keys/relations.log) rejected an address in the future, a nonbinary digit and nonzero digits in the padded time and head slots. These test the join to the committed words. The [packet tests](../../bench/akita-opening-chain/results/selected-keys/rejections.csv) change already fixed messages.

The [verified lossless transport](../../bench/akita-opening-chain/results/selected-keys/transport.csv) with majority grouping and shuffled compression fell from 2,944,559 to 2,769,105 bytes on p1001. The original positional list compresses well, so the saving on this channel is 175,454 bytes. The packet verifier consumes exactly the raw files after decoding. The absence of a public index list implies no secrecy for an unmasked proof.

The [balanced comparison](../../bench/akita-opening-chain/results/selected-keys/matched.csv) used a single release executable with the Metal trace, four Rayon threads and full reuse of the retained model contractions. Each mode occupied all three order positions on each request. All 288 public files were checked for exact equality to their respective reference. The timings include fresh process startup, proof I/O and a separate verification process. They exclude registration, autoregressive decoding and transport compression.

On p1001 the median prover times were 61.18, 61.22 and 62.09 seconds for grouped, rows and selected. The corresponding verifier medians were 0.49, 0.48 and 0.49 seconds. The selected prover and verifier median process peaks were 5,726,765,568 and 621,824,832 bytes. On wiki00 the median times were 56.49, 56.18 and 56.94 seconds to prove and 0.45, 0.43 and 0.44 seconds to verify. Within a block the prover difference from rows was +0.80 to +1.34 seconds on p1001 and +0.66 to +0.83 seconds on wiki00.

The M3 Pro is shared with other work. The three samples per method show the local cost of the extra relation. They cannot predict the corresponding CUDA implementation, a different arithmetic contract or a longer context. The tests establish neither hiding nor an end-to-end security level.
