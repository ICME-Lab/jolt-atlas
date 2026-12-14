---
id: I0124
from: [I0001, I0082, I0084, I0091, I0098, I0111, I0112, I0114, I0115, I0118, I0119, I0121, I0122, I0123]
keywords: [Qwen3 prefill, long-sequence verification, causal recomputation, gate panels, Akita opening, public intermediates]
---

# Can a third party verify long inference proved with the same registered weights?

Apply the separation of weight checks and panels in [I0123](I0123-panels.md) to actual Qwen3. As length grows, distinguish which first becomes limiting among Akita dimensions, narrow GPU additions, digit storage, causal Attention and public values.

Keep the Q10 weight tables and extend the positional rotation defined by the [original integer computation](../../bench/qwen3_segment_input.py) across the sequence. Target 1,024 positions. For controls at small boundaries use the same responses as before partitioning. Independently check registration fingerprints, termination, residual continuity and vocabulary checks for all prediction positions. Distinguish measurements beyond the short-input range.

## Measurements

See [times and bytes per input](../../bench/akita-opening-chain/results/qwen3-fold/panels.csv) and [phases within proofs](../../bench/akita-opening-chain/results/qwen3-fold/panel-phases.csv). We combined CPU and Metal on an M3 Pro, starting one process per input and running each once in sequence. We excluded inference, registration and trace generation but included loading and recommitting weights, streaming pregenerated files and writing proof files. Peaks measure process peak memory footprint via /usr/bin/time -l, distinct from dedicated GPU memory.

|T|P|R|Low-digit tables|Gate tables|Proving s|Verification s|Prover peak B|Verifier peak B|Body B|Public intermediates B|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|54|38|17|6|6|4.89|0.21|1,704,744,128|48,579,648|87,135|18,824,780|
|216|209|8|24|24|11.32|2.16|2,042,075,200|142,886,272|105,575|75,295,500|
|1024|1017|8|84|114|67.52|40.21|3,555,140,928|578,259,136|197,401|356,882,372|

P counts input, R counts output through the first EOS and T=P+R−1. Each input used a system message repeating English text to adjust length and a short arithmetic question. At both 216 and 1,024 positions generation produced “2 + 3 = 5” and EOS. This measurement did not check 128 outputs of a long response. At 54 positions we checked 17 outputs. Moving the existing short Japanese and English examples into the 54-position plan preserved every byte of weights and public intermediates and passed verification including unused panels.

The [comparison of sequential generation and causal recomputation](../../bench/akita-opening-chain/results/qwen3-fold/panel-trace.log) checked hashes of linear operation results and hidden states across all positions per layer and directly compared the full response vocabulary. At 1,024 positions this covered 352,321,536 prerounding values, 29,360,128 hidden states and 1,215,488 vocabulary scores. We checked the specified integer model. Equivalence with the original BF16 model remains unexamined.

The [layout and plan](../../bench/akita-opening-chain/results/qwen3-fold/panel-plans.csv) share registered weights and batch two Akita opening groups for one request. At 1,024 positions there are 36 weight and 198 online polynomials. Top-digit and gate tables cover 27 rows each. Keep one weight evaluation point across all positions. Position coefficients never reset at panel boundaries. GPU digit responses unpack pairs every 6 tables before adding. See also [signs and bounds](../Akita/PanelFold.lean). At 1,024 positions all 87,552 extension-field partial values and weight and digit responses matched the reference implementation. All 4 output files of the fast configuration also matched exactly.

A verifier isolated with only public files accepted all cases and rejected two types of column swap and two types of point change. At 54 positions it individually rejected 194 mutations. We also modified digits before proving. None of 6 cases produced a new proof, covering zero-based rows 27 and 53, second-panel sign and top digit, and padding in low digits and gates. These execution checks cannot substitute for a cryptographic soundness proof.

At 1,024 positions final opening took 1.113 seconds and input-side recomputation and reduction took 39.224 seconds. The verifier also performs the latter. Including communication, verifying one request requires 357,079,773 B plus the public model description and request. Public intermediate values provide no hiding. Speed and memory comparison against FlashProve under identical conditions remains open.
