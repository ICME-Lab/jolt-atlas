---
id: I0086
from: [I0029, I0030, I0080, I0081, I0084, I0085, F0168, F0175, F0178]
keywords: [Qwen3-0.6B, tied embeddings, vocabulary projection, matrix sumcheck, argmax]
---

# How can one check cover matrix products for the whole response, input embeddings and the output vocabulary table?

Qwen3-0.6B shares its vocabulary table between input and output. One operation selects rows of the weight table and the other multiplies against every row. The small size of the input ID rows does not justify trusting them unconditionally. Express the embedding column read mixed across positions and the vocabulary projection as two linear forms on the same table.

The [experiment](../../bench/akita-opening-chain/research/qwen-fold/README.md) shares the within-tile output coordinate and the position coordinate, drawing independent coefficients for distinct output tiles and each input row. The first 10 rounds cover the input dimension of every matrix. Weight groups containing no selected ID finalize their values after four rounds for the tile index. Vocabulary groups with selected rows receive the column point, then check both reads together in 14 rounds over rows and tiles. This requires rereading the weights of those groups.

Simultaneously, a single digit table binds rounding across all layers and the argmax at each response position. Remainders of 10 and 16 bits use four and six digits respectively, and 27-bit gaps use nine digits. A single nonnegative sum checks the one-bit top digit constraints and zero padding throughout. The verifier recomputes attention and nonlinear operations from the public rounded intermediates and feeds the results into the next matrices. This public boundary poses a communication and verification time challenge for long contexts.
