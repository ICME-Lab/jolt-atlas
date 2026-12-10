# Qwen3 forward layer proof

Follow FlashProve's feed-forward and attention segment structure. A public
program fixes the tensor layout and constrains all readers to use the same
committed tensor. Claim reduction inside one segment may run in reverse.
The forward boundary is the previous segment's output commitment.

The relation verifier takes the program, public commitments and proof
messages. It evaluates public coefficients directly and collects linear
forms over committed tensors. A batched reduction converts those forms to
Akita evaluations. Arithmetic uses fp64 with the quadratic extension and
compressed sumcheck. Lookup constraints use Shout. Segment opening claims
can be passed to the staged Akita prover and its corresponding verifier.
The proof proves the configured Q10 computation for the pinned weights.
