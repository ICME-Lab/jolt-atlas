# GPU-resident rewrite

The old Rust, shaders and tests were removed before this independently authored
implementation. FlashProve supplies execution ideas, not source or a different
PCS. Akita dependencies are test-only; production uses std and macOS frameworks.

## Execution

A `Program` records numerical kernels, transcript updates, challenge generation
and proof reductions. A helper never submits or waits. `flush` is the single
explicit submission/readback boundary; `execute` consumes a program through it.
A caller can finish a bounded streaming window while retaining GPU weights,
transcript and live claims. Retired allocations are freed only after completion.
A failed program is poisoned and cannot be reused. Output reads require explicit
handles and happen only after a successful status check.

The Qwen3 decoder body is written directly as embeddings, repeated RMSNorm,
GQA/QK normalization/RoPE/Softmax/PV, residual, RMSNorm, gated MLP and residual,
then final RMSNorm. Tile and layer callbacks delimit storage windows; they do
not create committed hidden-state boundaries. Output selection and reverse
proofs are separate unfinished work.

Inputs remain compact: K16 one-hot uses one address byte per 16 logical values,
balanced digits use signed bytes, activations use i32. Projection, activation,
rotary and PV remainders use 32-bit storage. Wider QK remainders and normalization
division remainders use u64; signed normalization quotients use i64. Field arrays
are allocated when field operations need them, not as a general tensor format.
Opaque metadata cannot be passed as a numeric tensor. No hidden-state
commitment is introduced to resolve fanout.

## Transcript and arithmetic

The independent overwrite-mode Keccak transcript reproduces Akita's session and
instance binding, field messages, bounded PoW, canonical LEB128 nonces and
fixed-budget rejection pools. Test references compare actual proof bytes and
challenges, not only successful round trips. Public SHAKE256PagedV1 setup uses
XOR absorption, a separate convention from the transcript, and matches native
page boundaries and prefix reuse.

Quadratic Sumcheck sends q0 and q2, reconstructs q1 from the current claim, then
samples and applies a resident challenge. Equal operand handles share a fold.
The final domain of at most 256 entries is folded in threadgroup memory through
all remaining rounds; wire format and transcript order are unchanged. Final
values remain handles for successor relations. This does not authenticate the
initial arrays or replace PCS terminal checks.

Ring images use six independently generated NTT primes and centered CRT
reconstruction. Balanced decomposition can feed the next ring image without
CPU readback. This does not yet implement Akita's full commitment payload or
opening protocol.

## Complete proof requirements

1. Execute the fixed model, producing compact lookup/range addresses. Commit
   only required witness columns, without hidden-state commitments for fanout.
2. Consume output claims in reverse model order. Bind all independently batched
   constraints after their claims and witnesses. Preserve the Sumcheck chain.
3. Group actual witness columns and opening points using admitted Akita
   schedules. Do not infer proof counts from a BitZ capacity limit.
4. Implement root/recursive payloads, responses, lifted relations, native
   Stage 1/2/3 and terminal equations with the original transcript semantics.
5. Stream proof windows without retaining the whole proof. An independent full
   verifier must close every claim before any full-proof result is reported.

Steps 2–5 remain incomplete. Execution tests and standalone reductions do not
establish model proof soundness. There is no CPU proving fallback or substitute
PCS. Setup generation and raw ring-image timings are not full opening timings.

## Schedule observation

The retained public catalog has 39 entries. At a root, `input_witness_len` is
per polynomial, so total source length must include the polynomial count.
For 16 variables and one polynomial, 65,536 source values lead to a first
successor witness of 943,808 values (14.4 times larger). With 47 polynomials,
3,080,192 source values lead to 2,983,680 successor values (about 0.97 times).
For 20 variables and one polynomial, 1,048,576 values lead to 2,232,768 values.
Grouping changes how fixed recursive overhead is amortized. Multiplying a
singleton opening time by an estimated column count is not a valid whole-model
estimate. The earlier 1–3 hour prediction for 1,024 tokens is withdrawn.
Actual witness dimensions, opening-point groups and admitted schedules must be
counted before replacing that estimate.
