# GPU-resident rewrite

The previous source and tests were deleted in 9ba89bca7. This implementation is
written independently from the protocol specifications. FlashProve is an
execution reference only; no implementation source is copied.

## Execution contract

All numerical operations append commands to one program. Intermediate tensors,
claims, transcript state, commitments and opening witnesses are GPU allocations.
No arithmetic function submits or reads an allocation. Only program execution
submits and waits. Explicit public outputs may be read after completion.
A program can represent a streaming window, but there is no implicit operation
boundary that flushes it. A complete proof must close every terminal claim.

Production does not link Akita crates. Akita crates belong only to tests, where
they may check independently generated commitments, transcript bytes and proofs.
Production has no external crate dependencies. Metal is called through the
macOS system frameworks; field arithmetic is independently implemented over
the original Akita prime. Additional crates require approval.

## Complete proof flow

1. Execute the fixed model and produce compact lookup/range addresses. Commit
   only the required witness columns; do not commit layer activations for fanout.
2. Consume output claims in reverse model order. Fanout claims enter the producer
   relation with independently bound transcript weights. All model, lookup and
   range Sumchecks share the resident transcript and command sequence.
3. Group actual witness columns using their dimensions and the admitted Akita
   schedule, rather than splitting a capacity estimate into singleton proofs.
4. Record Akita root commitments, responses, range/relation Sumchecks, recursive
   witnesses, successor commitments and terminal equations in protocol order.
5. Read status and public proof bytes only after the queued window finishes.
   Serialization must neither change transcript semantics nor retain all proof
   windows in RAM. No proof is reported complete before an independent verifier
   accepts the full sequence.

## Implementation status

The replacement starts with the common recording/execution machinery and exact
field/integer/ring arithmetic. This is not yet a model prover or an Akita PCS.
Native schedule decoding, transcript, all recursive PCS stages, model reverse
relations and full proof verification must be written before performance claims.
Historical timings and the withdrawn whole-model extrapolation are not results
of this implementation. No CPU fallback or toy proof substitutes for that work.
