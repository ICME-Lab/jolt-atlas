# Whiteout feasibility study for FlashProve

The [digit-lookup study](flashprove-smallness.md) ends in visible evaluations.
Test the narrower question of whether two linear TIE checks on the same
qa can terminate in a single masked opening with no clear sumcheck messages
or terminal evaluations. Keep the fp64 Ext2 experiment for comparison.

The Jolt preview uses a prime field for masked claims. Use its native
parameters in a separate test and map only bounded integers into that field.
A conversion of field residues would change products and challenges.
Test first with archived public trits and then with an early dense hiding
commitment, two fresh trit streams and a later digit commitment. Treat the
one-hot polynomial count and row layout as experimental choices.

Acceptance requires proof verification using public inputs only, rejection
of changed masked rounds, opening claims, bytes and trits, and rejection
of a wrong residual relation with the same messages. Check both a direct
sumcheck and factored variants. This does not certify zero knowledge,
digit ranges, inference semantics or an extension-field Akita schedule.
