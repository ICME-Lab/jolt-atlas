# Checkpoint memory in the paired Q10 producer

[I0221](../research/intents/I0221-paired-memory.md) tests whether first-round streaming at the four-key level and a two-round grid at the two-key level can halve the largest restored vectors. The governing condition is byte equality for the same signed source, reader and price table.

- Retain the ordinary reader, all transcripts and both original scalar comparisons. Make the reconstruction choice local to the producer.
- Verify the two low rounds against the current materialized reduction, including a zero old coordinate, multiple panels and both copies. Check an actual full p1001 proof through the existing verifier.
- Separate array sizes, process peaks and host timings. Checkpoint reconstruction can exchange arithmetic for memory. Use no timing from concurrent builds to compare the policies.
