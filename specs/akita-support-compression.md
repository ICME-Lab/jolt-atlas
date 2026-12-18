# Support compression and signed balancing

| Field | Value |
|---|---|
| Status | proposed |
| Parent | [Joint projection](akita-joint-projection.md) |

## Question

Can a small amount of independent randomness generate many per-site queries with a provable integer extraction bound? Can a short sign choice remove the absolute-mass barrier for honest replies?

## Analysis

Separate the minimum number of short answers needed for one integer representative from the distribution generating the queries. Investigate signed combinations over permutations of a finite support space. Use Boolean finite differences and study the extra cost of factored query evaluation. Separately compare common signed folding and Parseval energy bounds. Treat a sign chosen after seeing supports as an adaptive message whose choices must be counted.

## Validation

Prove algebra, honest response ranges, finite counts and their composition with the preceding normalization statement in Lean. Enumerate exact ranges and costs for specific choices. Include both choices of random variables and transmitted values. Exclude unverified conclusions about hardware and deployed protocols.
