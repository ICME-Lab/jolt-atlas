---
id: I0106
from: [I0017, I0081, I0099, I0103, I0104, I0105, F0178, F0258, F0290, F0297]
keywords: [Akita, multi-client verification, shared challenges, batched opening, Fiat–Shamir, FlashProve]
---

# Can two requests share one Akita weight opening while each user verifies only their own response?

Within [I0017](I0017-batch.md), investigate when users can verify their own claims without the other user’s intermediates or request text. Even after [I0105](I0105-shared-source.md), weight row contraction and opening 38 groups still repeat for every request.

## Elements drawn from prior work

- [Zhang et al., USENIX Security 2022 §3.2](https://www.usenix.org/system/files/sec22-zhang-jiaheng.pdf#page=10) combine different verifiers’ transcripts in a tree so each verifier can reconstruct shared challenges from a path alone. We used [FlashProve’s bibliography](https://github.com/anthropics/FlashProve/blob/main/PUBLISHED-WORKS.md) to check this technique and the [corresponding implementation](https://github.com/anthropics/FlashProve/blob/main/blocks/iop/lin.h).
- [FlashProve’s weight check](https://assets.claude.com/8e1d181a83015078581c92d896757041713f0160.pdf#page=14) builds a tree once each request’s linear claims are fixed. Here the row and column sumchecks depend on successive messages. Building a tree only once at the start and revealing all future challenges then would let later messages adapt to those challenges.
- [zk-Sable](https://arxiv.org/pdf/2612.01392#page=2) recursively proves batch verification for public weights and hides the other user’s input at the last stage. Our priorities are independent verification and weight sharing. Hiding even short digests of the other side remains unverified. The spot checks and unchecked selections of [FlashProve-Next](https://arxiv.org/pdf/2611.33741#page=15) address a different setting from greedy generation checked at every position here.

## Coordinates to share

Fix the public order of two requests. Bind all digit commitments first. Absorb the slot number, catalog, registration, both sets of digit commitments and the user’s own request and auxiliary values into that user’s transcript. Keep attention start positions, EOS, claims in each message and terminal checks separate. Simply adding both equations would cancel errors of 1 and −1.

Only for the 10 embedding rounds and the first 14 main rounds, after receiving messages, concatenate the left and right transcript digests in order to form a tree root. Bind the previous common root, stage number and purpose. Each verifier reconstructs the same challenge from their transcript and 32 bytes from the other side per round. Other row tags, numerical checks and the final 10 coordinates proceed independently. Combine once more at completion, including the final messages.

W finishes evaluation after 10 row axes and 14 input column and tile axes. Both requests require the same point. The low-bit partial sums of [I0099](I0099-row-first.md) can be shared with different selectors if row challenges agree. Compute the separate column coefficients used to weight input embeddings independently for each request. One set of W partial evaluations saved partway through [I0103](I0103-aligned.md) also suffices.

Each request has four online D tables and three H tables. Given the other side’s last 10 main coordinates and seven evaluations, the shared 14 coordinates suffice to construct all opening claims. Each verifier derives their own points and values. Feed 38+7+7 groups into one Akita verification. Even with a self-reported opposite branch, the other equation must be unable to cancel an error on the verifier’s side. We make no claims about correctness of the other request, coverage of all service requests or consistency of the presented tree across users.

## Estimates

- Weight projection and partial sum computation drop from twice to once. Weight openings drop from 76 groups to 38. Online openings remain at 14 groups. Holding both sets of digits simultaneously increases storage from 42 MiB to 84 MiB. Add per-request intermediate tables and public auxiliary values. Distinguish cumulative proving work from concurrent storage.
- In Akita’s plan the first 13 groups use axes through 12 and the last group through 13. The latter splits into four and nine axes. The single-request split of two and 11 axes cannot be reused. Root partial evaluations go from 337,920×2 to 366,592 elements, and the first recursive witness from 207,122,432×2 to 226,839,552 coefficients. These ratios do not predict proving time.
- Each verifier needs 25×32 bytes of branches, 17×16 bytes from the other side and 1,792 bytes for the other side’s seven commitments. Also distribute the shared Akita proof to each verifier. Report both total delivery to two users and the volume the prover produces once.

## Scope of soundness

Consider an interactive setting where, after fixing each message, the next challenge is uniform even conditional on the entire transcript so far. For a single request each coordinate has the usual check’s distribution, allowing an arbitrary adaptive prover including the other side’s behavior. Distinguish applying the conditional bound from [I0099](I0099-row-first.md) per request from the union bound for false acceptance of either request. Squaring under an independence assumption is invalid. Path verification, concrete Fiat–Shamir losses and Akita soundness require separate treatment. Published theorems do not transfer automatically.

## Results for two requests

See the [implementation and reproduction instructions](../../bench/akita-opening-chain/research/qwen-fold/README.md), [measurements](../../bench/akita-opening-chain/results/qwen3-fold/pair.csv) and [check records](../../bench/akita-opening-chain/results/qwen3-fold/checks.log).

- Japanese had 16 input and 11 output tokens, English 19 input and nine output tokens. After generation we used 26 and 27 rows respectively to check all 28 layers and all 151,936 candidates through the first end marker. Each slot verified separately even after swapping sides or putting the same request on both sides.
- With separate proofs, the GPU reads 557 and 565 of the actual 569 tiles. With shared challenges, the host partially evaluated the 13-tile union of the 12 and four selected tiles, and the GPU contracted the other 556 tiles just once. A seven-bit split needs 1.625 MiB for partial sums of 13 tiles. The 14 and eight blocks of request-specific selector computation remain.
- We retained 38×16,384 contracted weight elements once. After both sides fixed each message, we checked that no readers remained and updated the same storage. Over 14 stages, 622,592 elements shrink to 38. This saves 622,554 linear interpolations compared with two contractions. Compared with a control duplicating one GPU output for the two requests before computation, the contracted weight tables alone avoid 19 MiB of copies. Multiply-adds with per-request coefficients remain. This is multilinear evaluation before Akita’s internal ring Fold.
- In the depth-7 control, all 366,592 partial evaluation elements across 52 groups matched standard Akita computation. Changing the row split to five bits and digit table expansion depth to 9 while updating the same buffer 14 times gave byte-identical verification files for both requests. Digit storage at depth 7 is 56.34 MiB per request and 112.69 MiB for two. These figures exclude inference memory, host tables and Akita internals and do not measure overall peak memory.

|Item|Separate, total for two|Shared, stored once|Shared, delivered to two users|
|---|---:|---:|---:|
|Digit commitments|3,584|3,584|7,168|
|Users’ own reductions|17,056|17,056|17,056|
|Other side’s branches and tail data|0|2,144|2,144|
|Akita opening|152,824|76,465|152,930|
|Subtotal|173,464|99,249|179,298|
|Total including public auxiliary values|18,643,736|18,569,521|18,649,570|

Counts are in bytes and exclude registration and public requests. Producing the common opening once reduces core storage by 42.78%. Including auxiliary values limits the reduction to 0.398%, and total separate deliveries grow by 5,834 bytes. Each verifier checks 52 groups without doing arithmetic for the other request. Assess separately the benefit of sharing weight accesses and openings, 24 synchronization waits, simultaneous storage of two requests’ tables and the burden of sending auxiliary values and recomputing attention and other operations.

The [Lean checks](../Akita/Clients.lean) cover left-right order and point reconstruction, deriving a compression function collision from distinct equal-length digest sequences with the same root, counterexamples involving error cancellation and premature challenges, and a union bound for shared challenges. Assuming the conditional error in [I0099](I0099-row-first.md), the per-request bound is below 2⁻¹²⁰. Doubling it for false acceptance of either request gives a bound below 2⁻¹¹⁹, insufficient to claim 2⁻¹²⁰. Security bits for the noninteractive version and full system remain undetermined.

Using only one side’s file, we rejected 194 and 193 modifications respectively. Tests included individual changes to all 25 digests and the other side’s 10 coordinates, seven evaluations and seven commitments, all of the user’s tokens, trailing data and noncanonical forms. Separately, changing one input ID while retaining the honest witness and recomputing from scratch broke the terminal equality. Truncating one side’s input terminated before opening without waiting indefinitely for the other side.

Of 533 elements in each reduction, 122 matched at the same indices, comprising 84 provisional down values and 38 terminal weights. Their zero-based indices are 110–193 and 230–267. Extracting these together for storage could save another 1,952 bytes, but each verifier needs them. The table reflects actual files without deduplication within reductions.
