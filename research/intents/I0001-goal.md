---
id: I0001
from: []
keywords: [Akita, LLM inference, polynomial commitment schemes, FlashProve, integer inference]
---

# How efficient can LLM inference proofs using Akita become?

The goal is to discover how far we can reduce the cost of proving LLM inference with Akita. For a fixed model and input, a third party must be able to verify for each request that the output matches the specified integer inference procedure. Use Akita for every PCS, including those for the model and intermediate tables.

For a new integer procedure, [preserving the reference model’s capabilities](I0406-bf16-quality.md) is a separate research goal alongside exact verification. Start from the original checkpoint and inference policy. Compare proof costs at measured quality levels. Released low-precision variants are useful controls, and their formats remain optional.

Matching FlashProve's proving speed and peak memory use under the same conditions is one milestone. Continue looking for gains beyond it. Identify what work is necessary, what can be shared or eliminated and how the costs scale with the model, sequence length and number of requests. When a change reduces one cost, account for any work it moves into registration, storage, communication or verification.

Maverick serves as the comparison workload for FlashProve. Seek constructions across model families, including Qwen3-0.6B and the [Qwen3.5-9B and Qwen4-35B-A3B targets](I0392-qwen-targets.md). For each proposed saving, specify which properties of the integer computation and the Akita commitment make it possible, what it removes and when it ceases to help. [The current research priorities](I0266-transfer-priorities.md) separate these questions from a particular benchmark implementation.

Use the [results of replacing only Ω](../../bench/akita-opening-chain/omega/README.md) for comparison. Leave the prime field, extension degree, witness selection, order of random draws, and division of precomputation open. Candidate numbers record the history of the discussion. They determine neither which method to adopt nor the order of research.

For the public intermediate values, start from [the FlashProve and Q10 cross-check](I0148-existing-qa.md) and the [earlier decision log](../events.md#L98-L112). The archived Qwen layer and the current full-request verifier answer different parts of the question.

The [shared attention proof](I0150-shared-attention.md) now verifies both projection reads and the local attention arithmetic together on whole Q10 requests. [O0014](../observations/O0014-attention-cost.md) records the tradeoff. Keep the original public path for an identical-model control. The API, integer bounds and measured prover cost are still specific to these cases.

## Full requests in development order

The [grouped Q10 proof](../../bench/akita-opening-chain/research/causal/README.md#check-the-grouped-trees) uses Akita for all four commitment groups. These cover the model, request-specific digits, 57 residual and normalization stages and all 448 attention heads. The [two model reads](I0150-shared-attention.md) and the local attention checks use the same table. [The input projection](I0155-embedding-link.md) connects the first residual to the tied vocabulary. The verifier no longer receives the QKV tensors or repeats the score and value products over all pairs. That version reads public normalization data, corrections, selected indices, counts and scores. The representative cover still discloses individual embeddings.

On the [fixed 1,001-prediction prefix](I0127-long-reply.md), the [residual-only packet](I0147-residual-product.md) was 241,940,235 bytes. The [grouped packet](../observations/O0020-paired-trees.md) uses 10,727,962 bytes. [Reversible transport](../observations/O0021-channel-defaults.md) measured 4,654,675 bytes after grouping and compression. The verifier always consumes restored bytes. [The projected first fold](../observations/O0022-key-fold.md) changes the work of producing this packet. See [the comparison across stages](../../bench/akita-opening-chain/results/pushed/tradeoff.csv) for the costs of the proof, request and reusable public material separately.

The [committed row proof](I0165-norm-rows.md) removes public Q/K normalization labels. The [same 1,001 predictions](../observations/O0029-norm-rows.md) use 8,657,172 packet bytes or 2,944,559 bytes with verified transport. The [range leaf computation](../observations/O0028-product-leaves.md) is common to this proof and its grouped control.

The [selected-key reduction](I0166-selected-keys.md) moves the maximizing positions for all heads into the early state commitment. The [same example](../observations/O0030-selected-keys.md) uses 7,744,355 packet bytes or 2,769,105 bytes with verified transport. The [rotating comparison](../../bench/akita-opening-chain/results/selected-keys/matched.csv) keeps both the model and the executable fixed.

[The multiplicity proof](I0167-multiplicities.md) puts the counts into the same state commitment. [O0032](../observations/O0032-multiplicities.md) gives 6,223,190 packet bytes or 2,276,295 after reversible transport for the same 1,001 predictions. [Channel occupancy](../observations/O0031-channel-slots.md) motivates testing [one more commitment for the high words](I0168-channel-slots.md) in the same state opening.

[The channel table](../observations/O0033-channel-slots.md) removes the two high-word lists. The same proof now uses 2,139,298 packet bytes, or 1,903,608 with lossless transport. The high and state groups share an Akita opening. The public residue still includes a directory, energy vectors, the quotient support and weighted bins.

The [packed forest](../observations/O0034-packed-forest.md) cuts 498,992 bytes of product messages from the full height and skips one expansion of the short quotients. The same proof uses 1,640,203 packet bytes or 1,404,513 after reversible transport.

The [two scale encodings](../observations/O0036-reciprocals.md) remove the remaining public norm energies. On the same prefix the proof uses 1,173,286 bytes or 1,100,874 after reversible transport. [Verifier samples](../observations/O0037-setup.md) motivate examining the public matrix and the memory for linear forms separately.

[One Akita opening](../observations/O0045-combined-opening.md) authenticates the model, digits, attention, high terms, late weighted table and residual reads at their own points. [The wider range trees](I0178-checkpoint.md) retain separate histogram comparisons. On p1001 the [six-group packet](../../bench/akita-opening-chain/results/wideall/sizes.csv) uses 692,074 bytes or 627,544 with reversible transport. Uncompressed, the proof plus a 4,108-byte request and 433,689 fixed bytes totals 1,129,871 bytes. This format still exposes the correction directory and model hints. [O0044](../observations/O0044-verifier-peaks.md) measures verifier storage on the related six-group format with smaller trees.

The remaining comparison requires a matched model, arithmetic, security assumptions, workload and hardware. The Q10 checks rely on the [gap, slack and high-word bounds](I0150-shared-attention.md). Current measurements do not settle completeness on arbitrary inputs, the security of the full noninteractive composition, secrecy, floating-point model equivalence or parity with FlashProve. The prover still builds a quadratic number of short quotient words.

## Later full-vocabulary tests

[Shared model and gate checks](I0191-gate-projection.md), [one residual product](I0192-stage-product.md) and [blocked scores](I0193-block-scores.md) underlie the later 1,001-prediction runs. Compare [O0064](../observations/O0064-suffix-overlap.md) for the proof with altered terminal overlap and [O0065](../observations/O0065-priced-replay.md) for an explicit conditional work schedule. The figures apply to the measured requests. Bounds for arbitrary inputs remain open.

[O0071](../observations/O0071-two-point-request.md) tests two independent comparison points in the same request. The 314,161-byte target-120 packet uses one opening for all six Akita groups. Its application draws have no positive nonce work under the fixed-pair model. The PCS retains its own work. The [entry projection](I0219-entry-prices.md), [direct lookup](I0220-direct-bins.md) and [checkpoint restoration](I0221-paired-memory.md) address different costs. None resolves full transcript security, privacy or a comparison with FlashProve under identical conditions.

[O0072](../observations/O0072-direct-bins.md) reduces the target-120 packet to 305,381 bytes. [O0073](../observations/O0073-challenge-runs.md) shows why the query budget depends on the response boundaries. The [streamed producer](I0221-paired-memory.md) reached a [median process peak of 8.03 GB](../observations/O0075-paired-memory.md) with identical public files. [I0223](I0223-roomy-pair.md) returns to the two official-format MoE requests for the matched comparison.

## Identical integer workload

The [shared MoE proof](I0223-roomy-pair.md) supports [independent local verification](../observations/O0077-roomy-pair.md) for each request. In [O0078](../observations/O0078-roomy-h100.md) one configuration completed the same sixteen small requests in 11.62 s against FlashProve's 12.14 s. Its GPU peak was lower and its host peak was 41% higher. The measurement does not address the cost of opening the full registered Maverick weights or establish equivalent security.

[The revised comparison of research directions](I0225-priorities.md) groups the original proposals by the missing evidence each can supply. It separates the trained long reply, the small paired MoE and the full-scale Ω-only control.

## Scaling the matched workload

[O0082](../observations/O0082-maverick-routes.md) reproduces the first 24 Maverick predictions at all 1,024 input positions per request. The batch touched 2,871 of 3,072 layer-expert pairs. In this batch, separately skipping every unused expert could save 6.75% of routed source bytes. [O0081](../observations/O0081-bank-points.md) and [I0230](I0230-single-root.md) instead test a shared point over all non-embedding weights. A complete control polynomial matches Akita's packed partial and response kernels. [I0231](I0231-model-rescan.md) quantifies the first response retry risk for a fixed source with uniform signs. Full model authentication, verification of the local trace and a matched end-to-end measurement remain open.

[O0084](../observations/O0084-dense-rounds.md) measures the two model scans and common product reduction with synthetic input at the full non-embedding dimensions. The median 4.47 s and 44.41 GB of device allocations leave the cost of a genuine authenticated opening, actual input production and trace processing unresolved.

[O0085](../observations/O0085-model-opening.md) adds a complete Akita registration and two verified openings to that synthetic workload. Each online interval was under 11.75 s. An isolated slot reconstructed and verified the shared model statement in 101,156 bytes given its expected claim. The next gap is the link to actual compressed weights and the request's own integer trace.

[O0086](../observations/O0086-compressed-source.md) checks all 434 integer tensor digests using one compressed copy of the public model. Its first 320 registration transforms took 73.5 s including source reads. The [layer-group question](I0236-layer-groups.md) considers retiring trace blocks as soon as their checks finish. The conditional interactive calculation there avoids a factor for the number of blocks under linked states. It still requires a valid local check for every false transition.

[O0087](../observations/O0087-layer-groups.md) prices layer checkpoints under the W13 planner. The smallest grouped model packet and the smallest response use different layouts. The [local continuation](I0239-trace-inputs.md) replaces separate trusted projection claims by one equation over the trace. Authenticating its inputs and the rest of integer inference remains open.

[O0088](../observations/O0088-volume.md) isolates new-worker loading from the one-time model acquisition. [O0089](../observations/O0089-maverick-products.md) connects the real 24-request replay and all non-embedding weights through one shared Akita opening in 84.33 s from the start of replay. This is a conditional statement. A verifier still needs 848 trusted trace bytes per request. The important missing measurement is the cost of deriving those claims from an authenticated integer trace while limiting live memory. Include the embedding and final prediction in that accounting.

[O0090](../observations/O0090-restart.md) reproduces the same product message, proof and predictions on a different worker with 56.07 s of preparation and registration. The change removed repeated fixed work. On the two real runs the projected replay took 56.64–65.81 s and the conditional product opening took 27.61–31.67 s. The next experiments can use this cached model to measure the missing local checks.

The [inverse transpose](../observations/O0091-rotated-read.md) can use fully retained signed quotients and remainders. The [shift inventory](../observations/O0092-aligned-shift.md) suggests a smaller commitment by leaving low digits virtual. The [normalized leaf](I0245-normalized-leaf.md) asks whether such a lookup can preserve the same 52 input families in the common model opening. Compare actual routing, prover work and verifier inputs before selecting a layout.

[O0094](../observations/O0094-shift-opening.md) links the normalized low terminal to one registered model opening in 155.33 s on the real batch. Regenerating the input projections alone costs 64.19 s. [I0247](I0247-row-sum.md) asks whether a partial sumcheck can eliminate that pass while preserving the same column proof. The trusted lookup and trace values still need an independent argument.

[O0095](../observations/O0095-row-sum.md) eliminates that second replay, reaching 83.31 s online at 73.83 GB allocated on the GPU. This leaves only a small margin for a simultaneous lookup tree. [I0248](I0248-reunite.md) asks how to retain the single model opening after independent local checkpoints. [I0249](I0249-late-scale.md) considers moving the change of lookup coordinates to the small final part of a product proof.

[O0097](../observations/O0097-low-products.md) verified both low-word occurrence products at all 1,152 layer and request pairs. The extra work after key capture took 29.21 s including an independent scan. This leaves a different point at every layer. Connecting those points to one authenticated model opening and reducing the 25.17 MB of public counts per request are separate opportunities. The single-replay experiment and this occurrence experiment cannot yet be combined by adding their times.

[O0098](../observations/O0098-reunite.md) connects the independent occurrence terminals and one registered Akita model proof in a single 24-request replay. It took 145.96 s at 79.28 GB allocated on the H100. There are still 25.17 MB of public counts and 1,616 bytes of trusted high corrections, head and input projections per client. Most importantly, the required input evaluations become known only after the local traces have been released. Accounting for their authentication and the remaining arithmetic is necessary before comparing complete proofs.

[O0099](../observations/O0099-early-inputs.md) specified all 277 projected input reads while their own layers were resident. The 24 clients recovered every late input for the shared model proof. The extra reductions moved the measured peak allocation down to 69.47 GB and the online interval up to 154.93 s. Authenticating these early reads together with each layer's high correction now has a concrete interface. Its cost and that of checking the local trace remain central to the full proof.

[O0100](../observations/O0100-live-trace.md) authenticates 7,776 local projections across all 24 slots with one trace opening per layer and one registered model opening. The serial online time was 260.32 s with 76.38 GB allocated. Two head scalars remain trusted at this interface when the public histograms are available. Those histograms account for over 25 MB of a roughly 30 MB recipient packet. The [overlap study](I0255-overlap-trace.md) and [binary count question](I0256-binary-trace.md) target different costs while preserving the separate obligation to prove that the committed trace implements integer inference.

[O0101](../observations/O0101-packed-trace.md) compares 342 layer configurations. [O0102](../observations/O0102-overlap-trace.md) repeats the full conditional projection workload with byte-identical proofs in 206.27 s. One pending opening saved 54.05 s with unchanged peak allocation. Only 14.37 s remained waiting after the next computation. Further work can address the histogram traffic and the unproved integer decisions while retaining the overlapped producer.

[O0103](../observations/O0103-binary-trace.md) removes the 48 public count histograms. The measured packet fell by 24.72 MB per client to 5.60–5.71 MB while the online time rose to 230.68 s. [The decision experiment](I0257-last-decision.md) asks whether the final layer can also authenticate the remaining two head reads and the selected ID, still conditional on the connection of its input to the normalized last state.

[O0104](../observations/O0104-last-decision.md) authenticates both remaining projected head values and the first maximum for a bounded committed input on all 24 slots. The recipients now need 5.62–5.73 MB and no trusted projection values. The run took 219.40 s with 72.27 GB allocated on the H100. The head input can still be independent of the final normalized state. [I0258](I0258-router-ranges.md) tests whether the unfilled portion of the existing lookup domain can check all expert choices and their input scaling without another commitment.

[O0105](../observations/O0105-router-ranges.md) checks 589,824 expert choices and the scaling of the selected inputs using existing range space. The run took 228.08 s online with 72.27 GB allocated and added 52,904 bytes per recipient. The bounded router input and head input still require connections to the intended states. [Delayed boundaries](I0259-state-link.md) and a [registered embedding](I0260-embedding-group.md) address this gap at both ends and between successive layers.

[O0106](../observations/O0106-state-link.md) ties all 24 input token lists to registered embeddings, checks 1,128 internal state transitions in the field and verifies the final normalization and its head projection. Online time including embedding registration was 259.89 s. Each client receives 5.83–5.93 MB including a disclosed final row. The next question is how much of the internal arithmetic can be covered by a small number of products. [The affine gate intervals](I0261-gate-intervals.md) start with the wide gate and the bounded up projection.

[O0107](../observations/O0107-gate-intervals.md) checks the SiLU relation, signed up value and their joint use at 19,327,352,832 hidden units in 339.86 s online. The second tree added 1.019 MB per recipient. Both trees still leave the internal norms and attention computation as open obligations. [I0262](I0262-clamp-starts.md) tests whether the second tree also has room for all clipped Q, K and V values.

[O0108](../observations/O0108-clamp-starts.md) reuses the gate domain to check all 8,455,716,864 high Q, K and V words, adding 31,703 bytes per sampled recipient. The online measurement was 371.77 s. [I0263](I0263-norm-sums.md) asks whether two small sums per row can authenticate both internal norms and the residual differences. The complete causal attention computation remains open.

[O0109](../observations/O0109-norm-sums.md) checks 2,359,296 internal norm rows with two disclosed sums apiece and checks the input range of O. The measured online interval was 408.05 s. [I0264](I0264-causal-maverick.md) transfers the Q10 causal identities and hidden address proof to this same trace. [I0265](I0265-low-bit-operators.md) asks which measured forms of low-bit structure can eliminate work in the Akita commitments and responses themselves.

[O0111](../observations/O0111-causal-maverick.md) adds the causal attention reduction and checks 24 individual output claims, with 649.008 s online for the batch. It provides a comparison workload for [the cross-model questions](I0266-transfer-priorities.md). [The address replay](../observations/O0112-address-banks.md) separates a change to communication from a change to the physical table. [The observed distributions](../observations/O0113-low-bit-operators.md) motivate translating the exception terms of nonlinear functions onto a smaller shared alphabet.
