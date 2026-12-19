---
id: I0809
from: [I0001, I0607, I0778, I0803, I0807, I0808, O0419, F6405, F6418, F6423, F6426, F6591, F6594, E05740, E05741, E05742]
keywords: [four packing folds, suffix price, checkpoint extraction, actual oracle visits, verifier completion, paired work, security bits, Akita, time-success ratio]
---

# Can the complete statistical price fit 120 bits of prover work?

Use [Akita](https://opencryptology.org/2026/1983/text) with the full classical keys and application of [I0808](I0808-cuts.md). Establish the loss over all positive prover budgets. The root and suffix shapes come from the three-claim design in [O0419](../observations/O0419-joint-channel.md). The configuration of mathematical challenges below is part of the proposition. A separate refinement would need to justify its use for a particular transcript implementation.

## Four packing levels

Equation (127) prescribes packing for at most the first two nonterminal folds in the analyzed family. Here use four. Also permit one direct Euclidean response at each of several eligible levels. Retain I1–I3, C1–C6 and E1–E3 of Definition 9.2 with the mode and level predicates modified as specified here. Use no setup offloading or response chunking. Retain F2 and F3. The following extension is needed before applying the two-cut argument.

Take a prefix of quotient-lift, direct-coefficient folds, each on the coefficient route. Each except the root has one incoming recursive witness and one evaluation. Follow this prefix by ordinary evaluation-trace folds and their terminal. Use the scheduled commitment and source-comparison inventory at every occurrence and check the size and sampling conditions for this whole schedule. A direct Euclidean check occurs only at a single-source evaluation-trace level. The certificate construction and error in Proposition 10.44 apply with these mode choices.

Proof. Work backwards from the terminal.

1. At the last input the proof is unchanged by Section 8.2. Retain the preceding binding to the full terminal inner state, including the clear partials fixed before the fold. This also covers a failed draw by rejection of the extension.
2. For a nonterminal level use the local certificate before its successor. By Section 8.1 both opening methods pass an evaluation of a base-field successor witness at an extension-field point. The same evaluation grid and commitment shape are part of the edge equality. At an evaluation-trace receiver use Definition 10.27 including the nonzero test. At a one-claim packing receiver use the ordinary opening of Section 5.3 with coefficient one, no new batch and no tensor step. There is no conversion of an extracted arbitrary vector using an honest smallness premise.
3. For each fixed successor source use the proof of Lemma 10.42. Until the handoff it uses the actual mode's ring rows, digit support, range tree, norm and relation sum-check. After it use the pending single claim in step 2. For packing this is already the receiving scalar row. For evaluation trace its local tensor checks reduce it to that row or to the terminal partials. The same proof applies when a later level has another direct norm check. Its table, norm bound and claims are specific to that level and Lemma 10.34 uses no norm message from a neighboring level.
4. For the flat fold combiner use the proof of Corollary 10.32 starting at the exact branches just obtained. At an inserted packing level, first compare commitment and partial-evaluation digit paths under the common frozen payload. The digit alphabets and comparison classes are the scheduled ones. The subtraction for a coordinate uses its local subring equation, the same challenge in the ambient equation by C1, and the packing partial and scalar map. Thus this is exactly the coefficient case of the proof of Theorem 10.31 with the level's own matrices and dimensions. No earlier folding challenge enters those equations as a variable. On evaluation-trace levels take the other case with its local response certificate. In both cases the resulting source is compared by Corollary 10.25. The comparison does not assert that the partial-evaluation data at different points agree.
5. This constructs the same checkpoint, plain and flat stages inductively for every level. Their candidate maps and costs are local. Joining certificates uses only the fixed edge equality. The total number of comparisons is included in the running time. The extraction theorem uses the combined inventory for the whole run. Its polynomial-tree condition must be checked with the actual number of levels.

This is a proof for the stated family. A different ordering with setup groups would require the two-claim receiver argument as well.

## A concrete statistical profile

Write $p=2^{64}-59$ and $q=p^2$ for the field size of [F5916](../Akita/Q4Field.lean). Use exact independent coordinates in the ordinary answer law of Remark 10.18. Use one indexed key per live block, with one claim in each group, by (188). Condition E2 includes abort on exhaustion of a rejection sampler. Neither a response trial nor an extra work predicate discounts any indexed charge. An independent extra rejection check may be kept with its nonce in the key and ignored for this upper bound. It may be exposed as an auxiliary function. No subsequent challenge may identify two message prefixes that were different before that check.

The levels of the mathematical profile have the following parameters. The ordinary counts in the last column include the tensor questions of the receiving level. A tensor reduction belongs to the preceding checkpoint segment. The final level has no new checkpoint.

| Level | Blocks in each group | Method | Response | Range variables | Tensor rounds | Ordinary |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 0 | 128, 512, 512 | packing | coefficient | 28 | 0 | 61 |
| 1 | 298 | packing | coefficient | 24 | 0 | 53 |
| 2 | 68 | packing | coefficient | 21 | 0 | 47 |
| 3 | 30 | packing | coefficient | 20 | 0 | 45 |
| 4 | 13 | trace | coefficient | 19 | 19 | 63 |
| 5 | 16 | trace | direct | 19 | 18 | 64 |
| 6 | 11 | trace | direct | 18 | 18 | 61 |
| 7 | 7 | terminal | clear | 0 | 17 | 18 |

For the coefficient folds use the unfiltered sparse sets of Section 3.2. Dimensions 64 and 128 have respectively 31 single and 10 double magnitudes, and 31 single magnitudes. The counts follow by first selecting the positions of the singles. [F6595](../Akita/Q4Folds.lean) verifies both counts and the numerical splitting condition in (20). A direct or clear Euclidean response may use the dimension 128 filter with threshold 13 of Theorem H.2 and H.3, subject to its scheduled norm profile. H.3 certifies at least $2^{128}$ accepted elements. The dimension 64 filter of Table 12 concerns a different family and is not used. These statements use the paper's samplers and alphabets. In particular a rejection depending on the response never defines the denominator of (188).

Use the nonterminal single-stage range polynomial with scan radix eight in Section 6.1. Lemma 10.42 charges a binary residual reusing the range point only once. For a direct norm merge apply (185). Each nonterminal level has one ring challenge, one range vector and one relation-row vector. The seven row widths are 6, 4, 4, 4, 4, 4 and 3. With (186), take ring degree ceilings 4095, 511 and then 255. The level-dependent work guards are respectively 12, 9 and then 8 bits for the ring, 5 bits for the range vector and 3 bits except 2 at the last row vector. Use 3 bits on every degree-five range round and 2 on each degree-three relation or degree-two tensor round. All 391 of these sites use at least two bits. The other 21 have one bit and degree one. These are the six binary batches, seven final batches, four one-coordinate tensor points and two pairs of direct norm draws. This uses the first-dispute degree from the paper at each site, with the guard fixed at that same address.

By [F6596–F6598](../Akita/Q4Folds.lean), every ordinary or indexed address costs at most $1/q$. Counting 412 ordinary and 1595 indexed entries gives at most $2007/q$ for the suffix. The application already owns the evaluation batch. A complete verifier has total weight at most $9368/q$ in either mode. No verifier profile is counted twice. Equation (197) gives $T_0=2156599200817152$ and $K=4T_0=8626396803268608<2^{53}$. Even $K$ is below the square of the explicit length $2^{32}$ of the largest root. When varying the schedule, a family bound in E3 remains necessary.

## Charging the final verifier

Let $Q$ bound the prover queries before its one final submission. Repeated addresses need only be counted once for the error, but all oracle calls and all other work count toward the reduction's cost. Distinguish domains for each mode and lane. Classify as cheap only the 391 ordinary types with at least two work bits identified above. Count every distinct visit of these types, including failed work and attempts on abandoned histories.

Modify the prover for the extraction argument. Simulate its original behavior and retain the output only if it visited at least 41 distinct cheap addresses in this domain. Otherwise submit an always-rejected statement in an additional disjoint domain. This modification makes no additional prover queries. For the extra statement take a structure of the same length with just a first checkpoint and subsequent plain stages, no accepting certificates, a one-element candidate, constantly false defect bit and empty bad sets. Every required map on a certificate has empty domain. All its address fees vanish and its tree has size two. Extend the relation by no witnesses there. The first bound of (160) applies by Remark 10.19. All original keys and all original query laws are preserved. This device avoids conditioning an extraction experiment on a property of the history.

On any simulated run with $N$ distinct original prover visits in the selected domain, at least 41 cheap visits save $41(232-1)=9471$ units relative to $232N$. This exceeds the entire completion cost. A shorter run has zero additional charge under the modification. Hence the expected sum in (160) is at most $232\,\mathbb E[N]/q$ by [F6606–F6609](../Akita/Q4Visits.lean). This estimate is pathwise before taking the expectation.

It remains to bound successes discarded by the modification. The packet specifies its ordered message keys, including every nonce, before the verifier runs. In particular any successful packet uses 391 distinct cheap keys. On a short success at least 351 of those have not been queried. Fix all other randomness, including all oracle data except the low two work bits of the cheap keys. The original prover is a decision tree on independent two-bit values. Select 351 unvisited keys by a fixed rule on the packet and the visited set. Their pairs are all zero. Changing those pairs leaves the visited set and the packet unchanged, so the same selection is recovered and all the digits can be read back. Restoring zero gives the starting table. This injects the product of the short-success set and $4^{351}$ choices into all tables, giving $2^{-702}$ by [F6599–F6601](../Akita/Q4Untouched.lean) and [F6602–F6605](../Akita/Q4Play.lean). For bounded algorithms the relevant key universe at fixed other randomness is finite. Equivalently expose only the finite decision tree and the union of its returned keys. Average over the fixed coins.

For a pair apply the argument to the two projections of the original prover. In each, the other domain is an independent auxiliary function kept fixed during extraction as in Definition 10.15. A projection need not run the other verifier. A false common report gives a false single report in both projections, even if the other domain's calls influenced the lead. Couple their original runs on the very same tapes. Their distinct visits have sum at most $Q$. Average the two inequalities, using linearity and [F6612](../Akita/Q4ProjectWork.lean). No independence of the acceptance events is used. The comparison algorithm can select a uniform projection before running the extractor, with the other domain sampled lazily. Its probability of outputting a comparison witness is precisely the mean of the corresponding probabilities. This applies also to an interleaved search over many leads. The setup distance is paid once.

## Conditional work theorem

Let $B(Q)$ be the sum of the setup statistical distance and the original inventory advantages for the comparison algorithm, including the last model-reference comparison of I0808. Add the mean price of the unresolved original-label event if using the original mode. Add any truncation price required by Lemma 10.20(ii). A full-key experiment requires no compression term. The comparison algorithm has at most $(Q+2)K$ expected prover runs by Theorem 10.17. Evaluate the advantages at the resulting cost including attached work, sampling, auxiliary queries and registration. This cost can be far above the original query count. In the paired case use the randomly selected projection. The complete result on a mathematical replay satisfying I0808 and the specified suffix conditions is

$$
\Pr[\mathrm{false\ report}] \ \le\
\min\left(1,\ B(Q)+\frac{dQ}{q}+2^{-702}\right),
\qquad d=232\ \text{or}\ 116 .
$$

It covers strict acceptance by inclusion. It concerns the registered integer relation. The registration and the requested policy are fixed. A claim about another statement or a different network is outside the event. The real-valued Lean argument [F6610–F6612](../Akita/Q4ProjectWork.lean) takes the unnormalized inequality of the extraction argument as input. The Lean code does not formalize the original extraction theorem.

For the [linear work comparison](I0607-work-factor.md) the sufficient bounds on $B(Q)$, in units of $Q/q$, are the following. Apply them at all positive budgets through the indicated target, or restrict the conclusion to the budgets for which both the hypothesis and the experiment are valid. For larger budgets the probability bound by one suffices.

| Lane | 100 bits | 120 bits | 121 bits |
| --- | ---: | ---: | ---: |
| Single | 268435223 | 23 | |
| Paired | 268435339 | 139 | 11 |

[F6613–F6616](../Akita/Q4Threshold.lean) prove the comparison. The statistical linear terms alone correspond to 120.142019 and 121.142019 bits. At $Q=2^{64}$ their residual exponents are 56.142019 and 57.142019. The additive tail is below half a field unit. Even at that one budget a nonzero computational or setup term must still be included.

Definition 9.2 separates extraction admissibility from S1–S3. This proof uses the extractor and (160) at the stated costs. It does not promote the planner's security label or its query profile to an advantage bound. A numerical computational level requires quantitative upper bounds on the original terms at those costs. For digested keys one must additionally satisfy the hypotheses of Lemma 10.47, add (212) and use its accounting for verifier queries. Neither this comparison nor a curve in ideal query units by itself establishes a running-time level for a physical hash construction.
