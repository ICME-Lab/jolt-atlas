---
id: I0808
from: [I0001, I0603, I0605, I0606, I0607, I0778, I0787, I0802, I0803, I0807, F6389, F6426, F6507, F6550, F6551, F6563, F6564, E05711, E05726, E05727]
keywords: [Akita, checkpoint extraction, model registration, binding, two commitments, suffix, root row, probability loss, composite protocol]
---

# Does the original checkpoint theorem cover a late histogram?

Use [Akita](https://opencryptology.org/2026/1983/text) Definition 10.16 and Theorem 10.17 with Proposition 10.44. Theorem 10.45 assumes all application roots in the first message. Here the trace precedes the first challenge, and the histogram follows the column challenge. The opening suffix begins only after the three values have been reduced to one row.

Derive a two-cut composition theorem. At the first cut the statement and trace are fixed. At the second cut keep them, add the histogram, and carry a truth condition determined before any answer of the second segment. Include every public guard. For each certificate use only the source data that its segment needs. Show how agreement follows in the sense of item (vi), how a failed test propagates through plain stages in the sense of item (vii), and how a true report follows on the final certificate. Identify the exact use of registration. The public model is an application commitment, distinct from the setup reference in (162).

Keep the finite deterministic part machine checked. State separately the application replay rules, the interface to the paper, the address charge and expected extractor cost, the resource convention for security bits, and any obligations for a particular mathematical schedule. Leave byte fidelity outside this question. Do not infer an unconditional computational security level from a field error.

## Two-checkpoint lemma

Work in the classical random-oracle experiment of [Akita, Definition 10.15](https://opencryptology.org/2026/1983/text). Fix an extraction-admissible opening suffix as in Proposition 10.44. The full mathematical prefix uses injective typed message keys, independent of setup generation. A key contains the stage and the entire ordered message prefix including the statement, domain and nonces. Earlier replies are reconstructed from the oracle. The answer at an ordinary stage contains every fresh component of its challenge, including its work predicate when present. A fresh uniform field element means a draw in the field itself. A filtered sampler with other behavior needs its own transfer. Use the paper's indexed addresses for the suffix.

Fix a valid request, an honestly registered integer network and its policy before the run. Allow an arbitrary lead after fixing these inputs. An incorrect inspection means any difference from F6388, including a wrong prediction after the first mismatch or a wrong stopping bit. False strict acceptance is a subset. The two roles of the challenges are separated in [F6587](../Akita/Q4RootRow.lean) and [F6589–F6591](../Akita/Q4Instantiate.lean). The last application challenge reduces the three scalar evaluations in histogram, trace and physical-model order to one row by weights $1,z,z^2$. Each vector is its full evaluation grid including any unused cells. The three points, scalar claims and all their generating messages precede $z$. Use equation (202) with this public right side. With another public ordering, permute the claims and sources together.

Suppose public checks and that row give the mathematical replay of F6590 or F6591 for every matching source triple. This means the expressions at fixed candidate and prefix have the specified local equations, addressing, public evaluator and signed payment identity. The replay is defined below. A statement about physical programs must also justify their correspondence. In particular neither a test on a sample transcript nor the honest prover's choice of small numbers discharges an identity required on arbitrary decoded vectors.

Write $T_0$ for the suffix tree size with no batching checkpoint and $e_0$ for its stage sum (206). Let $q$ be the application field size. Write $c$ for the sum of application prices divided by $q$, and $d$ for the largest application price divided by $q$. The corresponding maximum for a single suffix address in (159) is $d_0$. For one lane the following terms bound the probability of accepting a false report.

1. The setup distance $\Delta_{\rm setup}$, charged once.
2. The expected weight of the distinct addresses visited in Definition 10.15, at most $e_0+c+Q\max(d_0,d)$. Here $Q$ counts the prover's queries. If the budget already includes all verifier visits, simply multiply the total budget by the maximum address weight.
3. The sum of the original paper's computational comparison advantages in the scheduled inventory. Use the expected run bound $4(Q+2)T_0$ and charge all attached work including the reference comparison and the application checks. For strict time limits use Lemma 10.20(ii) with its truncation term. These are parameters of the bound.
4. For the original mode only, the probability of an extracted witness on a false report with matching model and unstable trace. A stronger independent proof excluding this event would remove it. The revised mode has no such term.

If digests are used under Lemma 10.47, add (212) once with its stated query accounting. A mutable chain or a stateful transcript cannot be silently treated as an injective message key. This lemma concerns the mathematical protocol with full keys.

### Proof

Use the suffix of Proposition 10.44 without altering its inputs, extraction stages or sampling. Retain the whole prefix with the suffix certificate. Each certificate at its entrance passes every determined check and supplies the scalar row at the decoded sources. Project this certificate to [Cert](../Akita/Q4DoubleCut.lean) for the analysis. Keep the original certificate itself in the extraction sets.

Place $H_1$ at the guarded range draw, after the lead and the trace commitment. Place $H_2$ at the guarded lookup pole, after the histogram commitment. All other application stages, including $z$, are plain. The second candidate contains the decoded model, trace and histogram. The first contains the decoded model and trace. The candidate spaces include arbitrary field-valued arrays of the specified shapes. If two certificates with the same input give different candidates, at least one source projection differs by F6576. Compare such a component using Corollary 10.25. At $H_1$ there is no comparison of later histograms and no equality requirement for any opening point. F6579 and F6584 construct the two maps. Their outputs belong to the same binding relation as the suffix. This proves item (vi) of Definition 10.16 without selecting a global representative.

For each checkpoint, set its test true on a model differing from the registration. Also set both tests true on an unstable original-mode trace. Otherwise the first test is F6388 for the lead. The second is the condition in [Good](../Akita/Q4FirstCut.lean) or [Middle](../Akita/Q4Conditional.lean) at its starting prefix. In particular the second test ignores the extracted histogram. Filter the suffix certificates by the second test, then the first. The surviving first-stage state witnesses the algebraic source openings and the conditional public report, as in F6582. No histogram appears in the initial witness relation.

Fix an arbitrary candidate. At a regular stage declare bad precisely those replies that satisfy the local downstream test with false upstream assertion. This is a direct predicate on the current prefix, candidate and reply. On an inactive stage take the empty set. Use an empty test on malformed prefixes that admit no certificate. A failed work predicate always rejects and need not be charged. The defect bit is failure of the checkpoint's initial test and absence of any bad reply so far in this segment. F6568–F6572 show that this depends only on the current input, starts true on failed tests and persists outside the bad set regardless of the next message. F6565 is a proof rule for recovering local prices. Deciding the predicate requires only evaluation of the two sides of the implication. No enumeration of replies or search for an accepting continuation occurs.

On a suffix certificate, F6563 or F6574 makes the second defect false at the end. On a certificate surviving that test, F6550 or F6573 and F6389 make the first defect false at the end. F6580–F6583 and F6589–F6591 compose these facts. All predicates can scan the explicit vectors, expand the fixed arithmetic, sort finite key lists or retain counts per key, and evaluate polynomials of polynomial size. In the revised inactive case use the short-circuit convention below. Thus none of the required maps needs to decide whether an arbitrary oracle continuation exists.

Each new checkpoint multiplies the tree size by two. Theorem 10.17 applies once to this structure, using the sampling condition from the paper for the unchanged extraction stages. Use its sharper (160). The setup replacement and subsequent accounting follow the proof of Theorem 10.45 with this larger tree. Hashes for setup and challenges have disjoint domains. Recompute honest registration from the public model under the sampled setup. Registration is allowed to depend on setup through this deterministic computation. The theorem averages over setup, so this argument gives no per-key conditioning on a favorable sampled registration.

Finally examine the extracted witness. If the model differs, compare the certified state with the reference as proved below. If it agrees, F6585 leaves a possible unstable trace only in the original mode. F6586 applies to strict acceptance in revised mode. The binding output of this final comparison and all earlier binding outputs use one combined algorithm in Lemma 10.20. There is no union over extractor reruns and no second copy of its setup term.

### Registered model lemma

The paper explicitly treats a canonical reference for a registered setup vector in (162)–(163). The application weight table is external. Here is the extra justification on the coefficient route.

Use the same commitment shape, setup views, digit convention and ordered evaluation grid to recompute the honest source decommitment of the registered model. The public edits are applied later to the logical model, outside the committed array. By construction the decommitment satisfies Definition 10.21. Use the identity factor on each block. Its norm is one, within the challenge-difference bound for a nontrivial accepted family. The coefficient condition of Definition 10.22(i) follows from signed 16-bit input and (78) with radix eight, depth nine and certified width at least eight. Canonical base-eight digits are included in the certified alphabet. The binary source paths already have the required alphabet. [F6592–F6594](../Akita/Q4Anchor.lean) prove the containment and use it at the final witness. They do not grant these input bounds to arbitrary extracted vectors.

To apply the comparison, retain exactly the source clauses of Definition 10.22. In the proof of Corollary 10.25 the source-path step uses only the common commitment, shape and certified source alphabets. Its remaining comparison uses only the two source equations and their certified factors. Both steps therefore apply to this registered state with the same bounds as two occurrences at the model position. Equivalently add the identity reference there. Its ranges are contained in that occurrence's existing coefficient profile, so the class maximum in (166) and the source alphabet diameter in (167) do not increase. No opening payload, claim, shared point or extra setup instance is used. This proves precisely the extra reference comparison needed in F6578. A different coefficient profile must check inclusion again. A Euclidean certificate would require its own inclusion proof.

### Mathematical replay

For each line below, the question is built at the indicated prefix. Its test is the local equality of I0807 with the current response substituted. The goal is the corresponding earlier equality. Projective updates always use their ordered coordinates. The bounds are in units of $1/q$. A verifier can reject an invalid field encoding or packet shape before continuing. A local predicate may use the fixed decoded vectors for analysis, independently of what the verifier knows.

| Question | Inputs already fixed | Charge |
| --- | --- | ---: |
| First work and pole pair | Lead, counts, model, signed trace, virtual words if needed | 128 |
| Word and count paths | Source, poles, top reports, current siblings and each current packet | 871 twice, 438, 626 |
| First tag | Four endpoint differences or just the two word differences | 1 |
| Direction seed | First residual, candidate, public plan | 19 |
| Prefix product and tag | True assigned operands and start, then terminal state and right report | 29 × 2 + 1 |
| Score block | Lead list, true scores, adjusted errors and norms | 3 |
| Score quadratic | Score block and posted cross | 2 |
| Screen product and tag | True operands, then both reports | 22 × 2 + 1 |
| Two mass vectors | Corrected state report, earlier prefix point and mass residuals | 2 |
| Lookup column | Occurrences, key weights and posted cubic | 3 |
| Second work and pole | Histogram and total, earlier column value | 232 |
| Column tag and descent | Posted total and the two expressions before the tag | 1 + 18 × 2 |
| Fraction paths | Source, pole, column endpoint, current pairs, cross when required | 786 three times, 731, 627 |
| Lookup tag | Prior and seven residuals | 1 |
| Head block and quadratic | History charges and errors, then middle and outer reports | 2 + 2 |
| Head product and tag | Two true operands, then terminal pair | 28 × 2 + 1 |
| Matrix | Assigned data, each sum packet, projection before its tag, final report before its tag | 9 × 3 + 10 × 2 + 1 + 21 × 2 + 1 |
| Direction rows | Prior and 24 tables, then each cubic message, then 32 claims | 18 + 17 × 3 + 1 |
| Revised probe only | Old signed expression, two count endpoints and 33 reconstruction arrays | 15 |
| Signed sum | Physical coefficients and raw trace before the first round | 30 × 2 |
| Upper coordinates | Two low vectors at the submitted points | 8 |
| Batch | Three scalar evaluations, all points and target coefficients | 2 |

For an ordinary sumcheck use F6512 at the current restriction only. A fixed deferred scalar shifts the claim with the product of coordinates as in F6514. For each weighted layer use its inherited siblings and posted curvature on the first question, then the homogeneous data of F6517 on the remaining questions. A product leaf has one final projection. Each count walk starts with a five-coordinate split. A fraction walk starts with its scalar projection at the root. On its last layer the two cross reports precede the degree-two shift. These observations specify the chronological meaning of the inductive constructors in F6513, F6517, F6521 and F6526. At no stage do the future children used to prove the local implication enter its own test. Use the same order when checking a transcript on a different fixed candidate. Complete block answers are uniform. Groupings with additional independent unused components preserve the prices by F6566.

On original-mode unstable traces both goals are vacuous. On revised traces first compute the count condition and stability from the early decoded source. When both hold, every selected slot at one key has the same label, so a scan in fixed order suffices. When the count condition fails, the receipt checks only the counts and the failure of exact counts is already known. The two count paths suffice. When counts are good and the trace is unstable, the reconstruction condition cannot hold by F6332, so the first segment may use empty tests. In either inactive case only the independent probe and the signed, high and batch checks are needed in the second segment. F6575 permits any old linear expression on that branch. There is no reliance on a potentially inefficient arbitrary choice of a label.

The resulting application sums with all nine paths are 7346 and 7361 including the batch question. The maximum is 232. The bound uses the stage-by-stage prices. Replacing them by first-dispute maxima on a single interactive tape would not justify the same oracle accounting.

### Proof scope

The comparison instruction of Corollary 10.25, the sampling and extraction theorem, Proposition 10.44 and the setup and computational reductions are paper results. The extension to registration and the instantiation of the ordered replay are mathematical arguments with the machine-checked interfaces above. In particular [Old and New](../Akita/Q4Instantiate.lean) specify the algebraic replay assumptions, including the public signed payment rule. The Lean code proves the consequences for all replays satisfying them. It does not implement a cryptographic extractor or check any binary encoding. Deriving this rule for a concrete family of virtual charges and instantiating the suffix error terms are separate obligations.
