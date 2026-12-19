---
id: I0812
from: [I0001, I0607, I0808, I0809, I0811, F6605, F6606, F6607, F6610, F6611, F6612, F6614, F6709, F6710, E05765, E05768]
keywords: [setup transfer, public seed, exact modular reduction, conditional tape, null statement, full prefix, address sum, time-success ratio]
---

# Can the statistical setup charge be avoided at short sampling widths?

Assume that one flat prefix of independent fixed-width words reduced modulo the prime defines the matrices. Keep the setup pages visible in the experiment of [Akita, Section 10](https://opencryptology.org/2026/1983/text). Its additive distance term can dominate the linear work curve of I0809 at low query budgets.

Test a modified reduction under a uniform prefix. Draw an independent integer for each coefficient and use the pair as a quotient and remainder. Admit the whole run only when every raw word fits the intended width. The discarded part gives the null statement with no visited challenge key. For admitted tapes derive the exact change of denominator including the actual address charges. Bound the overhead on the comparison term and on expected work. Check the result on both projected lanes of a paired challenge history.

## Admission lemma

Use $p=2^{64}-59$, $q=p^2$, $N\le 2^{23}$ and a fixed width $w\ge128$. One public flat prefix is formed by reducing $N$ independent uniform integers in $[0,M)$ modulo $p$, with $M=2^w$. This specifies the joint law of the public setup and those word outputs of the setup oracle. Other setup outputs are independent, or exactly the deterministic repeated reads and page projections of that same prefix. Keep setup and challenge domains disjoint. The proof averages over the initial seed and setup. It does not apply when a fixed externally selected seed is conditioned to have some property.

Let $k=\lfloor M/p\rfloor+1$ and $C=(pk/M)^N$. In the reduction sample the flat vector uniformly in the base field, as required by Lemma 10.20. Sample $N$ independent uniform indices in $[0,k)$. These are private auxiliary coins of the reduction. Before any challenge query reconstruct the word with residue $r$ and index $j$ as $r+pj$. Reject to the disjoint null statement of I0809 if even one word reaches $M$. Otherwise use those words for the complete setup oracle, including queries returning raw bits and all overlaps of its views. Recompute the registered public model using that setup. Setup queries outside the prefix retain their original conditional distribution. Keep all auxiliary coins and outputs fixed on reruns. A full preimage is explicit in [F6716–F6719](../Akita/Q4Admission.lean). On admission both the public setup *and the real word tape* have exactly the intended joint law. The admission probability is $1/C$.

Use this trial once, with no retries on rejection. On a rejected trial no statement in the application domain is attempted. Only the zero-fee null branch is visited. On an admitted trial apply also the short-history rule of I0809. Keep the full prover and auxiliary input experiment on each admitted tape, including visits to orphan prefixes. Let $F$ be the real event of false acceptance and $S$ the discarded short event. Define $W$ as the sum of the actual address charges in field units in this latter simulation on a real tape. This includes the modified verifier's completion. The corresponding event on uniform setups has probability $\Pr[F\setminus S]/C$. The expected sum of address charges is $\mathbb E[W]/C$, without any independence hypothesis between $W$ and $F$.

Apply [Akita, Theorem 10.17 and Lemma 10.20](https://opencryptology.org/2026/1983/text) to this single modified experiment. For a projection, let $A$ be the sum of the comparison advantages at the resulting costs, plus any separately needed terms of this uniform-setup experiment. Keep the original dictionary event in $A$ if using original equations. For the recoded equations and full keys, only the paper's computational terms are needed. Multiplying the bound by $C$ gives

$$
\Pr[F\setminus S]\le\mathbb E[W]/q+C A .
$$

The uniform-setup comparison algorithm can simulate the auxiliary indices without access to a second uniform prefix. It runs the original prover only on admission and makes the null submission otherwise. An index takes fewer than two draws of $\lceil\log_2 k\rceil$ bits in expectation by binary rejection. Counting this sampling, the one-time admission scan and all retained pages in the cost of the reduction suffices. The expected prover-run bound stays $(Q+2)K$. There is no rejection loop over entire setups. As with the original lemma, a strict-time claim requires the corresponding truncation term. One can define the auxiliary setup arbitrarily on a rejected trial, since the sole submission in that case always rejects. The comparison inventory on the valid domain is unchanged.

[F6720–F6723](../Akita/Q4Overhead.lean) use $pk/M\le 1+2^{-64}$ and $(1+t)^N(1-Nt)\le1$ to give $C\le1+2^{-40}$. [F6724–F6727](../Akita/Q4Measure.lean) prove the exact cancellation and averaging in the finite experiment. For fixed bounded runs the relevant decision trees are finite. The extractor's independent randomness is averaged into the error and comparison terms. One can also condition on other independent coins throughout and integrate the same inequalities.

### Result

For the recoded equations, full keys and this setup law, combine with [I0809](I0809-projected-work.md) and [I0811](I0811-profile.md). A single projection has $d=232$. A common-report pair has $d=116$ with $A$ the average of the two projected comparison bounds. A random choice of projection before extraction realizes this average. The common setup incurs only one transfer.

$$
\Pr[F]\le\min\{1,\ dQ/q + 2^{-702} + (1+2^{-40}) A\}.
$$

Here $Q$ is the original prover's query budget and the final verifier is charged by the proof. For the separate candidate with a uniformly sampled field setup, take $C=1$. These bounds replace the additive setup charge of I0809 under the stated law. They do not include both charges. Independently hashed entries, when used, require the conditions and term of Lemma 10.47. A different output distribution or domain convention needs a separate argument.

[F6728–F6731](../Akita/Q4Budget.lean) keep all the whole-unit sufficient allowances of I0809, now on $A$ before multiplying it by the factor. They hold simultaneously as implications at every positive query budget. The factor is an upper bound on the change of measure. It gives no estimate of the original computational advantages.
