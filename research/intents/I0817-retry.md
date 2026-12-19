---
id: I0817
from: [I0001, I0605, I0606, I0778, I0804, I0807, I0808, I0810, I0813, I0815, I0816, F5891, F6450, F6507, F6568, F6579, F6688, F6734, F6784, F6803, E05797, E05798]
keywords: [Akita, direct checkpoint, original path, local loss, matched retry, reference distribution, adaptive history, comparison]
---

# Can the extractor retain the actual clean history?

In the checkpoint argument of [Akita Appendix E.2](https://opencryptology.org/2026/1983/text), can we charge just the paths on which a local implication fails and retain the original certificate including all later data? The motivation is the unbounded original-dictionary residual of I0813. Earlier I0804 localized the outstanding issue for an ideal interactive tape. A statement about the actual path, even with different candidates on other paths, would allow a finer deduction in the extraction experiment. Preserve the original comparison maps and expected rerun bound.

## Direct checkpoint lemma

Consider a finite classical table with fixed auxiliary information. A suffix extractor returning ordinary certificates or comparison witnesses has the original-success and original-path invariants of Appendix E.2. Thus success implies acceptance of the original run, and the ordinary certificate contains the original application transcript through its final question. A checkpoint has a public input, an associated candidate function on ordinary certificates and a map producing a comparison on two different candidates with common input. The selected checkpoint key must identify the input when all answers outside its subtree are fixed. Each addressed question in this segment belongs to exactly one checkpoint subtree.

Let an ordinary certificate be marked by an arbitrary predicate. Require only the following inclusion. Each marked ordinary output has at least one visited question of this segment in the selected subtree whose response belongs to a bad set for that candidate. For every fixed candidate, changing only the response to that question must preserve the visit bit and the bad set. It must also preserve the owner key and its exterior for this question, even when selection changes. Each such set has probability at most its original question price. The predicate marking a certificate itself may depend on everything.

Then there is a retry algorithm that

* preserves total success, replacing some ordinary results by comparisons,
* keeps the exact original certificate on every ordinary return,
* bounds the probability of a marked ordinary return by the expected sum of the prices of the distinct visited addresses of the segment, and
* satisfies the original checkpoint invocation recurrence.

The maps identifying the selected key, computing candidates and returning comparisons have to be efficient. The algorithm has no need to evaluate the mark or bad sets. In particular a mark need not be determined at the start of the segment. This is an extension of the checkpoint argument using the same subtree experiment. It does not require a new property of the commitment.

### Algorithm

Run the child once. Forward its failures and comparisons unchanged. On ordinary success with key $i$ and candidate $w$, hold fixed the exterior $c$ of the subtree of $i$. Draw a new independent uniform subtree and fresh child coins on each attempt. Use the first successful continuation selecting $i$. As in Appendix E.2, a run not selecting $i$ or with a rejecting original verifier need not execute further extraction. Forward a comparison from that continuation if obtained. On a different ordinary candidate apply the comparison map to the two certificates. On agreement return the first, original certificate. Always retry on an ordinary output, without knowing the truth of an inference claim.

For fixed $(i,c)$, write $P$ for the conditional probability of success selecting $i$, and $q_w$ for the conditional probability of ordinary success selecting $i$ with candidate $w$. The draw of the subtree within this experiment includes the prover's original visits and the verifier's completion. Define

$$
    r_w=q_w/P \quad(P>0),\qquad r_w=0 \quad(P=0).
$$

The index $i$ includes all the fixed prior messages needed by the stage. Conditional on the first execution a positive-probability triggering outcome implies $P>0$, by its positive mass on the original table in this finite subtree space. The stopping probability is $\sum_{j\ge0}(1-P)^jP=1$. The probability of retaining a particular original ordinary output is its original probability times $r_w$. This includes the case that the child is itself a modified extractor. [F6828–F6834](../Akita/Q4RetryLaw.lean) and [the table construction](../Akita/Q4Reference.lean) prove the normalization, first-match sum, positive support and pointwise domination on ordinary outputs. A child can use unbounded internal trials. Only its conditional probabilities of returning each original ordinary record and aggregate success are used.

### Proof of the visit estimate

Fix an address $a$ and a table $J$. Its owner is the bucket $(i_a,c_a)$ formed by its checkpoint ancestor and the exterior of that subtree. Write $V_a$ for the bit that this address is visited and $B_a(w)$ for its bad set. Give this visit the score

$$
    V_a\sum_w r_w(i_a,c_a)\,1\{J(a)\in B_a(w)\}.
$$

For each marked ordinary child output with positive probability, its survival factor $r_w$ occurs in at least one score by the covering condition. The sum of the original ordinary probabilities is at most one. So the sum of scores dominates the retained marked probability on this table, averaging only over extraction coins. It is crucial here to retain the original certificate.

Fix all entries except $J(a)$. The visit, reference distribution and bad sets of this address remain fixed. Average the score over its independent fresh answer. Since $\sum_w r_w\le 1$, its expected value is at most the original price times $V_a$. Average again over the table and sum over addresses. [F6835–F6837](../Akita/Q4VisitLaw.lean) and [F6838–F6840](../Akita/Q4DirectCharge.lean) prove these steps. This proof permits an analytical bad set at any address to depend on the complete exterior of that address, provided it remains fixed under its answer replacement. There is no condition on the order of abandoned queries.

Equivalently in the notation of the paper, bound the marked mass $f(w)$ for every fixed candidate by the visited prices in the subtree. In the sum of $f(w)q_w/P$ use $\sum_w q_w/P\le 1$. This exchanges the roles of the two factors in the last estimate. The address proof avoids any need to divide by the prior probability of selecting the key on the outer experiment.

### Work and composition

The probability of triggering retries at $(i,c)$ is at most $P$. For one independent attempt with nonnegative expected charge $C$, its expected contribution at attempt $j+1$, weighted by the trigger mass $x$, is $x(1-P)^j C$. The continuation need not cost the same on successes and failures. The sum is at most $C$ for $x\le P$ by F6831. As in Appendix E.2 split the charge into the first original run of an attempt and the remaining child invocations made only upon matching the original key. The first part costs at most the support sum of [F6799](../Akita/Q4Owner.lean) averaged over exteriors. For the second, the condition of matching includes the original key and the acceptance bit. On summing over $i$, each table contributes to only one key, hence at most one further copy of the expected child cost. This gives $2C_{\rm child}+W+1$ including the original child and the support bound of I0815. All other operations enter the cost of the comparison algorithm. No analytical postprocessing below is part of that algorithm.

Apply this extension to the mathematical application of I0813. First use the paper's suffix extractor with the application prefix retained, allowing arbitrary preceding messages. The suffix proof in Appendix E is a backward induction starting at the original transcript. Restrict it to the suffix, stopping before the application. Equivalently, freeze all application tables as auxiliary data, include their full history in the suffix statement, and apply the suffix induction only to the remaining domains. The algorithm reuses those frozen answers during this child call. The original table invariant supplies each ordinary output with the actual accepting prefix and its valid triple of sources giving the single row. This is exactly the certificate interface in I0808. Use the always-retry rule for the late histogram and then for the early trace. The two comparison maps of F6579 act on the full triple and original pair respectively, even when the later data differ in the second retry. Both retain the root certificate, so the observation of its original prefix remains valid. The suffix induction and this extension together use [F6803](../Akita/Q4Invocations.lean).

[F6841–F6843](../Akita/Q4KeepPath.lean) add the two marked-path probabilities to the suffix miss. The marks in the basic application are precisely the presence of any bad test on the segment path. These tests depend only on the segment candidate and the original prefix by F6568. Every test is visited by verification on an accepted path. Its owner is the selected subtree and its bad set has the required price by F1, F2 and the local proofs. Visits of the null branch are billed as in I0815. Every relevant coefficient of a decoded certificate is finite. Ordinary records may be indexed by these arrays and finite transcripts, including the comparison data of I0808. One can integrate away all extraction coins and any unused witness decorations. If multiple setup seeds share the outer tape, tag the record and bucket spaces by the seed and auxiliary data before taking the finite sums.

### Output

The actual comparison algorithm forwards comparisons and compares the registered model on every ordinary certificate. In the probability proof, map a dirty surviving ordinary output to a miss. A clean one supplies F6582 by the local rules. [F6844–F6847](../Akita/Q4CleanOutput.lean) prove that the analyzed comparisons are a subset of the actual ones. [F6848–F6850](../Akita/Q4Clean.lean) transport this output to I0813. Its input identifies the probabilities and bill of this experiment, the original suffix miss inequality and the computational comparison bound. In particular the projected miss on an accepted tape equals the original suffix miss plus the marked ordinary mass after both retries. The latter is bounded by F6842. The projected exception has exactly the mass of a clean ordinary original-mode output with matching model, unstable trace and false report. The other mode gives zero as before.

This proof retains the quantitative conclusions of I0815 with the new comparison algorithm's costs and this narrower specification of the residual. The two algorithms may have different distributions. Pointwise containment is claimed for the analysis projection on the new algorithm only. Neither algorithm supplies a numerical bound on the original comparison probabilities.
