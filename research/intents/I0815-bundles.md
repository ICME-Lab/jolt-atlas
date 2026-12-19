---
id: I0815
from: [I0001, I0603, I0605, I0607, I0787, I0809, I0811, I0813, I0814, F4064, F5891, F6596, F6607, F6745, F6774, O0419, E05741, E05786, E05787]
keywords: [indexed folding, vector queries, first visit, work predicate, oracle bundles, checkpoint extraction, scalar support, expected reruns]
---

# What if one oracle call yields the entire fold vector?

The indexed bound of (160) charges every coordinate of the vector. The largest level uses 1152 live blocks. Study a mathematical schedule with one separate uniform word at the same nonce key, whose low bits must be zero independently of the entire product of indexed streams. Allow an author to see the word and every stream in one call. Also cover partial calls, out-of-order reads, abandoned attempts, descendant queries without parent calls and repeated requests. Count all first probes even when no usable response follows.

Can an auxiliary simulation which forwards no coordinates at failed words keep both the statistical rate and the number of expected prover invocations from I0813? Separate the latter number from the work of a single invocation. The sampling law remains the exact conditional law of the individual indexed streams. Neither the verifier nor the extractor is allowed to assume a random probability of meeting a response bound.

## Result

Yes, under the following independent product law in the classical random-oracle model. The security levels [F6796 and F6797](../Akita/Q4Sized.lean) and the complete bounds of [I0813](I0813-report.md) and [I0814](I0814-digests.md) use the new author query budget $W$. One call may now obtain a whole fold response to a fixed nonce, including its work word and all coordinate streams. The comparison bound $A$ must refer to the algorithm with this new invocation cost. The expected number of invocations per projection is at most

$$
  K(W+2)-(W+1),\qquad K=8626396803268608.
$$

The calculation below also removes the extra invocation multiplier from the internal verifier query allowance of I0814 when the expansion and the final verifier have the single-path property below. The digest transfer itself still includes those verifier calls.

## Simulation

Use the exact fold streams of [I0811](I0811-profile.md) with the ordered vector of live coordinates fixed per nonce key. Every probe of the work word or any component counts toward this key's first exposure. Demand independence at each new key, including of the complete vector from the work word. All input needed to identify the vector, including the full message prefix and nonce, precedes that exposure. Bind the nonces in all descendant addresses. Use the guard widths of the fold rows in [O0419](../observations/O0419-joint-channel.md) as explicit mathematical parameters. Pair them with the mathematical live block counts of F6596.

| Level | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Width | 1152 | 298 | 68 | 30 | 13 | 16 | 11 | 7 |
| Bits | 11 | 8 | 7 | 5 | 3 | 4 | 4 | 3 |

As in I0809 use an expanded verifier which needs only the ordinary guards and the original indexed streams. The new prover runs the author and checks all additional fold guards on the submitted packet. Use an independent auxiliary table of words and one of complete alternate stream vectors. Keep both fixed on reruns. On the first probe of a key expose its word internally even if the caller only wants a coordinate. If the work bits are nonzero use the alternate vector. Otherwise, for an opened address use the indexed product oracle of [Akita, Lemma 10.2 and Theorem 10.17](https://opencryptology.org/2026/1983/text). Do not forward any component of a failed attempt. The two branches have the same conditional law for the streams. Repeated calls always use the same choice. A successful verification never uses a failed fold attempt. A failed check yields the zero-fee null submission of I0809. A different predicate on the response itself receives no discount.

For a digested transcript, take the work words on the compressed keys. On first use the resolution rule of I0814 comes before forwarding. An unresolved key uses the ordinary auxiliary simulation of its entire response. On a successful verification away from the digest event all the relevant keys have resolved to their final expansion from the first call. There is a single resolution question per whole vector since every coordinate uses the same key with just its index appended. No index contains any digest. In particular the $F$ for the digest transfer counts one such question per author call even if many indexed entries are later read. Include both domains of a pair in the same coupling. The ordinary low pairs in F6768 are independent of the fold words. The proof for short histories and the change of setup measure are unaltered.

## Expected addresses

For a key $i$ let $L_i$ be its width and $g_i$ its bit count. Keep every coordinate price at its original ceiling $1/q$ with $q=(2^{64}-59)^2$. Fix all other random tables and all author coins. The event that the author queries any component at this key is unchanged under replacing the word there. An induction up to the first visit works even when the author can issue queries to a descendant independently. Therefore the expected total number of forwarded author coordinates is at most

$$
 \sum_i L_i 2^{-g_i}\Pr[i\text{ probed}]
 \le \frac{13}{8}\,\mathbb E[\#\text{distinct probed fold keys}].
$$

The argument does not condition on the number of probes made, the final transcript or a selection made by the author. [F6781–F6783](../Akita/Q4Bundle.lean), [F6784–F6786](../Akita/Q4Issued.lean) and [F6787–F6788](../Akita/Q4GateMean.lean) prove this with exchange of one finite word. The maximum comes from the width 13 level. The first level gives only $9/16$.

Count on top of this the ordinary author addresses. Only those addresses include the 391 guard types used to pay for the final path. On a long run at least 41 such visits already subsidize the entire path including all its indexed queries. On a short run the modified prover omits both the internal verification and the real submission. The resulting unconditioned expected address total in units of $1/q$ is bounded by 232 times the expected ordinary author count plus $13/8$ times the expected number of distinct fold probes. [F6789–F6792](../Akita/Q4BlocksPaid.lean) permit arbitrary overlapping sets of sent coordinates subject to the stated covers. [F6793–F6795](../Akita/Q4Bundled.lean) retain the total through reweighting and projection. This proves the statistical part without asserting a lower individual cost for an indexed address in (159).

## Expected invocations

A direct substitution for the query cap in the general extractor running time would count up to 1152 calls per probe. Use instead the support counts in [Akita, Appendix E.1 (283) and Appendix E.2](https://opencryptology.org/2026/1983/text). Here is the additional deduction. In a projection fix all auxiliary tables, the selected prover tape and the full challenge table $J$. Include the actual queries made by internal verification and the final uncompressed verification. Demand the following behavior, which the simulator above can implement.

* An author query can read any subset of entries of one stage key. It cannot read several distinct message prefixes. Repeated logical entries can be cached. Expansion uses only the digest tables for identifying predecessors. It never needs to query challenges on other prefixes to classify an author call.
* In the selected domain the internal verifier follows a prefix of one path. Check all required digest preimages and earlier messages before forwarding each verification key. On a mismatch or a coupling stop it can stop immediately. On a successful expanded submission the final verifier uses the same keys. On the disjoint null branch no real key is added. This gives at most one additional key at any stage or one additional ancestor at any checkpoint. For a pair, the other domain of a projection is auxiliary.
* The complete accepting path queries every required coordinate even if its value was already in the cache. The first such read, not later rereads, matters in the support argument. Dummy branches have no successful continuation.

For a checkpoint $l$ put each queried descendant key in the region of its stage-$l$ ancestor, including that key itself. Ignore earlier stages. An index with positive support in Claim 2 has an alternative table differing only inside the corresponding subtree on which the original execution accepts and selects this index. By the extractor's original-index invariant and the verifier's reads, the alternative touches this subtree. The original run on $J$ must also touch it. Otherwise queries and responses would be identical by induction, including the verification phase. The number of such regions is at most $W+1$, since each of the $W$ author calls can contribute only one region and the entire final path contributes at most one. This counts queried descendants even for an unqueried ancestor.

For an indexed stage fix one coordinate $u$. Apply the same argument to changing the single cell $(i,u)$ of a key $i$ in (283). The selected output would force a visit to this cell. The number of possible indices is at most the number of stage keys touched, again at most $W+1$. This holds separately for each $u$. Each such support occurs once in the additive part of the flat recurrence. The reference child and the one child per live coordinate are already counted in its multiplier. This argument applies for each fixed auxiliary tape. It needs no assumption on the number of probes made by a resampled execution that keeps a particular index.

[F6798–F6800](../Akita/Q4Owner.lean) verify the support argument, with the mapping of author calls and the one extra path as input. Consequently at a stage of arity $b$, a suffix expected invocation count $C$ becomes at most $b C+(b-1)(W+1)$ by the same scalar and checkpoint games of Appendix E. Plain stages leave it alone. [F6801–F6803](../Akita/Q4Invocations.lean) shift by $W+1$ and telescope from terminal cost one. No invocation saving is assumed for any additional test made by the author. Charge the cost of a complete vector, auxiliary tables, internal verification, registration, sampling and all extraction work within the time bound at which the comparison advantages are used.

This is a theorem for the specified stochastic protocol. It gives no automatic transfer from a concrete stateful hash, observed planner widths alone or a submission omitting any required guard. In particular a new challenge law would require the independence and first-visit arguments again.
