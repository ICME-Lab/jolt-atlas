---
id: I0814
from: [I0001, I0605, I0606, I0607, I0778, I0787, I0808, I0809, I0812, I0813, O0418, O0419, F6605, F6607, F6740, F6750, F6751, E05777, E05778]
keywords: [Fiat-Shamir, nested digest, pending preimage, adaptive query, checkpoint, verifier completion, prover work, transcript binding]
---

# Can nested transcript entries keep the full-key work thresholds?

[Akita, Lemma 10.47](https://opencryptology.org/2026/1983/text) allows a digest in place of a scheduled message and charges every position in (212). For a large seal with many leaf digests this can be conservative. Study a deterministic partial expansion which selects just one missing preimage per unresolved challenge address, including at an internal node. Charge only the first opening of that preimage or a repeated output on a different input. Include positions in the final verification. Show when it suffices to account for the actual address fee of one completion in I0813 even if expansion needs a verifier pass.

The question concerns independent typed random oracles with a fixed expansion grammar. It does not posit random-oracle behavior of a concrete sponge or keyed primitive.

## Typed transfer

Use injective encodings. Parse a valid challenge key using its domain, lane, stage and coordinate. The full and compressed keys have the same fixed structural template at this address type. A raw entry retains its value. A pair retains both entries in order. A sealed entry holds the digest of the direct compressed input of that node. These rules apply recursively to arbitrary finite templates. Types separate digest domains, including the direct input template. Different address types stay different on expansion. The number of nodes in a full expansion and the sizes of their labels must be polynomially bounded. The verifier recovers every full message from the proof and its computations in the original order, checks every corresponding digest, and has the same output relation on expanded messages with matching answers. Malformed inputs have a deterministic convention. If they denote no query of this grammar they cannot become addresses on verification.

Use independent classical random functions for digest types, setup and challenge addresses. For each fresh digest use a uniform answer on an injected set of size at least $M$. Distinct typed values need not have distinct bit strings if their types are disjoint. Let $D$ bound all digest calls through one final verification and $F$ bound all challenge addresses through it, including probes on unfinished histories. Repeated queries count toward these ceilings. They do not supply fresh answers. In the paired experiment include both domains and their checks.

For the same false public event as in I0813, the increase in probability over the expanded simulation is at most

$$
  \varepsilon_{\rm entry} =
  \frac{DF+\binom{D}{2}}{M}.
$$

This replaces the transfer term of (212) in this setting. No extra factor depending on extraction or on the number of digest positions in a single typed key is used.

### Partial expansion

Maintain a reverse table of digest outputs and their direct inputs. Store the output in a marked set. To expand a challenge key, visit the prescribed tree from left to right, recursively replacing each digest by its recorded input. On encountering an absent input, stop and mark that one missing typed digest. Do this even when the missing digest occurs many levels below a known output. A digest query alone need not mark any missing digest in its input.

On a fresh digest call stop the coupling if its answer is already marked. Otherwise insert the direct preimage. Repeated calls to the same digest function on the same input just reuse the recorded output. The stop condition covers conflicting preimages and the first filling of any reserved hole.

* [F6752–F6754](../Akita/Q4Digest.lean) give persistence of a successful expansion and of the first selected missing entry as long as that entry stays missing. Adding other preimages cannot make the key usable. This is why even a key involving 1024 digests need only make one prediction.
* [F6755–F6758](../Akita/Q4Expansion.lean) prove that a successful expansion recompresses to its input using the same tables. It is therefore injective on forwarded queries. If verification recovers all sealed messages, the input expands to precisely the full key on that verification. At an earlier call it either already had that expansion or its first selected hole has since been filled.
* [F6759–F6763](../Akita/Q4Exposure.lean) prove that insertion away from the marked set preserves the table and every old reservation. Repeated digest calls cannot be the first opening of a previously unknown value. Outside the stop event every key used on a verified proof was therefore forwarded with its final expansion on first use.

### Probability and simulation

Forward resolved challenge queries to the full oracle, preserving their stage type and coordinate. Sample unresolved queries from a separate table indexed by their supplied keys. Keep the table on reruns, and use independent tables for junk addresses. Digest outputs are part of the fixed auxiliary environment. This implements the following coupling with the compressed experiment.

Before stopping, an old challenge key gets its previous answer by persistence of the expansion or the reservation. A new resolved challenge key has a new full address by recompression and the type separation. Its response is independent of the history by lazy sampling at that address. A new unresolved key also receives the original answer law. At a fresh digest the outputs still have their unconditional uniform law given the history. If the coupling stops, let the real compressed experiment continue with its own correctly cached answers and fresh randomness wherever required. The full prover can submit the null statement. The event of stopping has the same probability in the common part. In particular the analysis does not condition a challenge law on a later successful expansion. For a logical call supplying both a digest and an independent challenge component, treat the two as product outputs. Any missing input of that call is selected before admitting the digest component. Do not charge the two outputs as one call unless the specified resource model permits it.

For the probability calculation, fix all independent nondigest coins, including the sampled challenge tables and any independent coins needed for the coupling. The remaining execution is an adaptive tree of reservations and fresh digest draws. The history-dependent direct input and answer set at the next fresh draw are determined before that answer. If $u$ entries are marked with $d$ fresh draws and $f$ potential reservations left, use potential $d(u+f)+\binom d2$ in units of $1/M$. A reservation adds at most one entry and uses one of the $f$ calls. A fresh draw hits the set with probability at most $u/M$ and otherwise adds one and decrements $d$. These two recurrences prove the bound starting at $u=0$. [F6764–F6767](../Akita/Q4Prediction.lean) verify this for arbitrary injected uniform alphabets at successive nodes.

### Charging verification

Take as the comparison tape the full simulator with the original compressed prover and the internal verification phase. Define its success for a projection as compressed acceptance on that projection with the correct expansions and no coupling stop through those steps. On any real false accepted tape, either the coupling stops or the full-key simulation has that same false report before the short rule. For a pair run both internal verifications in the same fixed order in both projections, with the other challenge domain paid as auxiliary work. Use the same simulated author and unmodified internal verification for both estimates. This avoids any need to delete or reorder digest calls. Each domain has its own guard history. When studying a projection, the other domain's random table is kept fixed and the two verifiers use disjoint challenge addresses.

Use the modified prover from I0809. Stop to the null statement before internal verification if fewer than 41 distinct cheap full addresses have been forwarded by the author in the chosen domain. Otherwise perform the internal verification. Stop to the null statement on failure, and submit the expanded packet on success. The extra forwarded calls in that domain form a subset of one verifier path even when it stops early. The subsequent full verifier on a successful expansion uses those same addresses. Assign no positive charge to the null verification. [F6772–F6774](../Akita/Q4Forward.lean) show that the actual union of all these addresses costs at most 232 times the distinct full addresses already visited by the author. Charges from another projection use its own experiment. This is the actual-address part of the first inequality in (160).

The short estimate can still use the original 391 required low pairs. On the full tape fix everything except the independent low pairs of eligible guards. The author, including the forwarding simulation, is an adaptive decision tree on these pairs. After it stops, run the internal verifier with every test of these pairs answered by zero. On any successful simulation the actual verifier followed precisely this path since it required every tested pair to be zero. This holds even if the next address depends on previous answers. At least 351 of the predicted distinct required pairs are untouched on a short success. [F6768–F6771](../Akita/Q4Completion.lean) give $2^{-702}$ again. This forecast is only a proof of the estimate. A modified prover stopping on a short history never needs to make the extra queries.

### Resource bound

Set $M=q^2$ for $q=(2^{64}-59)^2$. Both a uniform 256-bit string and two independent uniform extension elements meet the support bound. As one concrete convention, count each author call used to obtain a digest or logical challenge, including failures, within $W$. Include the first request for any component of a logical challenge. Each such call can expose at most one digest and one complete logical challenge. Calls supplying several independent indexed addresses must count those separately. Combining split calls or using a different oracle requires justification.

Allow an extra $V=2^{32}$ calls of each kind for the entire internal verification. This is a loose explicit ceiling for the typed mathematical construction. For example, allocate one chained prefix digest per stage, 1024 stripe digests and their parent per lead, one session digest, and two terminal entries per lane. No application stage of I0808 or suffix stage of I0809 has zero allocated price. Even counting an address per unit, this gives at most 9368 challenge addresses per lane and at most $9368+1025+1+2$ digest calls per lane. Subordinate indexed tapes use the oracle convention of I0811. A verifier uses only the supplied nonce, with no search. This profile easily fits the ceiling including both domains.

Putting $N=W+V$, [F6775–F6780](../Akita/Q4HashCost.lean) and [the composed theorems](../Akita/Q4Compressed.lean) give

$$
\Pr[F_{\rm compressed}]\le
\min\Big\{1,\ dW/q+(1+2^{-40}) A+2^{-702}+
     (N^2+\tbinom N2)/q^2\Big\}.
$$

Here $d$ and the original-mode residual are as in I0813. The cost in $A$ now includes all of the simulator, including verification, expansion, table operations, registration and the attachment to the extractor. The expected invocation allowance is at most $(W+V+2)8626396803268608$ per projection. The digest error is paid only on the original coupling. There is no new good-digest condition on reruns. The full prover is an ordinary prover even on those runs. The extra probability is at most $W/(32q)$ for $1\le W\le 2^{121}$. Thus all sufficient integer slopes of I0813 remain valid for this new $A$ and work convention. For each target the probability bound by one suffices beyond its target budget.

The [Coupled](../Akita/Q4HashCost.lean) interface records equality of the real event probability to its coupled measure, deterministic inclusion away from failure, and the conditional tree law for failure. The random-oracle simulation and construction of that measure are the mathematical argument above. The typed recursive proof, tree bound and application to the conditional work statements are proved in Lean. An untyped iterative channel, a shared permutation, a digest dependent on the challenge component, or a native squeeze of several indexed components does not receive this guarantee by matching output lengths alone.
