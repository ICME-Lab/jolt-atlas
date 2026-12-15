---
id: I0276
from: [I0001, I0149, I0150, I0166, I0239, I0264, I0266, I0274, F0135, F0693, F0732, F0857, F0859, F0865, F0869, F0873, O0111, E02185, E02186, E02236, E02241, E02242, E02244, E02245, E02246, E02247]
keywords: [grouped query attention, read checking, selected keys, KV heads, causal mask, quadratic sumcheck, multilinear extension, deferred linear form]
---

# Can a selected key and the diagonal it replaces share one update?

The [Q10 proof](I0166-selected-keys.md) and the [comparison workload](I0264-causal-maverick.md) use the same causal exchange. Their score and value endpoints need not match. Let T=2^d and g(h) give the physical KV head of query head h. Include the layer in both coordinates. Assume K and V have a common channel projection inside each group, one projection per role. Keep direct linear terms on K,V. Put direct terms on Q and attention output into a pending linear form Z. The remaining per-row expression, with the sign of the last coefficient included in U, is

    Rᵢ Kₚ + Sᵢ Bₚ (Kₚ − Kᵢ) + Wᵢ Vₚ + Uᵢ Cₚ (Vₚ − Vᵢ).

Here i also identifies a query head and p≤i compares their time components. B and C are products of public per-bit factors indexed by key. All four row coefficients must be known before the key reduction. In particular any virtual coefficient that depends on a private read must first be reduced or authenticated.

## Transpose the two ends of an edge

Initialize two arrays with the direct K,V coefficients, adding contributions of all query heads sharing a KV head. At (g(h),p) add (Rᵢ+Sᵢ Bₚ, Wᵢ+Uᵢ Cₚ). At (g(h),i) subtract (Sᵢ Bₚ, Uᵢ Cₚ). A diagonal edge cancels both corrections. The first sumcheck is the sum of the two quadratic products of these arrays with K and V. Send k=K(z), v=V(z) and subtract the publicly computable direct contributions at z, using k and v. Put H=eq(z_head,g(h)) and A(j)=eq(z_time,j). The remaining sum is

    Σᵢ H [(kRᵢ+vWᵢ) A(p) + kSᵢ (AB)(p) + vUᵢ (AC)(p)
            − kSᵢ A(i) B(p) − vUᵢ A(i) C(p)].

In each term multiply the public coefficients, including A(i) where present, before extending them off the Boolean cube. AB denotes the pointwise product on Boolean keys, extended by multiplying the d affine factors with endpoint values (A₀B₀,A₁B₁) for each bit. At a non-Boolean address this differs from multiplying A(p) and B(p). With B=C the five address products reduce to three. The [Q10 coefficients](../../bench/akita-opening-chain/research/qwen-fold/qa_selected.inc) can differ between layers. Sum each layer's expression multiplied by its layer equality. Use the same hidden address evaluations in every summand. Fold the layer bits last. At most one public factor per term varies in any round, giving individual degree at most d+1.

## Eligibility and pending terms

Fix addresses before fresh challenges. Use a fresh equality point and random bit coefficients for bitness. On Boolean addresses sum the indicator for p>i and all forbidden bits of padded rows without an equality weight. These are nonnegative integers with total at most (d+1) times the row count. Require that bound below the characteristic. The strict comparison by first differing bit has degree at most d+1 since at most one time bit varies. Mix these constraints with independent coins into the row sumcheck. For d≥2 the cubic bitness check fits in the same bound. The maximum condition still depends on the earlier gap proof.

For each round polynomial f transmit Δ=f(1)−f(0) and the coefficients of q with f(X)=f(0)+XΔ+X(X−1)q(X). Update the incoming scalar s to s/2+(r−1/2)Δ+r(r−1)q(r) in odd characteristic. The contribution of Z survives as Z/2 per round even across the change of domain. Include the final scaled Z as a linear read of the original query-head trace. Bind k, v and the d bit evaluations using fresh batching after all claims. This step replaces the two additional row-endpoint K,V reads. It requires a trace proof capable of checking the resulting linear form.

## What the reduction buys

[The identities and counts](../Akita/GroupedAddress.lean) give 13 key variables at 8·1,024 and 16 row variables at 64·1,024, hence 2·13+2+11·16+10=214 extension elements against 256 for the comparison layer. With 28 Q10 layers padded to 32 the count including its entering scalar is 1+2·18+2+11·19+10=258 against 300. Both save 672 bytes in the indicated formats. The same d bit planes are still required. The row domain has not shrunk. Count the extra products of d factors, coefficient generation, deferred reads and visits to each layer slice before deciding whether to substitute this construction. It leaves the quadratic number of causal pairs unchanged.
