---
id: I0281
from: [I0001, I0024, I0026, I0073, I0134, I0258, I0266, I0270, I0272, I0279, I0280, F0058, F1903, E02307, E02308, E02311, E02312]
keywords: [top-k, mixture of experts, first maximum, quantized scores, sparse selection, distinctness, threshold, ties, vocabulary]
---

# Can one range test per candidate also prove distinctness of the selected addresses?

A mixture may need the best K experts as a set. A readout may need a list of K vocabulary candidates. Suppose the integer specification orders candidates by decreasing score and then increasing index. Start with the set, where any permutation may carry along the same per-candidate computation and the result is invariant under that permutation. Order-dependent rounding or pruning requires more.

## A sparse certificate

Let 1≤K≤n and all authenticated scores sᵢ be integers in [lo,lo+B). Bind K addresses a₁,…,a_K in the candidate domain before projection. Allow repeats at this stage. Let w=a_K, Rᵢ be the multiplicity of index i and v a single field value chosen for the row. Use exactly one lookup against [0,B) per candidate.

    gᵢ = sᵢ − v − [w<i] + B(1−Rᵢ).

Honest generation places the last of the K winners at w and uses v=s_w. A selected earlier tie has gap zero and a rejected later tie has gap B−1. Strict winners and losers also fit. In particular the comparison does not widen the alphabet by a factor of n to account for tie order.

For any two entries subtract first, before attempting to compare v with anything. Let tᵢ=sᵢ−[w<i]. Then

    gᵢ−gⱼ+B(Rᵢ−Rⱼ)=tᵢ−tⱼ.

This holds over the integers if 2B(2L+1)<p with |Rᵢ|≤L and characteristic p. Take L=K for the list. The right hand side has magnitude at most B. Since |gᵢ−gⱼ|≤B−1, the integer counts differ by at most one. Their average K/n lies in [0,1]. Every count is therefore zero or one. This argument even allows signed integer counts within the bound if the mass is already known. All K addresses are distinct. With Rᵢ=1 and Rⱼ=0, tᵢ−tⱼ≥1. Thus sᵢ>sⱼ or sᵢ=sⱼ and i≤w<j. The set is correct.

A submitted v may separate the two classes without being an attained score. For example s=(5,1), B=8, K=1, w=0 and v=4 give g=(1,4). If the actual Kth score is needed require g_w=0 as well. This identifies v and proves that no other admitted site is later in the order. To expose a ranked list check consecutive selected scores and their tie breaks or prove the order independently. If the specification allows arbitrary ties, a prescribed deterministic rule is a restriction and must be justified.

## Reduction to existing reads

For the indicator Y_{u,j} of slot u at j, use Rᵢ=Σᵤ Y_{u,i} and [w<i]=Σ_{j<i}Y_{K,j}. With any projected key weights fᵢ the base term is Σᵢ fᵢ(sᵢ−v+B). The coefficient at slot u and address j is

    −B fⱼ − [u=K] Σ_{i>j} fᵢ.

No new private boundary address is needed. This transpose is valid before the indicators are proved valid. The same indicators may also select experts at the application point. Authenticate the sparse slots, scores and v at their actual coordinates. Reading g_w or a selected score involves a product and needs its own reduction. When v is hidden, project the row-constant term with Σᵢ fᵢ. A single signed mark like [the four-block construction](I0280-four-router.md) instead combines bitness with attainment when only one site is needed.

The chosen representation for the addresses affects the result. K binary indices on n=128 take 7K bits per row, but evaluating an arbitrary function of one such address can have degree seven. Direct bits Rᵢ require n entries plus a cutoff representation, a mass check and proof of integrality. For K≤8 and B=131072 the sufficient lift bound is at most 4456448, independent of n. A wider vocabulary range may require multiple admissible digits. Neither the arithmetic nor the address count establishes that a particular model has this integer rule.

[F1908–F1916](../Akita/TopSet.lean) prove the lift, spread, binary result, set separation, list cardinality, distinctness, honest encoding, attainment and transpose. [The axiom checks](../../bench/akita-opening-chain/results/top-set/axioms.log) concern these propositions. The construction requires integer scores, integral address multiplicities and binding to the same selected data used by the subsequent computation. It does not evaluate experts, authenticate their normalization or prove correctness of a batch commitment.
