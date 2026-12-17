import Akita.VocabularyProof
import Akita.EmbeddingLink

/-! I0568. Each tag enters one star. After sumcheck
the two linear factors may involve different owners. -/
namespace Akita.StarOpening
open Finset

/--
id: F3830
from: [I0568, E04001]
keywords: [matching, vertex cover, star count, exact lower bound]

Each pair of a disjoint matching requires its own owner. This does
not assert a lower bound on arbitrary bilinear factorizations.
-/
theorem certificate {I T D S : Type} [Fintype D] [Fintype S]
    (l : D → I) (r : D → T) (owner : D → S) (vertex : S → Sum I T)
    (dl : Function.Injective l) (dr : Function.Injective r)
    (ok : ∀ d, vertex (owner d) = .inl (l d) ∨ vertex (owner d) = .inr (r d)) :
    Fintype.card D ≤ Fintype.card S := by
  apply Fintype.card_le_of_injective owner
  intro a b h
  have e := congrArg vertex h
  rcases ok a with ha|ha <;> rcases ok b with hb|hb <;> rw [ha,hb] at e
  · exact dl (Sum.inl.inj e)
  · contradiction
  · contradiction
  · exact dr (Sum.inr.inj e)

variable {F I T J : Type} [Field F] [Fintype I] [Fintype T] [Fintype J]

/--
id: F3831
from: [I0568, F0253, F3819, E04001]
keywords: [sparse bilinear form, vertex cover, ID star, time star]

Split each fixed tagged incidence onto just one of its endpoints,
or more generally by any additive decomposition.
-/
theorem rows (z L R : I → T → F) (w : I → J → F) (y : T → J → F)
    (h : ∀ i t, z i t = L i t + R i t) :
    (∑ i, ∑ t, z i t * ∑ j, w i j * y t j) =
      (∑ i, ∑ j, w i j * ∑ t, L i t * y t j) +
      (∑ t, ∑ j, (∑ i, R i t * w i j) * y t j) := by
  simp only [h,add_mul,sum_add_distrib]
  congr 1
  · refine sum_congr rfl fun i _ => ?_
    simp only [mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  · rw [sum_comm]
    exact sum_congr rfl fun t _ => SharedRows.middle w (fun i => R i t) (y t)

omit [Fintype J] in
/--
id: F3832
from: [I0568, F1363, F3819, F3831]
keywords: [owner projection, scatter, sparse selector, linear combination]

Transpose a mixed star projection onto either endpoint table.
-/
theorem push (c : I → T → F) (a : I → F) (b : T → F) (x : I → J → F) (j : J) :
    (∑ i, a i * x i j) + (∑ t, b t * ∑ i, c i t * x i j) =
      ∑ i, (a i + ∑ t, b t * c i t) * x i j := by
  simp only [mul_sum,add_mul,sum_mul,sum_add_distrib,mul_assoc]
  rw [sum_comm (s := (univ : Finset T))]

/--
id: F3833
from: [I0568, F0253, F0256, F3821, F3832]
keywords: [star terminal, off-grid products, common row point, shared model]

One selector and one channel direction reproduce the complete
non-Boolean terminal including cross terms between different owners.
-/
theorem terminal (L R : I → T → F) (a : I → F) (b : T → F)
    (w : I → J → F) (y : T → J → F) :
    (∑ j, ((∑ i, a i * w i j) + ∑ t, b t * ∑ i, R i t * w i j) *
      ((∑ t, b t * y t j) + ∑ i, a i * ∑ t, L i t * y t j)) =
    ∑ i, (a i + ∑ t, b t * R i t) * ∑ j, w i j *
      ∑ t, (b t + ∑ k, a k * L k t) * y t j := by
  rw [SharedRows.middle w]
  refine sum_congr rfl fun j _ => ?_
  rw [push R a b w j,push (fun t i => L i t) b a y j]

omit [Fintype T] in
/--
id: F3834
from: [I0568, F0435, F0740, F3563, E03990]
keywords: [tied embedding, implicit residual, repeated token, weighted input]

The extra star reads the scaled initial term of a chronological
projection with arbitrary repeated public IDs and live positions.
-/
theorem input {K : Type} [Fintype K] [DecidableEq K] [DecidableEq I]
    (live : Finset K) (tok : K → I) (p : K → F) (c : J → F) (w : I → J → F)
    (ell : F) :
    (∑ i, (ell * 2^24 * ∑ k ∈ live, if tok k = i then p k else 0) *
      ∑ j, w i j * c j) =
    ell * 2^24 * ∑ k, p k * ∑ j, c j * if k ∈ live then w (tok k) j else 0 := by
  rw [EmbeddingLink.selector live univ univ tok p c w (fun _ _ => mem_univ _),mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_assoc]
  congr 2
  exact sum_congr rfl fun _ _ => mul_comm _ _

/--
id: F3835
from: [I0568, F0257, F0746, F3834]
keywords: [adaptive scalar, fixed error, independent challenge, cancellation]

A wrong fixed embedding read can cancel a fixed residual error
at no more than one value of the new coefficient.
-/
theorem single {A : Type} [Field A] (g d t s : A) (nz : d ≠ 0)
    (e : g+t*d=0) (f : g+s*d=0) : t=s := by
  exact mul_right_cancel₀ nz (add_left_cancel (e.trans f.symm))

end Akita.StarOpening
