import Akita.Dense
import Akita.GateFold
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.LinearIndependent.Lemmas
import Mathlib.LinearAlgebra.StdBasis

/-! Affine version of the spanning-set criterion of Attema et al., §1.3.1.
Only independent, unrestricted field coefficients are covered. No change to
Akita's short ring forks, extractor, grinding policy or verifier is assumed. -/

namespace Akita.AffineBatch
open Submodule Fintype

variable {I F : Type*} [Fintype I] [DecidableEq I] [Field F]

def differences (s : Finset (I → F)) (a : I → F) : Set (I → F) :=
  (fun x => x - a) '' (s : Set (I → F))

section Density
variable [Fintype F]

/--
id: F0313
from: [I0049, I0108, F0040]
keywords: [affine extraction, successful challenges, spanning set]

Above density 1/q, differences from any one center span the whole
space. F0040 supplies pairs that need not contain the center. They are
used to prove fullness, not as the extractor's selected transcripts.
-/
theorem full (s : Finset (I → F)) (a : I → F)
    (many : card (I → F) < s.card * card F) :
    span F (differences s a) = ⊤ := by
  let W := span F (differences s a)
  have sub (x : I → F) (hx : x ∈ s) : x-a ∈ W :=
    subset_span (show x-a ∈ differences s a from ⟨x,hx,rfl⟩)
  refine top_unique ?_
  rw [← (Pi.basisFun F I).span_eq]
  apply span_le.mpr
  rintro _ ⟨i,rfl⟩
  obtain ⟨x,hx,y,hy,h⟩ := Fold.pairs_exist s many i
  have eq : (x i - y i) • (Pi.basisFun F I i) = (x-a)-(y-a) := by
    funext j
    by_cases hj : j = i
    · subst j
      simp
    · simp [hj,h.1 j hj]
  exact (W.smul_mem_iff (sub_ne_zero.mpr h.2)).mp
    (by rw [eq]; exact W.sub_mem (sub x hx) (sub y hy))

/--
id: F0314
from: [I0108, F0313]
keywords: [affine extraction, successful challenges, basis selection]

Select only n more successes after choosing the base success.
The selected differences are independent and come from this same family.
-/
theorem choose (s : Finset (I → F)) (a : I → F)
    (many : card (I → F) < s.card * card F) :
    ∃ b : Set (I → F), Nat.card b = card I ∧
      (∀ u ∈ b, u+a ∈ s) ∧ span F b = ⊤ ∧
      LinearIndependent F ((↑) : b → (I → F)) := by
  classical
  obtain ⟨b,sub,eq,li⟩ := exists_linearIndependent F (differences s a)
  rw [full s a many] at eq
  have image : Set.range ((↑) : b → (I → F)) = b := by
    ext v
    exact ⟨by rintro ⟨t,rfl⟩; exact t.property, fun hv => ⟨⟨v,hv⟩,rfl⟩⟩
  let basis := Module.Basis.mk li (by rw [image,eq])
  have count := Module.finrank_eq_card_basis basis
  rw [Module.finrank_pi] at count
  refine ⟨b,by rw [Nat.card_eq_fintype_card,count],?_,eq,li⟩
  intro x hx
  obtain ⟨y,hy,rfl⟩ := sub hx
  simpa using hy

/--
id: F0315
from: [I0107, I0108, F0311, F0313]
keywords: [affine extraction, successful challenges, adaptive rank]

At any unfinished rank, even if the current subspace was chosen
adaptively, at most 1/q of the whole challenge space lies inside it.
-/
theorem progress (s : Finset (I → F)) (a : I → F)
    (W : Submodule F (I → F)) (small : W ≠ ⊤)
    (stuck : ∀ x ∈ s, x-a ∈ W) :
    s.card * card F ≤ card (I → F) := by
  by_contra! h
  apply small
  refine top_unique ?_
  rw [← full s a h]
  apply span_le.mpr
  rintro _ ⟨x,hx,rfl⟩
  exact stuck x hx

end Density

noncomputable def form (d : I → F) : (I → F) →ₗ[F] F where
  toFun x := ∑ i, x i * d i
  map_add' x y := by simp [add_mul,Finset.sum_add_distrib]
  map_smul' r x := by simp [Finset.mul_sum,mul_assoc]

omit [DecidableEq I] in
/--
id: F0316
from: [I0094, I0108, F0229]
keywords: [affine extraction, successful challenges, constant offset]

The old error and the provisional down values contribute a
constant term. The new independent coefficients are the only variables.
-/
theorem offset (old : F) (v w j t : I → F) :
    old + ∑ i, (t i-j i)*(v i-w i) =
      (old - form (v-w) j) + form (v-w) t := by
  simp [form,sub_mul,Finset.sum_sub_distrib]
  ring

/--
id: F0317
from: [I0108, F0314, F0316]
keywords: [affine extraction, successful challenges, base subtraction]

Subtract the equation at the base before applying the homogeneous
span test. A linear span of unshifted coefficients would not suffice.
-/
theorem recover (c : F) (d a : I → F) (b : Set (I → F))
    (top : span F b = ⊤)
    (base : c + form d a = 0)
    (ok : ∀ u ∈ b, c + form d (u+a) = 0) :
    d = 0 ∧ c = 0 := by
  have le : span F (b : Set (I → F)) ≤ LinearMap.ker (form d) := by
    apply span_le.mpr
    intro u hu
    apply LinearMap.mem_ker.mpr
    have h := add_left_cancel ((ok u hu).trans base.symm)
    rw [map_add] at h
    exact add_right_cancel (h.trans (zero_add _).symm)
  rw [top] at le
  have hd : d = 0 := by
    funext i
    have h := LinearMap.mem_ker.mp (le (show Pi.single i 1 ∈ (⊤ : Submodule F (I → F)) from trivial))
    simpa [form,Pi.single_apply] using h
  exact ⟨hd,by simpa [hd,form] using base⟩

/--
id: F0318
from: [I0049, I0108, F0042, F0317]
keywords: [affine extraction, successful challenges, continuation witness]

The subextractor only supplies a witness after a successful
continuation. Either two such witnesses disagree at one fixed binding,
or the actual witness at the center solves the unbatched equations.
-/
theorem extract {X Y : Type*} (bind : X → Y) (val : (I → F) → X)
    (c : X → F) (d : X → I → F) (a : I → F) (b : Set (I → F))
    (top : span F b = ⊤)
    (same : ∀ u ∈ b, bind (val (u+a)) = bind (val a))
    (base : c (val a) + form (d (val a)) a = 0)
    (ok : ∀ u ∈ b, c (val (u+a)) + form (d (val (u+a))) (u+a) = 0) :
    (∃ u ∈ b, val (u+a) ≠ val a ∧ bind (val (u+a)) = bind (val a)) ∨
      (d (val a) = 0 ∧ c (val a) = 0) := by
  by_cases h : ∀ u ∈ b, val (u+a) = val a
  · right
    refine recover _ _ a b top base ?_
    intro u hu
    simpa only [h u hu] using ok u hu
  push Not at h
  obtain ⟨u,hu,ne⟩ := h
  exact Or.inl ⟨u,hu,ne,same u hu⟩

/--
id: F0319
from: [I0108, F0313, F0317]
keywords: [affine extraction, successful challenges, density threshold]

Equality at density 1/q is insufficient. In dimension one the
single accepted coefficient 1 spans linearly but hides a false offset.
-/
theorem boundary [Fintype F] :
    let s : Finset F := {1}
    s.card * card F = card F ∧ span F (s : Set F) = ⊤ ∧
      (1 : F) ≠ 0 ∧ ∀ t ∈ s, (-1 : F) + t*1 = 0 := by
  simp

/--
id: F0320
from: [I0106, I0107, I0108, F0258, F0306, F0312]
keywords: [affine extraction, successful challenges, field size]

The pinned field is just below a power of two. At the root, the
stock 52-claim charge needs six bits for the stated single-site target.
One hypothetical unit of loss would still need one bit.
-/
theorem charges :
    let q : ℕ := 18446744073709551557^2
    q * 2^5 < 52*2^128 ∧ 52*2^128 ≤ q * 2^6 ∧
    q < 2^128 ∧ 2^128 ≤ q*2 ∧
    52*2^120 < q ∧ 2*q < 691*2^120 ∧ 691*2^120 ≤ 4*q ∧
    (28*12+149+11+1+4+1+9*21:ℕ) = 691 ∧
    52 + 1 = 53 ∧ 28*3 + 1 = 85 ∧ (2:ℕ)*(28*3) = 168 ∧
    (24:ℚ)/18446744073709551557^2 + 1/2^160 < 1/2^123 ∧
    (255:ℚ)/18446744073709551557^2 + 42/2^160 < 1/2^120 := by norm_num


/--
id: F0321
from: [I0108, F0314, F0318]
keywords: [affine extraction, successful challenges, dense continuation]

Given a good continuation at each successful vector, the algebraic
step needs only the agreed base and one more successful continuation per
dimension. It either exposes disagreement or recovers all coefficients.
-/
theorem dense [Fintype F] {X Y : Type*} (bind : X → Y) (val : (I → F) → X)
    (c : X → F) (d : X → I → F) (s : Finset (I → F)) (a : I → F)
    (ha : a ∈ s) (many : card (I → F) < s.card * card F)
    (same : ∀ u ∈ s, bind (val u) = bind (val a))
    (ok : ∀ u ∈ s, c (val u) + form (d (val u)) u = 0) :
    ∃ b : Set (I → F), Nat.card b = card I ∧ (∀ u ∈ b, u+a ∈ s) ∧
      LinearIndependent F ((↑) : b → (I → F)) ∧
      ((∃ u ∈ b, val (u+a) ≠ val a ∧ bind (val (u+a)) = bind (val a)) ∨
       (d (val a) = 0 ∧ c (val a) = 0)) := by
  obtain ⟨b,num,sub,top,li⟩ := choose s a many
  exact ⟨b,num,sub,li,extract bind val c d a b top
    (fun u hu => same _ (sub u hu)) (ok a ha) (fun u hu => ok _ (sub u hu))⟩

/--
id: F0322
from: [I0048, I0049, I0108, F0035, F0040, F0321]
keywords: [affine extraction, successful challenges, missing common center]

In a three by three grid, four points have density above 1/3
without any point that admits a neighbor in both directions. The first
three points already determine an affine equation, over any field.
-/
theorem no_center :
    let s : Finset (Fin 3 × Fin 3) := {(0,0),(0,1),(1,2),(2,2)}
    9 < s.card * 3 ∧
    (∀ p ∈ s, ¬ ((∃ t ∈ s, t.1 = p.1 ∧ t.2 ≠ p.2) ∧
      (∃ t ∈ s, t.1 ≠ p.1 ∧ t.2 = p.2))) ∧
    (∀ c x y : F, c = 0 → c+y = 0 → c+x+2*y = 0 → c = 0 ∧ x = 0 ∧ y = 0) := by
  refine ⟨by decide,by decide,?_⟩
  intro c x y hc h1 h2
  have hy : y = 0 := by simpa [hc] using h1
  exact ⟨hc,by simpa [hc,hy] using h2,hy⟩

end Akita.AffineBatch
