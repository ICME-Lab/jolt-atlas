import Akita.TagTrial

/-! I0718. The mask index may depend on the early row weights and seeds. -/
namespace Akita.ChoiceTrial
open Finset EdgeTrial EdgePair JointCount JointBlend Suffix
open RoundTie (P)
noncomputable section
variable {A C F I U : Type} [Fintype C] [Fintype A] [DecidableEq A]

/--
id: F5428
from: [I0227, I0718, F1560, E05135, E05147]
keywords: [adaptive choice, common seed, countable exceptions, union bound]

A common exceptional set for all members of a finite family
can use the sum of their individual budgets.
-/
theorem combine (b : C → Finset A) (n e : ℕ) (each : ∀ c, bound n e (b c)) :
    bound n (Fintype.card C*e) (univ.biUnion b) := by
  unfold bound at *
  refine (Nat.mul_le_mul_right _ card_biUnion_le).trans ?_
  rw [sum_mul]
  simpa only [sum_const,card_univ,smul_eq_mul,mul_assoc] using
    sum_le_sum (s:=univ) (fun i _ => each i)

variable [Field F] [Fintype I] (φ : ZMod P →+* F)

/--
id: F5429
from: [I0716, I0718, F5374, F5375, F5376, F5428, E05135, E05147]
keywords: [adaptive mask, joint exceptional set, wrong row, fixed addresses]

Only the branch with a malformed coordinate needs to charge the
mask family size. The selection may use all early information.
-/
theorem alternatives (inj : Function.Injective φ)
    (r : I → Sheet) (m : C → Masks A U I) (o : C → U → ZMod P) (K : ℤ)
    (n e : ℕ) (cost : ∀ c, price r (m c) (o c) K n e)
    (cfg : ∀ i, fixed (r i)) (bad : ∃ i, ¬good (r i))
    (c : Early F I A → C) (y : Early F I A → U → ℤ) (short : ∀ x u, |y x u|≤K) :
    ∃ b : Finset A, bound n (Fintype.card C*e) b ∧
      ((∃ i, first (pair φ r) i≠0 ∨ last (pair φ r) i≠0) ∨
      ∀ x : Early F I A, x.2 ∉ b → ∃ u, delta φ r (m (c x)) (o (c x)) y x u≠0) := by
  classical
  rcases fault φ inj r cfg bad with h|⟨i,j,h⟩
  · exact ⟨∅,by simp [bound],Or.inl h⟩
  let b := fun t => univ.filter (fits r (m t) (o t) K)
  have each (t) : bound n e (b t) := cost t i j h (b t) fun _ hf => (mem_filter.mp hf).2
  refine ⟨_,combine b n e each,Or.inr ?_⟩
  intro x hx
  by_contra! z
  apply hx
  refine mem_biUnion.mpr ⟨c x,mem_univ _,mem_filter.mpr ⟨mem_univ _,?_⟩⟩
  intro u
  exact ⟨y x u,short x u,(reply φ inj r (m (c x) x.2) (o (c x)) (y x) u).mp (z u)⟩

/--
id: F5430
from: [I0716, I0718, F5366, F5370, F5378, F5429, E05135, E05147]
keywords: [one product, sign selection, adaptive curvature, support loss]

The final fraction is at most max(3/Q, |C| e/n + 1/Q).
The curvature, index and all replies precede the two fresh draws.
-/
theorem count [Fintype F] [DecidableEq F] [Fintype U] [DecidableEq U] [DecidableEq I]
    (inj : Function.Injective φ)
    (r : I → Sheet) (m : C → Masks A U I) (o : C → U → ZMod P) (K : ℤ)
    (n e : ℕ) (cost : ∀ c, price r (m c) (o c) K n e)
    (cfg : ∀ i, fixed (r i)) (bad : ∃ i, ¬good (r i))
    (c : Early F I A → C) (k : Early F I A → F)
    (y : Early F I A → U → ℤ) (short : ∀ x u, |y x u|≤K)
    (s : Finset (Draw F I A U))
    (ok : ∀ z ∈ s, accept φ r (m (c z.1)) (o (c z.1)) k y z) :
    bound (n*Q F) (max (3*n) (Fintype.card C*e*Q F+n)) s := by
  obtain ⟨b,le,h⟩ := alternatives φ inj r m o K n e cost cfg bad c y short
  apply JointCount.either _ _ (fun x => AffineBatch.form (bend (pair φ r)) x.1-k x)
    (fun x => delta φ r (m (c x)) (o (c x)) y x) n _ b le h s
  exact fun z hz => (JointBlend.reduce _ _ _ _ _ _ _).mp (ok z hz)

end
end Akita.ChoiceTrial
