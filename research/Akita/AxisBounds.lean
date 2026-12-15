import Akita.DirectGaps
import Mathlib.Algebra.Order.Rearrangement

/-! I0329. Two axis budgets certify an entire zero rectangle. Independent
coordinate permutations give necessary conditions for this proof family. -/
namespace Akita.AxisBounds
open Finset
variable {F I J A U V : Type*} [Field F] {p : ℕ}

/--
id: F2320
from: [I0329, F2313, E02550]
keywords: [axis budget, integer inequality, modular slack, signed bound]

Use a bound on the full difference including the checked slack.
This is one test per selected query or key.
-/
theorem slack [CharP F p] {a b z : ℤ} (pos : 0 ≤ z) (small : |a+z-b| < (p:ℤ))
    (eq : (a:F)+(z:F)=(b:F)) : a ≤ b := by
  have h := DirectGaps.lift (F:=F) (a:=a+z) (b:=b) (d:=0) (x:=0)
    (by push_cast; rw [eq]; ring) (by simpa)
  omega

variable [Fintype A]

/--
id: F2321
from: [I0329, E02550, E02551]
keywords: [zero rectangle, integer attention, axis separation, score budget]

A product upper bound on each transformed channel and two
one-dimensional budgets imply a full zero region. The score and
the channel upper bounds can use different positive scales.
-/
theorem rectangle (q : I → A → U) (k : J → A → V) (m : I → ℤ)
    (score : I → J → ℤ) (c : A → U → V → ℤ) (f : A → U → ℤ) (g : A → V → ℤ)
    (T C L : ℤ) (pos : 0 < C)
    (matchScore : ∀ i j, C*score i j = ∑ a, c a (q i a) (k j a))
    (bound : ∀ a x y, c a x y ≤ f a x+g a y)
    (left : ∀ i, ∑ a, f a (q i a) ≤ C*(m i-T)-L)
    (right : ∀ j, ∑ a, g a (k j a) ≤ L) :
    ∀ i j, T ≤ m i-score i j := by
  intro i j
  have h := sum_le_sum (s:=univ) (fun a _ => bound a (q i a) (k j a))
  rw [← matchScore, sum_add_distrib] at h
  have bd : C*score i j ≤ C*(m i-T) := by linarith [left i, right j]
  have := le_of_mul_le_mul_left bd pos
  omega

omit [Fintype A] in
/--
id: F2322
from: [I0329, F2321, F2314, E02550]
keywords: [causal attention, attainment, zero plateau, omitted cells]

It suffices to attain the maximum on the explicit complement.
Omitted positions cannot tie or affect either weighted sum.
-/
theorem merge (s explicit : Finset J) (a : J → ℤ) (m T : ℤ)
    (e : ℕ → ℕ) (tail : ∀ d : ℕ, T ≤ (d:ℤ) → e d=0) (pos : 0 < T)
    (w : ∃ j ∈ s, j ∈ explicit ∧ a j=m)
    (live : ∀ j ∈ s, j ∈ explicit → a j ≤ m)
    (off : ∀ j ∈ s, j ∉ explicit → T ≤ m-a j) :
    (∃ j ∈ s, a j=m) ∧ (∀ j ∈ s, a j ≤ m) ∧
      ∀ j ∈ s, j ∉ explicit → a j<m ∧ e (m-a j).toNat=0 := by
  obtain ⟨j,hj,_,he⟩ := w
  refine ⟨⟨j,hj,he⟩,?_,?_⟩
  · intro i hi
    by_cases h : i ∈ explicit
    · exact live i hi h
    · have := off i hi h
      omega
  · intro i hi h
    have := off i hi h
    exact ⟨by omega,tail _ (by omega)⟩

/--
id: F2323
from: [I0329, F2321, E02551]
keywords: [obstruction, coupling, marginal values, channel permutation, dual potentials]

Even fictitious products obtained by independently reassigning
each channel must fit the same total budget. Rows and keys may repeat.
-/
theorem obstruction [Fintype I] (q : I → A → U) (k : I → A → V)
    (t : I → ℤ) (c : A → U → V → ℤ) (f : A → U → ℤ) (g : A → V → ℤ)
    (L : ℤ) (bound : ∀ a x y, c a x y ≤ f a x+g a y)
    (left : ∀ i, ∑ a, f a (q i a) ≤ t i-L)
    (right : ∀ j, ∑ a, g a (k j a) ≤ L)
    (π : A → Equiv.Perm I) :
    ∑ i, ∑ a, c a (q i a) (k (π a i) a) ≤ ∑ i, t i := by
  calc
    _ ≤ ∑ i, ∑ a, (f a (q i a)+g a (k (π a i) a)) :=
      sum_le_sum fun i _ => sum_le_sum fun a _ => bound _ _ _
    _ = ∑ i, ((∑ a, f a (q i a)) + ∑ a, g a (k i a)) := by
      simp_rw [sum_add_distrib]
      congr 1
      rw [sum_comm, sum_comm (s:=univ) (t:=univ) (f:=fun i a => g a (k i a))]
      exact sum_congr rfl fun a _ => Equiv.sum_comp (π a) (fun i => g a (k i a))
    _ ≤ _ := sum_le_sum fun i _ => by linarith [left i,right i]

/--
id: F2324
from: [I0329, F2323, E02551]
keywords: [monotone coupling, rearrangement inequality, inner product, extremal permutation]

Matching the sorted values in each channel gives the strongest
obstruction among permutations of fixed lists.
-/
theorem ordered [Fintype I] (x y : A → I → ℤ)
    (mono : ∀ a, Monovary (x a) (y a)) (π : A → Equiv.Perm I) :
    ∑ a, ∑ i, x a i * y a (π a i) ≤ ∑ a, ∑ i, x a i * y a i :=
  sum_le_sum fun a _ => (mono a).sum_mul_comp_perm_le_sum_mul (σ:=π a)

omit [Fintype A] in
/--
id: F2325
from: [I0329, F2323, E02552]
keywords: [two channels, false combinations, exact obstruction, axis bound]

All four true products of ±(1,1) with ±(1,−1) vanish.
No scalar potentials on the two channels can certify zero
thresholds, even after arbitrary positive scaling.
-/
theorem split (C L : ℤ) (pos : 0<C) (f g u v : ℤ → ℤ)
    (a : ∀ x y, C*x*y ≤ f x+g y) (b : ∀ x y, C*x*y ≤ u x+v y)
    (q : ∀ x, x=1 ∨ x= -1 → f x+u x ≤ -L)
    (k : ∀ x, x=1 ∨ x= -1 → g x+v (-x) ≤ L) : False := by
  have t := k (-1) (.inr rfl)
  rw [neg_neg] at t
  linarith [a 1 1,a (-1) (-1),b 1 1,b (-1) (-1),q 1 (.inl rfl),
    q (-1) (.inr rfl),k 1 (.inl rfl)]

omit [Fintype A] in
/--
id: F2326
from: [I0329, F2325, E02552]
keywords: [Walsh transform, integer rotation, scaled inner product, orthogonal support]

A two-channel integral Walsh change preserves the scaled product
and makes both summands zero on the preceding obstruction.
-/
theorem rotate (a b x y : ℤ) :
    (a+b)*(x+y)+(a-b)*(x-y)=2*(a*x+b*y) ∧
      (a=b → x= -y → (a+b)*(x+y)=0 ∧ (a-b)*(x-y)=0) := by
  refine ⟨by ring,?_⟩
  intro u v
  rw [u,v]
  constructor <;> ring

end Akita.AxisBounds
