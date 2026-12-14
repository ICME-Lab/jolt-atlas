import Akita.AffineBatch
import Akita.Attempts
import Akita.GateFold

/-! Conditional interactive error accounting for the two-group fixed
prefix. The residual tables must be fixed before their respective draws.
No extraction or random-oracle instantiation is assumed as a theorem. -/
namespace Akita.Suffix
open Finset Tagged RowCheck

variable {A B F : Type*}
variable [Fintype A] [Fintype B] [DecidableEq A] [DecidableEq B]

def sectionAt (s : Finset (A × B)) (x : A) : Finset B :=
  univ.filter (fun y => (x,y) ∈ s)

def bound (q d : ℕ) (s : Finset A) : Prop :=
  s.card * q ≤ d * Fintype.card A

/--
id: F0534
from: [I0130, F0311]
keywords: [interactive soundness, sumcheck, adaptive sections]

Adaptive sections may depend on the first answer. The second cost is charged only outside the initial bad set.
-/
theorem join (s : Finset (A × B)) (bad : Finset A) (q a b : ℕ)
    (first : bound q a bad)
    (later : ∀ x, x ∉ bad → bound q b (sectionAt s x)) :
    bound q (a+b) s := by
  have split : s.card = ∑ x, (sectionAt s x).card := by
    have h := Fintype.sum_prod_type (fun t : A × B => if t ∈ s then (1:ℕ) else 0)
    simpa [sectionAt, ← sum_filter] using h
  unfold bound at *
  rw [split, sum_mul]
  calc
    _ ≤ ∑ x : A, ((if x ∈ bad then Fintype.card B * q else 0) + b*Fintype.card B) := by
      refine sum_le_sum fun x _ => ?_
      split
      · exact (Nat.mul_le_mul_right _ (card_le_univ _)).trans (Nat.le_add_right _ _)
      · simpa using later x ‹_›
    _ = bad.card*q*Fintype.card B + b*Fintype.card (A × B) := by
      rw [sum_add_distrib, ← sum_filter]
      simp [Fintype.card_prod]
      ring
    _ ≤ _ := by
      rw [add_mul, Fintype.card_prod, ← mul_assoc a]
      exact Nat.add_le_add_right (Nat.mul_le_mul_right _ first) _

variable [Field F] [Fintype F] [DecidableEq F]
abbrev Q (F : Type*) [Fintype F] := Fintype.card F
abbrev V (F : Type*) (n : ℕ) := Fin n → F

noncomputable def roots {n : ℕ} (tree : Play F 9 n) : Finset (V F n) :=
  univ.filter (fun x => 0 < miss tree x)

/--
id: F0535
from: [I0130, F0178]
keywords: [interactive soundness, sumcheck, degree nine]

An adaptive degree-nine difference tree on n coordinates loses at most 9n field units.
-/
theorem sums {n : ℕ} (t : Play F 9 n) :
    bound (Q F) (n*9) (roots t) := by
  have h : (roots t).card ≤ ∑ x, miss t x := by
    calc
      _ = ∑ _ ∈ roots t, 1 := by simp
      _ ≤ ∑ x ∈ roots t, miss t x := sum_le_sum (fun x hx => (mem_filter.mp hx).2)
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => Nat.zero_le _)
  unfold bound V Q
  rw [Fintype.card_fun, Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ h).trans (adaptive t)

/--
id: F0536
from: [I0130, F0314, F0317]
keywords: [interactive soundness, sumcheck, down projection]

One fixed nonzero affine residual for all 84 down values costs at most one field unit.
-/
theorem affine (c : F) (d : V F 84) (nonzero : d ≠ 0 ∨ c ≠ 0) :
    bound (Q F) 1 (univ.filter (fun u => c + AffineBatch.form d u = 0)) := by
  let s := univ.filter (fun u => c + AffineBatch.form d u = 0)
  unfold bound Q
  rw [one_mul]
  by_contra! many
  have ne : s.Nonempty := by
    by_contra h
    rw [show univ.filter (fun u => c + AffineBatch.form d u = 0) = ∅
      from not_nonempty_iff_eq_empty.mp h,card_empty,zero_mul] at many
    omega
  obtain ⟨a,ha⟩ := ne
  have v : ∀ u ∈ s, c + AffineBatch.form d u = 0 := fun _ h => (mem_filter.mp h).2
  obtain ⟨b,_,inside,top,_⟩ := AffineBatch.choose s a many
  obtain ⟨hd,hc⟩ := AffineBatch.recover c d a b top (v a ha) (fun u h => v _ (inside u h))
  exact nonzero.elim (fun t => t hd) (fun t => t hc)

/--
id: F0537
from: [I0130, F0231]
keywords: [interactive soundness, sumcheck, six-coordinate suffix]

A fixed false component must vanish at the common six-coordinate point to pass its own opening.
-/
theorem onePlane (e : Row 6 → F) (i : Row 6) (wrong : e i ≠ 0)
    (s : Finset (V F 6)) (verified : ∀ r ∈ s, ∑ j, e j * eqWeight r j = 0) :
    bound (Q F) 6 s := by
  let zeros := univ.filter (fun r : V F 6 => ∑ j, e j * eqWeight r j = 0)
  have sub : s ⊆ zeros := fun r h => mem_filter.mpr ⟨mem_univ _,verified r h⟩
  have p := GateFold.highRisk e i wrong univ
  rw [Fintype.piFinset_univ,card_univ] at p
  have numeric := (div_le_div_iff₀ (by positivity) (by positivity)).mp p
  have h : zeros.card * Fintype.card F ≤ 6 * (Fintype.card F)^6 := by
    unfold zeros V
    exact_mod_cast numeric
  unfold bound Q V
  rw [Fintype.card_fun, Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ (card_le_card sub)).trans h

def Finish (s : Finset (V F 6)) : Prop :=
  ∃ (err : Fin 114 → Row 6 → F) (tree : Play F 9 6),
    (∀ r ∈ s, ∀ b, ∑ i, err b i * eqWeight r i = 0) ∧
    ((∀ b i, err b i = 0) → s ⊆ roots tree)

/--
id: F0538
from: [I0130, F0535, F0537]
keywords: [interactive soundness, sumcheck, retirement boundary]

At the retirement boundary use the larger of the two conditional costs, irrespective of 114 simultaneous tables.
-/
theorem finish (s : Finset (V F 6)) (endCase : Finish s) :
    bound (Q F) 54 s := by
  obtain ⟨e,t,verified,clear⟩ := endCase
  by_cases ok : ∀ b i, e b i = 0
  · exact (Nat.mul_le_mul_right _ (card_le_card (clear ok))).trans (sums t)
  · push Not at ok
    obtain ⟨b,i,hi⟩ := ok
    exact Nat.le_trans (onePlane (e b) i hi s (fun r h => verified r h b))
      (Nat.mul_le_mul_right _ (by decide : 6 ≤ 54))

abbrev Body (F : Type*) := V F 10 × V F 84 × V F 8 × V F 6

def Guards (s : Finset (Body F)) : Prop :=
  ∃ t : Play F 9 10, ∀ x, x ∉ roots t →
    ∃ (c : F) (d : V F 84), (d ≠ 0 ∨ c ≠ 0) ∧
      ∀ v, c + AffineBatch.form d v ≠ 0 →
        ∃ u : Play F 9 8, ∀ y, y ∉ roots u →
          Finish (sectionAt (sectionAt (sectionAt s x) v) y)

/--
id: F0539
from: [I0130, F0534, F0535, F0536, F0538]
keywords: [interactive soundness, sumcheck, guarded suffix]

The guarded 24-round reduction including the fresh down vector costs at most 217 field units.
-/
theorem body (s : Finset (Body F)) (g : Guards s) :
    bound (Q F) 217 s := by
  obtain ⟨t,first⟩ := g
  refine join s (roots t) (Q F) (10*9) (1+(8*9+54)) (sums t) ?_
  intro x hx
  obtain ⟨c,d,ne,late⟩ := first x hx
  refine join _ _ _ 1 (8*9+54) (affine c d ne) ?_
  intro v hv
  obtain ⟨u,endCase⟩ := late v (by simpa using hv)
  exact join _ _ _ (8*9) 54 (sums u) (fun y hy => finish _ (endCase y hy))

/--
id: F0540
from: [I0130, F0258, F0539]
keywords: [interactive soundness, sumcheck, entry error]

A 32-unit entry bound and guarded suffix on every other prefix give a 249-unit interactive bound.
-/
theorem whole (s : Finset (A × Body F)) (bad : Finset A)
    (initial : bound (Q F) 32 bad)
    (conditional : ∀ a, a ∉ bad → Guards (sectionAt s a)) :
    bound (Q F) 249 s :=
  join s bad _ 32 217 initial fun a ha => body _ (conditional a ha)

/--
id: F0541
from: [I0130, I0127, F0504]
keywords: [interactive soundness, sumcheck, challenge count]

Challenge vectors, sampled extension elements and application reduction bytes have different counts.
-/
theorem wire :
    (28*12+149+1001+1+156+1+38*9*23:ℕ)=9510 ∧
    (2+10+3+24+1:ℕ)=40 ∧
    (10+1024+10+10+24+9510+24+84:ℕ)=10696 ∧
    (38*9*21:ℕ)=7182 ∧
    (10*2+24*9+84+36+7182+156:ℕ)*16=123104 := by decide

/--
id: F0542
from: [I0130, F0540, F0541]
keywords: [interactive soundness, sumcheck, 120-bit budget]

The conditional single-run estimate fits 120 bits. Count full trials separately from individual queries.
-/
theorem margin :
    let p := (18446744073709551557:ℚ)
    let e := 249 / p^2 + 40 / 2^160
    e < 1 / 2^120 ∧ 1 / 2^120 < 2*e ∧
    10^6*e < 1 / 2^100 ∧ 2^21*e > 1 / 2^100 := by norm_num

end Akita.Suffix
