import Akita.IntegerImage
import Akita.MixedOrbits
import Mathlib.Data.Fintype.EquivFin

/-! I0303. Holding a known source fixed before applying the ordinary
outer transformation. A digit may be distributed over equal scales. -/
namespace Akita.DerivedCommitment
open Finset IntegerImage
noncomputable section
variable {I J B H K C G E P V S : Type*} [Fintype J]

/--
id: F2126
from: [I0303, F2114, E02440]
keywords: [integer matrix factorization, public digit, linear reconstruction, row expansion]

Reconstruct any product from public input digits and a linear decoding
of the expanded outputs. The weights can change at every coefficient.
-/
theorem decode [Fintype B] [Fintype H]
    (w : I → J → ℤ) (v : (I × H) → (J × B) → ℤ)
    (a : H → ℤ) (b : B → ℤ) (u : (J × B) → ℤ)
    (ok : ∀ i j r, ∑ h, a h * v (i,h) (j,r) = w i j * b r) (i : I) :
    (∑ h, a h * product v u (i,h)) =
      product w (fun j => ∑ r, b r * u (j,r)) i := by
  simp only [product, mul_sum]
  rw [sum_comm, Fintype.sum_prod_type]
  refine sum_congr rfl fun j _ => sum_congr rfl fun r _ => ?_
  simp only [← mul_assoc, ← sum_mul, ok]

/--
id: F2127
from: [I0303, F2116, E02441]
keywords: [feature alphabet, exact extrema, independent input, signed radix]

On a product alphabet, bounds attained independently per feature
characterize the entire admissible interval exactly.
-/
theorem extrema (allow : J → E → Prop) (f : J → E → ℤ) (l h : J → E)
    (lo : ∀ j, allow j (l j)) (hi : ∀ j, allow j (h j))
    (bounds : ∀ j u, allow j u → f j (l j) ≤ f j u ∧ f j u ≤ f j (h j))
    (L U : ℤ) :
    (∀ x : J → E, (∀ j, allow j (x j)) → L ≤ ∑ j, f j (x j) ∧ (∑ j, f j (x j)) ≤ U) ↔
      L ≤ ∑ j, f j (l j) ∧ (∑ j, f j (h j)) ≤ U := by
  constructor
  · intro ok
    exact ⟨(ok l lo).1,(ok h hi).2⟩
  · rintro ⟨a,b⟩ x hx
    exact ⟨a.trans (sum_le_sum fun j _ => (bounds j _ (hx j)).1),
      (sum_le_sum fun j _ => (bounds j _ (hx j)).2).trans b⟩

/--
id: F2128
from: [I0303, F2116, E02441]
keywords: [signed digit box, independent signs, absolute row sum, exact capacity]

For independent signed entries the absolute row sum bound is attained.
-/
theorem box (w : J → ℤ) (c M : ℤ) (hc : 0 ≤ c) :
    (∀ x : J → ℤ, (∀ j, |x j| ≤ c) → |∑ j, w j * x j| ≤ M) ↔
      (∑ j, |w j|) * c ≤ M := by
  constructor
  · intro ok
    let x := fun j => if w j < 0 then -c else c
    have h := ok x (fun j => by unfold x; split <;> simp [abs_of_nonneg hc])
    have eq : ∑ j, w j * x j = (∑ j, |w j|) * c := by
      rw [sum_mul]
      refine sum_congr rfl fun j _ => ?_
      unfold x
      split
      · rename_i lt
        rw [abs_of_neg lt, mul_neg, neg_mul]
      · rename_i ge
        rw [abs_of_nonneg (le_of_not_gt ge)]
    rw [eq] at h
    exact (le_abs_self _).trans h
  · intro ok x hx
    rw [sum_mul] at ok
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun j _ => ?_).trans ok)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (hx j) (abs_nonneg _)

/--
id: F2129
from: [I0303, F2128, E02441]
keywords: [signed partition, exact number of planes, copy capacity, integer weights]

A coefficient may be split across copies of one decoding scale.
Assign each unit of magnitude to a distinct slot in a rectangular grid.
-/
theorem copies (w : J → ℤ) (k n : ℕ) :
    (∃ v : Fin k → J → ℤ, (∀ j, ∑ i, v i j = w j) ∧
      (∀ i, ∑ j, |v i j| ≤ (n:ℤ))) ↔ ∑ j, |w j| ≤ (k:ℤ)*n := by
  classical
  constructor
  · rintro ⟨v,h,b⟩
    calc
      _ ≤ ∑ j, ∑ i, |v i j| := sum_le_sum fun j _ => by rw [← h j]; exact abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i : Fin k, (n:ℤ) := by rw [sum_comm]; exact sum_le_sum fun i _ => b i
      _ = _ := by simp
  · intro bound
    let U := Σ j, Fin (w j).natAbs
    have size : Fintype.card U ≤ Fintype.card (Fin k × Fin n) := by
      simp only [U, Fintype.card_sigma, Fintype.card_fin, Fintype.card_prod]
      exact_mod_cast (show (∑ j, ((w j).natAbs:ℤ)) ≤ (k:ℤ)*n by simpa using bound)
    obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le size
    let s := fun j => if w j < 0 then (-1:ℤ) else 1
    let v := fun i j => ∑ b : Fin (w j).natAbs, if (e ⟨j,b⟩).1 = i then s j else 0
    refine ⟨v,fun j => ?_,fun i => ?_⟩
    · unfold v
      rw [sum_comm]
      by_cases hw : w j < 0
      · simp [s,hw,abs_of_neg hw]
      · simp [s,hw,abs_of_nonneg (le_of_not_gt hw)]
    · let f := fun z : Fin k × Fin n => if z.1 = i then (1:ℤ) else 0
      calc
        _ ≤ ∑ j, ∑ b : Fin (w j).natAbs, f (e ⟨j,b⟩) := by
          refine sum_le_sum fun j _ => (abs_sum_le_sum_abs _ _).trans ?_
          refine sum_le_sum fun b _ => ?_
          by_cases a : (e ⟨j,b⟩).1=i
          · by_cases hw : w j < 0 <;> simp [f,s,a,hw]
          · simp [f,a]
        _ = ∑ u : U, f (e u) := (Fintype.sum_sigma (fun u : (Σ j, Fin (w j).natAbs) => f (e u))).symm
        _ = ∑ v ∈ univ.image e, f v := (sum_image e.injective.injOn).symm
        _ ≤ ∑ v, f v := sum_le_sum_of_subset_of_nonneg (subset_univ _)
          fun _ _ _ => by unfold f; split <;> simp
        _ = n := by rw [Fintype.sum_prod_type, sum_comm]; simp [f]

/--
id: F2130
from: [I0303, F2114, E02439]
keywords: [known commitment, public input, input image, outer decomposition]

Even for a nonlinear outer map, the table produced by the public
coefficients has exactly the same commitment as the reconstructed image.
-/
theorem ordinary [AddCommGroup G] (A : (I → ℤ) →+ G) (outer : G → C)
    (w : I → J → ℤ) (x : J → ℤ) :
    outer (online A w x) = outer (A (product w x)) := by rw [push]

/--
id: F2131
from: [I0303, F2083, F2105, E02442]
keywords: [subring linearity, public selector, aligned image, outer decomposition]

A ring-valued selector on aligned blocks can use the same ordinary
outer transformation after the inner images have been combined.
-/
theorem ringImage {R X Y : Type*} [CommRing R] [AddCommGroup X] [Module R X]
    [AddCommGroup Y] [Module R Y] (A : X →ₗ[R] Y) (outer : Y → C)
    (w : J → X) (s : J → R) :
    outer (∑ j, s j • A (w j)) = outer (A (∑ j, s j • w j)) := by
  simp [map_sum, map_smul]

/--
id: F2132
from: [I0303, E00545, E00552, E02442]
keywords: [evaluation binding, known polynomial, honest opening, paired acceptance]

For a fixed public commitment and point, a wrong accepted answer
gives either two proofs with unequal values or no available honest
opening there. This statement does not construct the honest proof.
-/
theorem pair (accept : C → P → V → S → Prop) (target sent : C) (p : P)
    (v u : V) (proof : S) (eq : sent = target)
    (pass : accept sent p u proof) (bad : u ≠ v) :
    (∃ a b : V, ∃ s t : S, a ≠ b ∧ accept target p a s ∧ accept target p b t) ∨
      ¬∃ s, accept target p v s := by
  classical
  subst sent
  by_cases h : ∃ s, accept target p v s
  · obtain ⟨s,ok⟩ := h
    exact Or.inl ⟨u,v,proof,s,bad,pass,ok⟩
  · exact Or.inr h

/--
id: F2133
from: [I0303, F2130, F2132, E02442]
keywords: [derived table, binding reduction, public coefficients, commitment consistency]

A supplied image, an accepted bad evaluation and an actual honest
opening produce a pair for the same polynomial statement.
-/
theorem mismatch [AddCommGroup G] (A : (I → ℤ) →+ G) (outer : G → C)
    (w : I → J → ℤ) (x : J → ℤ) (val : (I → ℤ) → P → V)
    (accept : C → P → V → S → Prop) (p : P) (sent : G) (u : V) (a b : S)
    (image : sent = online A w x)
    (pass : accept (outer sent) p u a)
    (bad : u ≠ val (product w x) p)
    (honest : accept (outer (A (product w x))) p (val (product w x) p) b) :
    ∃ v v' : V, ∃ s t : S, v ≠ v' ∧ accept (outer sent) p v s ∧ accept (outer sent) p v' t := by
  have eq := congrArg outer image
  rw [ordinary A outer w x] at eq
  exact ⟨u,_,a,b,bad,pass,by rw [eq]; exact honest⟩

/--
id: F2134
from: [I0303, I0171, F2132, E02442]
keywords: [companion commitment, batch verification, statement mismatch]

A second accepted standalone statement need not extend to the
adversary's fixed batch in an arbitrary verification relation.
-/
theorem companion :
    ∃ alone : Bool → Prop, ∃ batch : Bool → Bool → Prop,
      alone true ∧ batch false false ∧ (¬∃ u, batch true u) ∧
      (∀ a b c d, batch a b → batch c d → a=c) := by
  refine ⟨fun _ => True, fun x y => x=false ∧ y=false, trivial, ⟨rfl,rfl⟩, ?_, ?_⟩
  · rintro ⟨u,h,_⟩
    contradiction
  · intro a b c d h g
    exact h.1.trans g.1.symm

end
end Akita.DerivedCommitment
