import Akita.DigitTree
import Mathlib.LinearAlgebra.Lagrange
import Mathlib.Tactic.LinearCombination

/-! A range check and an arbitrary read with two virtual columns.
Polynomial division is by the public low half of the range product. -/

namespace Akita.HalfTree
open Polynomial DigitTree
open Finset hiding image

abbrev J := Fin 8
variable {F : Type*} [Field F] {p : ℕ}

noncomputable def half (S : Finset J) : F[X] :=
  Lagrange.nodal S (node : J → F)

def read (a b : F[X]) (x : F) := a.eval (image x) + x * b.eval (image x)

/--
id: F0109
from: [I0069, F0103]
keywords: [4-bit lookup, polynomial decomposition, signed nibble range]

The two four-factor products check the complete signed nibble.
-/
theorem range_iff (S : Finset J) (x : F) :
    (half S).eval (image x) * (half Sᶜ).eval (image x) = 0 ↔ legal 8 x := by
  let f : Table 8 F := fun _ _ => 0
  rw [← membership 1 x one_ne_zero f]
  unfold half
  rw [Lagrange.eval_nodal, Lagrange.eval_nodal, prod_mul_prod_compl]
  simp [query, coeff_zero_eq_eval_zero, eval_prod, factor]

variable [CharP F p]

private theorem injective (hp : 16 ≤ p) : Function.Injective (node : J → F) := by
  intro j i eq
  by_contra n
  have h : (delta j : F) ≠ 0 := distinct hp j
  exact (prod_ne_zero_iff.mp h i (mem_erase.mpr ⟨Ne.symm n, mem_univ _⟩)) (sub_eq_zero.mpr eq)

/--
id: F0110
from: [I0068, I0069, F0105, F0106]
keywords: [4-bit lookup, polynomial decomposition, 16-key interpolation, LUT]

Any 16-key table is a pair of polynomials of degree at most seven
in s, even when the table is unrelated to the numeric order of the keys.
-/
theorem interpolate (hp : 16 ≤ p) (f : Table 8 F) :
    ∃ a b : F[X], a.natDegree ≤ 7 ∧ b.natDegree ≤ 7 ∧
      ∀ j s, read a b (value j s) = f j s := by
  let u (j : J) := (((j.val:F) + 1)*f j true + j.val*f j false) / (j.val + j.val + 1 : F)
  let v (j : J) := (f j true - f j false) / (j.val + j.val + 1 : F)
  let poly := Lagrange.interpolate univ (node : J → F)
  have small (g : J → F) : (poly g).natDegree ≤ 7 := by
    apply natDegree_le_iff_degree_le.mpr
    simpa [J] using Lagrange.degree_interpolate_le g
      ((injective (F := F) hp).injOn (s := (univ : Finset J)))
  refine ⟨poly u, poly v, small _, small _, ?_⟩
  intro j s
  have den : (j.val:F) + j.val + 1 ≠ 0 := by
    intro e
    have ne := CharP.natCast_injOn_Iio F p (show j.val+j.val+1 < p by omega)
      (show 0 < p by omega) (by simpa using e)
    omega
  have atRoot : image (value j s : F) = node j := by
    cases s <;> simp [node, image, value]
    ring
  have ev (g : J → F) : (poly g).eval (node j) = g j :=
    Lagrange.eval_interpolate_at_node _ (injective hp).injOn (mem_univ _)
  unfold read
  rw [atRoot, ev, ev]
  dsimp [u,v]
  rw [← mul_div_assoc, ← add_div]
  apply (div_eq_iff den).mpr
  cases s <;> simp only [value, Bool.false_eq_true, ↓reduceIte] <;> ring

private theorem cut (S : Finset J) (size : S.card = 4) (a : F[X]) (h : a.natDegree ≤ 7) :
    (a %ₘ half S).natDegree ≤ 3 ∧ (a /ₘ half S).natDegree ≤ 3 := by
  have hm : (half S : F[X]).Monic := Lagrange.nodal_monic
  have hd : (half S : F[X]).natDegree = 4 := by rw [half, Lagrange.natDegree_nodal, size]
  have ne : (half S : F[X]) ≠ 1 := fun e => by rw [e, natDegree_one] at hd; contradiction
  have lo := natDegree_modByMonic_lt a hm ne
  rw [hd] at lo
  rw [natDegree_divByMonic a hm, hd]
  omega

/--
id: F0111
from: [I0069, F0110]
keywords: [4-bit lookup, polynomial decomposition, quotient and remainder]

Split each component into its remainder and quotient. The identity
holds for arbitrary field inputs, before a range claim has been accepted.
-/
theorem divide (S : Finset J) (a b : F[X]) (x : F) :
    read a b x = read (a %ₘ half S) (b %ₘ half S) x +
      (half S).eval (image x) * read (a /ₘ half S) (b /ₘ half S) x := by
  have eq (p : F[X]) :
      (p %ₘ half S).eval (image x) + (half S).eval (image x) * (p /ₘ half S).eval (image x) =
      p.eval (image x) := by rw [← eval_mul, ← eval_add, modByMonic_add_div]
  unfold read
  linear_combination -(eq a) - x * eq b

/--
id: F0112
from: [I0069, F0109, F0110, F0111]
keywords: [4-bit lookup, polynomial decomposition, fused columns]

The two columns A and W B + Q plus one scalar remainder suffice.
Every polynomial in R and Q is cubic in s or lower.
-/
theorem fused (hp : 16 ≤ p) (f : Table 8 F) (S : Finset J) (size : S.card = 4) :
    ∃ a b c d : F[X],
    a.natDegree ≤ 3 ∧ b.natDegree ≤ 3 ∧ c.natDegree ≤ 3 ∧ d.natDegree ≤ 3 ∧
    ∀ j s w, let x : F := value j s
             read a b x + (half S).eval (image x) *
               (w * (half Sᶜ).eval (image x) + read c d x) = f j s := by
  obtain ⟨u,v,hu,hv,rep⟩ := interpolate hp f
  have cu := cut S size u hu
  have cv := cut S size v hv
  refine ⟨u %ₘ half S, v %ₘ half S, u /ₘ half S, v /ₘ half S, cu.1, cv.1, cu.2, cv.2, ?_⟩
  intro j s w x
  have z := (range_iff S x).mpr ⟨j,s,rfl⟩
  rw [← rep j s, divide S u v]
  change _ = read _ _ x + (half S).eval (image x) * read _ _ x
  linear_combination w * z

/--
id: F0113
from: [I0069, F0109, F0112]
keywords: [4-bit lookup, polynomial decomposition, row mixing]

A nonzero range error cannot give the same mixed answer for two row weights.
-/
theorem range_from_two (S : Finset J) (x q r y u v : F) (ne : u ≠ v)
    (hu : r + (half S).eval (image x) * (u * (half Sᶜ).eval (image x) + q) = y)
    (hv : r + (half S).eval (image x) * (v * (half Sᶜ).eval (image x) + q) = y) :
    legal 8 x := by
  apply (range_iff S x).mp
  apply (mul_eq_zero.mp (show (u-v) * ((half S).eval (image x) *
    (half Sᶜ).eval (image x)) = 0 by linear_combination hu - hv)).resolve_left
  exact sub_ne_zero.mpr ne

end Akita.HalfTree
