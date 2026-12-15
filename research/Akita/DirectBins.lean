import Akita.LateResidues
import Akita.Reciprocals
import Akita.PairedTrees

/-! I0220. Move the small rational tables into the two public
coefficient columns of the existing quadratic sumcheck. All input roots,
unshifted claims and decoded table columns precede the fresh batch. -/

namespace Akita.DirectBins
open Finset TreeEndpoints
noncomputable section
variable {F I J : Type*} [Field F]

def dot (s : Finset I) (w v : I → F) := ∑ a ∈ s, w a * v a

def fold (r : J → F) (e : F) (v : J → F) [Fintype J] := e + ∑ j, r j * v j

def column [Fintype J] (b : I → F) (r : J → F) (p : J → I → F) (i : I) :=
  fold r (b i) (fun j => p j i)

def table (s : Finset I) (c m : I → F) (μ : J → F) (p : J → I → F) (j : J) :=
  dot s (fun i => c i + μ j * m i) (p j)

/--
id: F1497
from: [I0220, F0753, F0959]
keywords: [raw fraction, input root, rational addition]

An input merge includes both denominators. It represents the sum of the two ratios exactly away from poles.
-/
theorem quotient (a b : F × F) (ha : a.2 ≠ 0) (hb : b.2 ≠ 0) :
    (join a b).2 ≠ 0 ∧ (join a b).1 / (join a b).2 = a.1/a.2 + b.1/b.2 := by
  refine ⟨mul_ne_zero ha hb, ?_⟩
  simp only [join]
  field_simp

/--
id: F1498
from: [I0220, F0959]
keywords: [pole exclusion, batch inversion, zero denominator]

A single nonzero product checks every public denominator, including cells with zero multiplicity.
-/
theorem away (s : Finset I) (key : I → F) (z : F) :
    (∏ a ∈ s, (z-key a)) ≠ 0 ↔ ∀ a ∈ s, z ≠ key a := by
  rw [prod_ne_zero_iff]
  simp only [sub_ne_zero]

/-- One inversion at the end of a forward product scan. -/
def sweep (x : F) : List F → F × List F
  | [] => (x⁻¹, [])
  | a::v =>
    let (b, w) := sweep (x*a) v
    (b*a, x*b::w)

/--
id: F1499
from: [I0220, F1498]
keywords: [batch inversion, prefix product, Montgomery trick, reciprocal column]

The reverse sweep recovers each separate inverse and the entering inverse, for any nonzero incoming product.
-/
theorem inverses (v : List F) (x : F) (hx : x ≠ 0) (nz : ∀ a ∈ v, a ≠ 0) :
    sweep x v = (x⁻¹, v.map (fun a => a⁻¹)) := by
  induction v generalizing x with
  | nil => rfl
  | cons a v ih =>
    have ha := nz a (by simp)
    have rest : ∀ b ∈ v, b ≠ 0 := fun b h => nz b (List.mem_cons_of_mem _ h)
    simp only [sweep, ih (x*a) (mul_ne_zero hx ha) rest, List.map_cons]
    have h1 : (x*a)⁻¹*a = x⁻¹ := by field_simp
    have h2 : x*(x*a)⁻¹ = a⁻¹ := by field_simp
    rw [h1, h2]

/--
id: F1500
from: [I0220, F0960]
keywords: [dot product, public coefficients, linearity, affine batch]

An arbitrary table evaluation commutes with a common linear combination of its coefficient columns.
-/
theorem commute [Fintype J] (s : Finset I) (w e : I → F) (r : J → F) (p : J → I → F) :
    dot s w (column e r p) = fold r (dot s w e) (fun j => dot s w (p j)) := by
  simp only [dot, column, fold, mul_add, mul_sum, sum_add_distrib]
  congr 1
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring

/--
id: F1501
from: [I0220, F0960, F1500]
keywords: [weighted lookup, fused sumcheck, public reciprocals, exponential claim]

Two linear columns encode the exponential and every rational table sum. The public reciprocal for copy j is p j.
-/
theorem contract [Fintype J] (s : Finset I) (c m e : I → F) (r μ : J → F) (p : J → I → F) :
    dot s c (column e r p) + dot s m (column 0 (fun j => r j * μ j) p) =
    fold r (dot s c e) (table s c m μ p) := by
  rw [commute, commute]
  have hz : dot s m 0 = 0 := by simp [dot]
  simp only [fold, hz, zero_add, add_assoc]
  congr 1
  rw [← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  simp only [table, dot, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F1502
from: [I0220, F0963, F1500]
keywords: [terminal evaluation, multilinear extension, bin authentication, two columns]

At the end of sumcheck the products use the two authenticated reads and the extensions of the public coefficients.
-/
theorem terminal [Fintype J] (s : Finset I) (w e : I → F) (r μ : J → F)
    (p : J → I → F) (a b : F) :
    a * dot s w (column e r p) + b * dot s w (column 0 (fun j => r j * μ j) p) =
    a * dot s w e + ∑ j, r j * dot s w (p j) * (a + μ j * b) := by
  rw [commute, commute]
  have hz : dot s w 0 = 0 := by simp [dot]
  simp only [fold, hz, zero_add, mul_add, mul_sum, add_assoc]
  congr 1
  rw [← sum_add_distrib]
  exact sum_congr rfl fun j _ => by ring

/--
id: F1503
from: [I0220, F0945, F1501]
keywords: [affine batch, simultaneous repair, uniform field, fixed claims]

Given a fixed error in the constant or any input ratio, the set passing the true sum has mass at most one field unit.
-/
theorem risk [Fintype J] [DecidableEq J] [Fintype F] (a b : F) (x y : J → F)
    (bad : a ≠ b ∨ ∃ j, x j ≠ y j) (s : Finset (J → F))
    (hit : ∀ r ∈ s, fold r a x = fold r b y) :
    Suffix.bound (Suffix.Q F) 1 s := by
  by_cases any : ∃ j, x j ≠ y j
  · obtain ⟨j,hj⟩ := any
    refine Reciprocals.affine (a-b) (fun i => x i - y i) j (sub_ne_zero.mpr hj) s ?_
    intro r hr
    have h := sub_eq_zero.mpr (hit r hr)
    simp only [fold] at h
    simp only [AffineBatch.form, LinearMap.coe_mk, AddHom.coe_mk, mul_sub, sum_sub_distrib]
    linear_combination h
  · push Not at any
    have eq : x = y := funext any
    have ne : a ≠ b := bad.resolve_right (by simp [eq])
    have empty : s = ∅ := eq_empty_iff_forall_notMem.mpr fun r hr =>
      ne (add_right_cancel (show a + ∑ j, r j * y j = b + ∑ j, r j * y j by
        simpa only [eq, fold] using hit r hr))
    simp [empty, Suffix.bound]

/--
id: F1504
from: [I0220, F1501, F1503]
keywords: [sumcheck continuation, dishonest reduction, input root, affine comparison]

If the discrepancy survives the new coefficients then the actual starting scalar is false for the true quadratic sum.
-/
theorem continuation [Fintype J] (s : Finset I) (c m e : I → F) (r μ : J → F)
    (p : J → I → F) (a : F) (roots : J → F)
    (bad : fold r a roots ≠ fold r (dot s c e) (table s c m μ p)) :
    fold r a roots ≠ dot s c (column e r p) + dot s m (column 0 (fun j => r j * μ j) p) := by
  rwa [contract]

/--
id: F1505
from: [I0220, F1497, F1502]
keywords: [reciprocal interpolation, weighted fraction, public terminal, rational evaluation]

A weighted fraction fold computes one reciprocal-column read without a vector of inverses.
-/
theorem weighted (t : F) (a b : F × F) (ha : a.2 ≠ 0) (hb : b.2 ≠ 0) :
    ((1-t)*a.1*b.2 + t*b.1*a.2)/(a.2*b.2) = (1-t)*(a.1/a.2) + t*(b.1/b.2) := by
  field_simp

/--
id: F1506
from: [I0220, F0962, F1502]
keywords: [reciprocal after interpolation, counterexample, public denominator]

At keys zero and one, pole three and coordinate two, an inverse of the interpolated denominator is wrong.
-/
theorem wrongOrder :
    (1-(2:ℚ)) * (3:ℚ)⁻¹ + 2*((3:ℚ)-1)⁻¹ ≠ ((3:ℚ)-2)⁻¹ := by norm_num

/--
id: F1507
from: [I0220, F0957, F1503]
keywords: [adaptive claim, affine cancellation, challenge order]

If both input ratios can change after the two batch coefficients, a nonzero error can cancel identically.
-/
theorem lateRoots (x y : F) (h : x ≠ 0 ∨ y ≠ 0) :
    (y ≠ 0 ∨ -x ≠ 0) ∧ x*y + y*(-x) = 0 := by
  exact ⟨h.elim (fun a => Or.inr (neg_ne_zero.mpr a)) Or.inl, by ring⟩

/--
id: F1508
from: [I0220, F1501, F1502, O0071]
keywords: [two points, fraction trees, packet length, application schedule]

Each removed depth-16 tree has 16 projections, 120 quadratic rounds, one final coordinate and 276 encoded elements.
-/
theorem delta :
    let n := 16
    let rounds := n*(n-1)/2
    let messages := 2 + (n-1) + 2*(rounds-(n-1)) + 3*(n-1) + 4
    2*(n+rounds+1) = 274 ∧ 2*messages*16 = 8832 ∧
      4898-274 = 4624 ∧ 218928-8832 = 210096 := by decide

end
end Akita.DirectBins
