import Akita.StrictAlternative

/-! I0682. Matching aggregate inputs for finite families of cells. -/
namespace Akita.CellBalance
open Finset
variable {I V : Type} [Fintype I] [Fintype V]

def balanced (A : I → V → ℚ) (L U : I → ℚ) :=
  ∀ p q : I → ℚ, (∀ i, 0 ≤ p i) → (∀ i, 0 ≤ q i) →
    (∀ v, ∑ i, p i*A i v = ∑ i, q i*A i v) →
    (∑ i, q i*U i) ≤ ∑ i, p i*L i → (∀ i, p i=0) ∧ ∀ i, q i=0

def rows (A : I → V → ℚ) : I ⊕ I → V → ℚ
  | .inl i, v => -A i v
  | .inr i, v => A i v

def costs (L U : I → ℚ) : I ⊕ I → ℚ
  | .inl i => -L i
  | .inr i => U i

def inside (A : I → V → ℚ) (L U : I → ℚ) (z : V → ℚ) :=
  ∀ i, L i ≤ ∑ v, z v*A i v ∧ (∑ v, z v*A i v) < U i

omit [Fintype V] in
/--
id: F4731
from: [I0331, I0682, F2331, F2332, F2333, F4730, E04812]
keywords: [paired cells, equal totals, nonnegative certificate, strict inequalities]

A positive dependence of the two signed families is exactly a
pair of nonnegative mixtures with identical aggregate inputs.
-/
theorem split (A : I → V → ℚ) (L U : I → ℚ) :
    StrictAlternative.clear (rows A) (costs L U) ↔ balanced A L U := by
  constructor
  · intro h p q hp hq eq fail
    have z : ∀ r, Sum.elim p q r = 0 := by
      apply h
      · rintro (i|i)
        · exact hp i
        · exact hq i
      · intro v
        simp [Fintype.sum_sum_type,rows,mul_neg,sum_neg_distrib,eq v]
      · simp only [Fintype.sum_sum_type,Sum.elim_inl,Sum.elim_inr,costs,mul_neg,sum_neg_distrib]
        linarith only [fail]
    exact ⟨fun i => z (.inl i),fun i => z (.inr i)⟩
  · intro h w nn eq cost
    simp only [Fintype.sum_sum_type,rows,costs,mul_neg,sum_neg_distrib] at eq cost
    obtain ⟨p,q⟩ := h (fun i => w (.inl i)) (fun i => w (.inr i))
      (fun _ => nn _) (fun _ => nn _) (fun v => by linarith only [eq v])
      (by linarith only [cost])
    rintro (i|i)
    · exact p i
    · exact q i

/--
id: F4732
from: [I0682, F4730, F4731, E04812]
keywords: [open cells, shared linear correction, balanced totals, rational grid]

An open system of two-sided bounds admits a common rational
linear correction iff no pair of balanced mixtures obstructs it.
-/
theorem interior (A : I → V → ℚ) (L U : I → ℚ) :
    (∃ z : V → ℚ, ∀ i, L i < ∑ v, z v*A i v ∧ (∑ v, z v*A i v) < U i) ↔
      balanced A L U := by
  rw [← split,← StrictAlternative.strict]
  refine exists_congr fun z => ⟨?_,?_⟩
  · intro ok
    rintro (i|i)
    · simpa [rows,costs,mul_neg,sum_neg_distrib] using (ok i).1
    · exact (ok i).2
  · intro h i
    exact ⟨by simpa [rows,costs,mul_neg,sum_neg_distrib] using h (.inl i),h (.inr i)⟩

/--
id: F4733
from: [I0669, I0682, F4577, F4732, E04748, E04812]
keywords: [positive direction, half-open cells, tie convention, uniform slack]

Any common direction strictly increasing all reads turns a
finite half-open feasible family into a strictly feasible one.
No nonnegativity of the individual coordinates is required.
-/
theorem push (A : I → V → ℚ) (L U : I → ℚ) (dir z : V → ℚ)
    (rise : ∀ i, 0 < ∑ v, dir v*A i v) (ok : inside A L U z) :
    ∃ y : V → ℚ, ∀ i, L i < ∑ v, y v*A i v ∧ (∑ v, y v*A i v) < U i := by
  classical
  by_cases ne : Nonempty I
  · let a (i : I) := ∑ v, dir v*A i v
    let slack (i : I) := (U i - ∑ v, z v*A i v)/a i
    obtain ⟨i,_,best⟩ := exists_min_image univ slack univ_nonempty
    have p : 0 < slack i := div_pos (sub_pos.mpr (ok i).2) (rise i)
    let t := slack i/2
    have pt : 0 < t := by unfold t; linarith
    refine ⟨fun v => z v+t*dir v, fun j => ?_⟩
    have bound : t < slack j := (show t < slack i by unfold t; linarith).trans_le
      (best j (mem_univ _))
    have hi := (lt_div_iff₀ (rise j)).mp bound
    simp only [add_mul,mul_assoc,sum_add_distrib,← mul_sum]
    constructor <;> linarith only [(ok j).1,hi,mul_pos pt (rise j)]
  · exact ⟨z,fun i => (ne ⟨i⟩).elim⟩

/--
id: F4734
from: [I0331, I0669, I0682, F2333, F4579, F4732, F4733, E04812]
keywords: [aggregate response, half-open interval, affine correction, rational certificate]

For a finite family with a common increasing direction the
balanced-pair criterion is exact even with an inclusive lower end.
-/
theorem alternative (A : I → V → ℚ) (L U : I → ℚ) (dir : V → ℚ)
    (rise : ∀ i, 0 < ∑ v, dir v*A i v) :
    (∃ z : V → ℚ, inside A L U z) ↔ balanced A L U := by
  rw [← interior]
  constructor
  · rintro ⟨z,h⟩
    exact push _ _ _ _ _ rise h
  · rintro ⟨z,h⟩
    exact ⟨z,fun i => ⟨(h i).1.le,(h i).2⟩⟩

end Akita.CellBalance
