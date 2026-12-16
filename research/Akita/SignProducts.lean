import Akita.AffineCopies
import Akita.Scaled

/-! I0359. Four sign constraints and two signed products per gate.
The source may contain arbitrary field elements. -/
namespace Akita.SignProducts
open MvPolynomial RowCheck Finset
noncomputable section
variable {F : Type*} [Field F] {n d : ℕ}

def flip (i : Row n) : Row n := fun j => !(i j)
def mass (r : Fin n → F) := ∏ k, r k*(1-r k)

/--
id: F2483
from: [I0359, F0115, F0171, E02647]
keywords: [complement, equality weights, uniform product, no inversion]

Every matched pair has the same product at any point. -/
theorem uniform (i : Row n) (r : Fin n → F) :
    eqWeight r i * eqWeight r (flip i) = mass r := by
  unfold eqWeight mass
  rw [← prod_mul_distrib]
  exact prod_congr rfl fun j _ => by cases h : i j <;> simp [flip,h,mul_comm]

def chi (i : Row n) : MvPolynomial (Fin n) F :=
  ∏ j, if i j then X j else 1-X j

def diff (e : Row n → F) (c : F) : MvPolynomial (Fin n) F :=
  (∑ i, C (e i) * (chi i)^2) + C c * ∏ j, X j*(1-X j)

/--
id: F2484
from: [I0359, F0115, F2483, E02647]
keywords: [diagonal errors, matched products, polynomial fingerprint]

The extra scalar uses the common mass even at zero coordinates. -/
theorem evaluate (e : Row n → F) (c : F) (r : Fin n → F) :
    eval r (diff e c) = (∑ i, e i * (eqWeight r i)^2) + c * mass r := by
  simp [diff,chi,eqWeight,mass,map_prod,apply_ite (eval r)]

/--
id: F2485
from: [I0359, F0116, F0171, F2484, E02647]
keywords: [Boolean isolation, quadratic test, independent signs, product error]

Every Boolean point isolates one square. A non-Boolean point
in all coordinates detects a lone product discrepancy. -/
theorem nonzero (two : (2:F)≠0) (hn : 0<n) (e : Row n → F) (c : F)
    (bad : (∃ i, e i≠0) ∨ c≠0) : diff e c ≠ 0 := by
  intro zero
  have exactRow (i : Row n) : e i=0 := by
    let r : Fin n → F := fun k => if i k then 1 else 0
    have vanish : mass r=0 := by
      apply prod_eq_zero (mem_univ ⟨0,hn⟩)
      simp only [r]
      split <;> simp
    have h := evaluate e c r
    rw [zero,map_zero,vanish] at h
    simpa [r,corner,ite_pow] using h.symm
  have h := evaluate e c (fun _ => 2)
  rw [zero,map_zero] at h
  have pos : mass (fun _ : Fin n => (2:F)) ≠ 0 := by
    refine prod_ne_zero_iff.mpr fun _ _ => mul_ne_zero two ?_
    intro h
    apply one_ne_zero (α:=F)
    linear_combination -h
  exact bad.elim (fun ⟨i,hb⟩ => hb (exactRow i)) (fun ne =>
    mul_ne_zero ne pos (by simpa [exactRow] using h.symm))

/--
id: F2486
from: [I0359, F0117, F2484, E02647]
keywords: [equality weights, total degree, squared selector]

The mask and every diagonal term have total degree at most 2n. -/
theorem degree (e : Row n → F) (c : F) : (diff e c).totalDegree ≤ 2*n := by
  unfold diff
  refine (totalDegree_add _ _).trans (max_le ?_ ?_)
  · refine (totalDegree_finset_sum _ _).trans (Finset.sup_le fun i _ => ?_)
    refine (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C,zero_add]
    refine (totalDegree_pow _ _).trans (Nat.mul_le_mul_left _ ?_)
    unfold chi
    refine (totalDegree_finset_prod _ _).trans ?_
    calc
      _ ≤ ∑ _ : Fin n, 1 := by
        apply sum_le_sum
        intro k _
        split
        · simp
        exact (totalDegree_sub _ _).trans (by simp)
      _ = n := by simp
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_C,zero_add]
  refine (totalDegree_finset_prod _ _).trans ?_
  calc
    _ ≤ ∑ _ : Fin n, 2 := by
      refine sum_le_sum fun j _ => (totalDegree_mul _ _).trans ?_
      exact (Nat.add_le_add_left (totalDegree_sub _ _) _).trans (by simp)
    _ = 2*n := by simp [mul_comm]

/--
id: F2487
from: [I0359, F0118, F2484, F2485, F2486, E02647]
keywords: [Schwartz-Zippel, sign test, fixed errors, quadratic projection]

One error bound covers all sign errors and the matched scalar. -/
theorem risk [DecidableEq F] (two : (2:F)≠0) (hn : 0<n) (e : Row n → F) (c : F)
    (bad : (∃ i, e i≠0) ∨ c≠0) (S : Finset F) :
    #{r ∈ Fintype.piFinset (fun _ : Fin n => S) |
      (∑ i, e i*(eqWeight r i)^2)+c*mass r=0} / (#S^n : ℚ≥0) ≤
      ((2*n : ℕ) : ℚ≥0) / #S := by
  have h := schwartz_zippel_totalDegree (nonzero two hn e c bad) S
  simp only [evaluate] at h
  exact h.trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr (degree e c)) (by positivity))

abbrev Slot (d : ℕ) := Row d × Bool × Bool

def layout (d : ℕ) : Slot d ≃ Row (d+2) where
  toFun := fun ⟨i,b,c⟩ => Fin.cons (b ^^ c) (Fin.cons c (fun k => i k ^^ c))
  invFun := fun t => (fun k => t k.succ.succ ^^ t (Fin.succ 0),t 0 ^^ t (Fin.succ 0),t (Fin.succ 0))
  left_inv := by
    rintro ⟨i,b,c⟩
    simp
  right_inv := by
    intro t
    funext k
    cases k using Fin.cases with
    | zero => simp
    | succ k =>
      cases k using Fin.cases with
      | zero => simp
      | succ => simp

/--
id: F2488
from: [I0359, F2483, E02647]
keywords: [address bijection, bit complement, physical product pairs]

The last tag selects the opposite endpoint of a matched pair. -/
theorem opposite (i : Row d) (b : Bool) :
    layout d (i,b,true) = flip (layout d (i,b,false)) := by
  funext k
  cases k using Fin.cases with
  | zero => simp [layout,flip]
  | succ k => cases k using Fin.cases <;> simp [layout,flip]

def val (r : Fin (d+2) → F) (x : Slot d → F) (i : Row d) (b c : Bool) :=
  eqWeight r (layout d (i,b,c)) * x (i,b,c)
def gate (r : Fin (d+2) → F) (x : Slot d → F) (i : Row d) :=
  let a := val r x i false false + val r x i false true
  let b := val r x i true false - val r x i true true
  (a+b)*(a-b)
def diag (r : Fin (d+2) → F) (g : Slot d → F) (j : Slot d) :=
  (if j.2.1 then -g j else g j)*(eqWeight r (layout d j))^2
def err (x g : Slot d → F) (t : Row (d+2)) :=
  let j := (layout d).symm t
  if j.2.1 then -(x j^2-g j) else x j^2-g j

/--
id: F2489
from: [I0359, F2003, F2483, F2484, F2488, E02646, E02647]
keywords: [one product, four signs, two pairs, difference of squares, public offset]

The discrepancy of the actual gates has the tested polynomial
for all field inputs, without using a Booleanity premise. -/
theorem residual (x g : Slot d → F) (T : F) (r : Fin (d+2) → F) :
    (∑ i, gate r x i) - (∑ j, diag r g j) - 2*T*mass r =
      eval r (diff (err x g) (2*((∑ j : Row d × Bool,
        x (j.1,j.2,false)*x (j.1,j.2,true))-T))) := by
  rw [evaluate,← Equiv.sum_comp (layout d)]
  simp only [Fintype.sum_prod_type,Fintype.sum_bool,err,Equiv.symm_apply_apply,
    diag,gate,val,if_false,if_true,Bool.false_eq_true]
  have pair (i : Row d) (b : Bool) :
      eqWeight r (layout d (i,b,false))*eqWeight r (layout d (i,b,true))=mass r := by
    rw [opposite,uniform]
  rw [mul_sub,sub_mul,← add_sub_assoc,sub_left_inj]
  rw [mul_sum,sum_mul,← sum_add_distrib,← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  linear_combination
    2*x (i,false,false)*x (i,false,true)*pair i false +
    2*x (i,true,false)*x (i,true,true)*pair i true

/--
id: F2490
from: [I0359, F0154, F2485, F2489, E02647]
keywords: [scaled signed source, bitness, nonzero coefficient, affine decoding]

Each nonzero scale preserves the exact Boolean test. -/
theorem boolean (two : (2:F)≠0) (a y : F) (ha : a≠0) :
    (a*(2*y-1))^2=a^2 ↔ y=0 ∨ y=1 := by
  rw [mul_pow]
  have e : a^2*(2*y-1)^2=a^2 ↔ (2*y-1)^2=1 := by
    constructor
    · exact fun h => mul_left_cancel₀ (pow_ne_zero 2 ha) (by rw [h,mul_one])
    · intro h
      rw [h,mul_one]
  rw [e]
  rw [(Scaled.bit_iff two _ y rfl).1, mul_eq_zero,sub_eq_zero]

end
end Akita.SignProducts
