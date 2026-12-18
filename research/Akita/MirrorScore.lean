import Akita.MirrorMix

/-! I0709. Two distance improvements against a common vector and
a pooled energy, with one product of linear forms per entry. -/
namespace Akita.MirrorScore
open Finset RowCheck MirrorSlots SignProducts MirrorMix
noncomputable section
variable {I J F : Type*} [Fintype I] [Fintype J] {n : ℕ} [Field F]

def left (A B h k : F) := A*h-(A+B)*k
def right (A B y h k : F) := (A+B)*(2*y-k)-A*h
def gate (A B y h k : F) := left A B h k*right A B y h k
def gain (y h : J → F) := ∑ j, h j*(2*y j-h j)
def energy (h : J → F) := ∑ j, (h j)^2

/--
id: F5205
from: [I0359, I0525, I0684, I0709, F2489, F4755, F5201, E05045, E05049]
keywords: [difference of squares, common reference, pooled energy, factored quadratic]

One product of two linear forms gives both improvements and the
mixed coefficient of the first energy. No division is needed.
-/
theorem factor (A B y h k : F) :
    gate A B y h k=combine A B (h*(2*y-h)) (k*(2*y-k))+h^2*(A*B) := by
  unfold gate left right combine
  ring

/--
id: F5206
from: [I0359, I0709, F5205, E05049]
keywords: [one row, paired gain, public targets, common energy]

Subtract both targets after the coordinate sum.
-/
theorem row (A B : F) (y h k : J → F) (u v : F) :
    (∑ j, gate A B (y j) (h j) (k j))-combine A B u v =
    combine A B (gain y h-u) (gain y k-v)+energy h*(A*B) := by
  simp only [factor,combine,gain,energy,sum_add_distrib,sum_sub_distrib,
    ← mul_sum,← sum_mul]
  ring

def charge (a : I → Row n) (y h k : I → J → F) (u v : I → F) (c : F) (r : Fin n → F) :=
  (∑ i, let A := eqWeight r (a i)
        let B := eqWeight r (SignProducts.flip (a i))
        (∑ j, gate A B (y i j) (h i j) (k i j))-combine A B (u i) (v i))-c*mass r

def exactData (y h k : I → J → F) (u v : I → F) (c : F) :=
  (∀ i, gain (y i) (h i)=u i ∧ gain (y i) (k i)=v i) ∧ (∑ i, energy (h i))=c

/--
id: F5207
from: [I0359, I0709, F2483, F5201, F5206, E05045, E05049]
keywords: [one product per entry, grouped gains, paired score, projected discrepancies]

Every group uses a single pooled energy independently of row count.
-/
theorem residual (a : I → Row n) (y h k : I → J → F) (u v : I → F) (c : F) (r : Fin n → F) :
    charge a y h k u v c r =
    test a (fun i => gain (y i) (h i)-u i) (fun i => gain (y i) (k i)-v i)
      ((∑ i, energy (h i))-c) r := by
  simp only [charge,row,SignProducts.uniform,sum_add_distrib,← sum_mul,test]
  ring

/--
id: F5208
from: [I0709, F5202, F5207, E05049]
keywords: [target equivalence, paired gains, one scalar]

The tested errors vanish simultaneously exactly at the advertised targets.
-/
theorem clear (y h k : I → J → F) (u v : I → F) (c : F) :
    MirrorTest.clear (fun i => gain (y i) (h i)-u i) (fun i => gain (y i) (k i)-v i)
      ((∑ i, energy (h i))-c) ↔ exactData y h k u v c := by
  simp only [MirrorTest.clear,exactData,sub_eq_zero]

/--
id: F5209
from: [I0709, F5204, F5207, F5208, E05049]
keywords: [honest products, projected identity, completeness]

Correct targets pass for every point.
-/
theorem honest (a : I → Row n) (y h k : I → J → F) (u v : I → F) (c : F)
    (ok : exactData y h k u v c) (r : Fin n → F) : charge a y h k u v c r=0 := by
  rw [residual]
  exact MirrorMix.complete a _ _ _ ((clear _ _ _ _ _ _).mpr ok) r

/--
id: F5210
from: [I0359, I0709, F5203, F5207, F5208, E05049]
keywords: [fixed input, alphabet bound, weighted inner product, two quadratic constraints]

Any fixed wrong targets pass on at most a 2n over alphabet size
fraction of a nonempty finite grid, including zero weights.
-/
theorem count [DecidableEq F] (two : (2:F)≠0) (hn : 0<n)
    (a : I → Row n) (ha : Function.Injective (addr a))
    (y h k : I → J → F) (u v : I → F) (c : F)
    (bad : ¬exactData y h k u v c) (S : Finset F) :
    #{r ∈ Fintype.piFinset (fun _ : Fin n => S) | charge a y h k u v c r=0} / (#S^n : ℚ≥0) ≤
    ((2*n : ℕ) : ℚ≥0) / #S := by
  simp only [residual]
  exact MirrorMix.count two hn a ha _ _ _ (mt (clear _ _ _ _ _ _).mp bad) S

end
end Akita.MirrorScore
