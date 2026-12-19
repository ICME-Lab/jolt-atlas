import Akita.Q4SlotPay

/-! I0810. Transposing the history part of all five occurrences.
The same rule works for arbitrary repetitions of a given site. -/
namespace Akita.Q4HistoryPay
open Q4Field Q4State Q4Packing Q4Overlay Q4Late Q4Bags Q4Rational Finset
  EntryPrices RowCheck
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096

abbrev U := Q4Packing.Head × Q4Packing.Time
abbrev Charge := History →ₗ[E] E
def spike (i : U) : History := fun g t j => if i=(g,⟨t,j⟩) then 1 else 0
def atHistory (i : U) : Charge where
  toFun s := s i.1 i.2.1 i.2.2
  map_add' _ _ := rfl
  map_smul' _ _ := rfl
def select : Q4Packing.Site → Charge
  | .inl _ => 0
  | .inr i => atHistory i
def impact : Place → Charge
  | .site i => select (locate.symm i)
  | _ => 0

/--
id: F6666
from: [I0810, F6101, F6657]
keywords: [inclusive time, dependent product, basis, history weights]

Every causal array, including the full diagonal, has this
expansion. No bilinear representability of the array is needed.
-/
theorem expand (s : History) : (∑ i : U, atHistory i s • spike i)=s := by
  funext g t j
  simp only [sum_apply,Pi.smul_apply,smul_eq_mul,spike,mul_ite,mul_one,mul_zero,
    sum_ite_eq',mem_univ,if_true]
  rfl

variable {n : ℕ} (a : Candidate n)
def scores : History := fun g t j => inc (score a g t.val j)
def price (m : Charge) : History := fun g t j => -m (spike (g,⟨t,j⟩))

/--
id: F6667
from: [I0810, F6101, F6666]
keywords: [negative transpose, coefficient selection, causal sum]

The negative transpose cancels the entire scalar score
contribution. The lane weights are irrelevant here.
-/
theorem cancel (v : Weights) (m : Charge) (h : v.key=price m) :
    m (scores a) + causal a v=0 := by
  rw [← expand (scores a),map_sum,Fintype.sum_prod_type,causal,h]
  simp only [Fintype.sum_sigma,map_smul,smul_eq_mul,price,neg_mul,sum_neg_distrib]
  rw [← sub_eq_add_neg]
  apply sub_eq_zero.mpr
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ =>
    sum_congr rfl fun _ _ => mul_comm _ _

variable {Ω : Type*} (c : Q4Late.Tape Ω) (w : Ω)
def push (j : Slab) : Charge :=
  ∑ i, eqWeight ((c.f j).x w) i • impact ((c.f j).index i)
def all : Charge := ∑ j, c.x.get w (Fin.castAdd 2 j) • push c w j

/--
id: F6668
from: [I0810, F6190, F6349, F6666]
keywords: [arbitrary suffixes, leaf projection, omitted root, history functional]

Neither the claimed leaf payment nor the numerator multiplier
scales a score in the denominator.
-/
theorem projectAt (j : Slab) (s : History) :
    project (fun i => impact ((c.f j).index i) s) ((c.f j).x w)=push c w j s := by
  simp only [push,project,LinearMap.sum_apply,LinearMap.smul_apply,smul_eq_mul]
  exact sum_congr rfl fun _ _ => mul_comm _ _

/--
id: F6669
from: [I0810, F6667, F6668]
keywords: [history overlay, final tags, five fraction slabs, exact cancellation]

The five tags alone weight the projected corrections. The two
remaining slots of the late fold do not change this transpose.
-/
theorem total (v : Weights) (h : v.key=price (all c w)) :
    (∑ j, c.x.get w (Fin.castAdd 2 j)*push c w j (scores a))+causal a v=0 := by
  simpa only [all,LinearMap.sum_apply,LinearMap.smul_apply,smul_eq_mul] using
    cancel a v (all c w) h

end
end Akita.Q4HistoryPay
