import Akita.Q4HistoryPay

/-! I0810. Preserving the actual order of numerator and denominator
in the terminal fraction projection. -/
namespace Akita.Q4ProjectPay
open Q4Field Q4Raw Q4State Q4Payable Q4ReadPlanes Q4Coefficients Q4Packing
  Q4SlotPay Q4Histogram Q4Rational Q4HistoryPay EntryPrices RowCheck Finset
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096
variable {n : ℕ} (a : Candidate n) (p : Q4Prefix.Probe) (q : Test)
  (z pole θ : E) (u : Lines) (r : E)

def value (x : Raw) : Place → E
  | .site i => pole-rawKey (vary a x) (locate.symm i)+
      r*(HistogramColumn.live θ*num a z p q x i)
  | .slot j => pole-keys (book (vary a x)) j+r*(-u j/HistogramColumn.unit θ)
  | .dummy => pole

/--
id: F6670
from: [I0810, F6663, F6664, F6665]
keywords: [fraction leaf, shift, gate address, physical slot, dummy]

Use division only with the fixed column unit, exactly as
specified even when that element is zero.
-/
theorem affine (i : Place) : Fits (fun x => value a p q z pole θ u r x i) := by
  cases i with
  | site i =>
    simp only [value]
    exact ((basic.1 _).minus (address a _)).plus ((((numerator a z p q i).times _).1.times _).1)
  | slot j =>
    simp only [value]
    exact ((basic.1 _).minus ((physicalRows a z u).1 j)).plus (basic.1 _)
  | dummy =>
    simp only [value]
    exact basic.1 _

/--
id: F6671
from: [I0810, F6022, F6665, F6666]
keywords: [unshifted denominator, source, positive correction, aligned history]

The two minus signs are the score in the gap and the gap
in the denominator. Gate sites have no correction.
-/
theorem difference (i : Q4Packing.Site) :
    pole-source a i=pole-rawKey a i+select i (scores a) := by
  rcases i with ⟨l,t,j⟩|⟨g,t,j⟩
  · simp only [source,rawKey,select,LinearMap.zero_apply,add_zero]
  simp only [source,rawKey,select,atHistory,LinearMap.coe_mk,AddHom.coe_mk,
    scores,gap,code,map_sub]
  ring

variable (v : Input) (s : E)
/--
id: F6672
from: [I0810, F6043, F6668, F6670, F6671]
keywords: [occurrence coding, fraction pair, score correction, slot, padding]

Only the aligned key, book and coefficient definitions
are needed to recover the unprojected shifted scalar.
-/
theorem leaf (e : Auth a p q s v) (i : Place) :
    (entry v z pole θ u i).2+r*(entry v z pole θ u i).1=
    value a p q z pole θ u r a.x i+impact i (scores a) := by
  cases i with
  | site i =>
    simp only [entry,value,e.1.2.2,key,Function.comp_apply,e.2.1,num,impact,difference]
    exact add_right_comm _ _ _
  | slot j => simp only [entry,e.1.1,value,impact,LinearMap.zero_apply,add_zero];rfl
  | dummy => simp only [entry,value,impact,LinearMap.zero_apply,add_zero,mul_zero]

variable {Ω : Type*} (c : Q4Late.Tape Ω) (w : Ω) (j : Q4Bags.Slab)
def amount (x : Raw) :=
  project (value a p q z pole θ u (c.t j w) x ∘ (c.f j).index) ((c.f j).x w)-(c.f j).line w

/--
id: F6673
from: [I0810, F6347, F6349, F6668, F6670, F6672]
keywords: [fraction terminal, five suffixes, arbitrary final line, projected correction]

The line is subtracted exactly once and the only remaining
correction is the history charge, for each slab separately.
-/
theorem atSlab (e : Auth a p q s v) :
    Fits (amount a p q z pole θ u c w j) ∧
    project (Q4Fraction.shifted (entry v z pole θ u ∘ (c.f j).index)
      (c.t j w)) ((c.f j).x w)-(c.f j).line w=
      amount a p q z pole θ u c w j a.x + push c w j (scores a) := by
  constructor
  · exact (probe (fun x => value a p q z pole θ u (c.t j w) x ∘ (c.f j).index)
      ((c.f j).x w) fun i => affine a p q z pole θ u (c.t j w) ((c.f j).index i)).minus
      (basic.1 _)
  rw [← projectAt]
  simp only [amount,project,Q4Fraction.shifted,Function.comp_apply,leaf a p q z pole θ u _ v s e,
    add_mul,sum_add_distrib]
  ring

end
end Akita.Q4ProjectPay
