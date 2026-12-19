import Akita.Q4WordPlane

/-! I0805. Recover the public intercept and the full word debit
before using any packing assumptions about the words. -/
namespace Akita.Q4WordBook
open Q4Field Q4Linear Q4WordPlane Q4Words Q4CountPay Finset
  Q4Bags Q4Interval Q4Inventory EntryPrices
open scoped Q4Field
noncomputable section

variable (r : Prices) (z : Source)

/--
id: F6460
from: [I0805, F6162, F6457]
keywords: [full plane sum, one tag, unpadded half, pole offset]

The whole half contributes one tag times the pole.
-/
theorem planeMass (b : Bool) : (∑ i ∈ range 2048, plane r (start b+i))=r.tag b := by
  rw [← Fin.sum_univ_eq_sum_range]
  have a (i : Plane) : plane r (start b+i.val)=r.tag b*(sample (r.x b)).plane i := by
    have e : side (start b+i.val)=b := by
      cases b <;> simp [side,start]
    have f : (Q4Raw.idx (start b+i.val) : Plane)=i := by
      apply Fin.ext
      cases b <;> simp only [start,Bool.false_eq_true,if_false,if_true,Q4Raw.idx] <;> omega
    rw [plane,e,f]
  have full : (∑ i, (sample (r.x b)).plane i)=1 :=
    Q4Bits.mass (Q4Bits.tail 10 11 (Q4Bits.tail 9 21 (r.x b)))
  simp only [a,← mul_sum,full,mul_one]

/--
id: F6461
from: [I0805, F6458, F6459, F6460]
keywords: [intercept, range_tree, tagged pole, true signed error]

After subtracting the reported line from the pole, each
unbiased word and each public marker occurs with a minus sign.
-/
theorem half (v : E × E) (b : Bool) (l : E) :
    r.tag b*(-(l-project (factor z v ∘ (address b ∘ nat)) (r.x b)))=
    r.tag b*(v.1-l)-marker r (start b) 2048-price r z (start b) 2048 := by
  rw [neg_sub,mul_sub,expand]
  have a (i) (h : i ∈ range 2048) := factorAt r z v (start b+i) (by
    have := mem_range.mp h
    cases b <;> simp [start] <;> omega)
  rw [sum_congr rfl a,sum_sub_distrib,sum_sub_distrib,← sum_mul,planeMass,price,marker]
  ring

/--
id: F6462
from: [I0805, F6459, F6461]
keywords: [1027 planes, typed marker, wide alphabet, contiguous range]

Only the 1027 planes starting at WIDE pay the marker.
-/
theorem markers : marker r 0 2048+marker r 2048 2048=
    mark*∑ i ∈ range 1027, plane r (3069+i) := by
  have h (n) (b : n<3069) : plane r n*flag n=0 := by rw [flag,if_neg (by omega),mul_zero]
  have a : marker r 0 2048=0 :=
    sum_eq_zero fun i hi => h _ (by have := mem_range.mp hi; omega)
  rw [a,zero_add,marker,show 2048=1021+1027 by decide,sum_range_add]
  have c : ∑ i ∈ range 1021, plane r (1021+1027+i)*flag (1021+1027+i)=0 :=
    sum_eq_zero fun i hi => h _ (by have := mem_range.mp hi; omega)
  rw [c,zero_add,mul_sum]
  exact sum_congr rfl fun i _ => by
    rw [show 1021+1027+(1021+i)=3069+i by omega,flag,if_pos (by omega),mul_comm]

/--
id: F6463
from: [I0805, F6458]
keywords: [interval splitting, contiguous plane prices, no padding]

Splitting by a producer neither duplicates nor drops a plane.
-/
theorem partition (p n m : ℕ) :
    price r z p (n+m)=price r z p n+price r z (p+n) m := by
  simp only [price,sum_range_add,Nat.add_assoc]

variable {Ω : Type*} {k : ℕ} (s : Q4Body.Lane k Ω) (w : Ω)

def rates : Prices := ⟨fun b => (s.range.u b).x w,fun b => tags s w (if b then 3 else 2)⟩
def term (b : Bool) := (rates s w).tag b*((poles s w).1-(s.range.u b).line w)
def goal := term s w false+term s w true-mark*∑ i ∈ range 1027, plane (rates s w) (3069+i)

/--
id: F6464
from: [I0805, F6186, F6384, F6461, F6462, F6463]
keywords: [range subtotal, all four tags, pole minus line, words and counts]

Recover the exact two prices and all 4096 word planes from the
two terminal line values in the existing packet. No word range
conclusion is used in this expansion.
-/
theorem initial (o : Q4Forest.ordered s) (h : bitSource s w) :
    Q4Ranges.residual s.r.b s.range w=
      prices s w+goal s w-price (rates s w) (s.r.b.z w) 0 4096 := by
  have a (b : Bool) : Q4CountPay.word s w b=term s w b-
      marker (rates s w) (start b) 2048-price (rates s w) (s.r.b.z w) (start b) 2048 := by
    rw [Q4CountPay.word,Q4Log.diff,Q4Ranges.words,o.2.1 b]
    exact half (rates s w) _ (poles s w) b _
  rw [subtotal s w o h,a,a,goal,← markers,
    show 4096=2048+2048 by decide,partition]
  simp only [start,Bool.false_eq_true,if_false,if_true,zero_add]
  ring

end
end Akita.Q4WordBook
