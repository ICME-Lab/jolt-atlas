import Akita.StripPacket
import Akita.InnerOrder

/-! I0699. Recover all integer values before using the short
order. The address alphabet and even the rule for choosing
the public approximation are immaterial to the lifts. -/
namespace Akita.WindowLift
open NearLift NearComparison
open RatioDirection (cert num den)
open RatioBand (band)
open HeadCover (dot)

def candidate (x h a b E : ℤ) :=
  |h|≤524288 ∧ ∃ y : ℤ, (x : ZMod m)=(y : ZMod m) ∧ edges a E h (b*y-a*h)

/--
id: F5003
from: [I0695, I0697, I0699, F4958, E04952, E04955]
keywords: [scale band, representative endpoints, numerator cap, integer rounding]

Any approximation within one unit of the scaled numerator
retains the closed band of representative scales.
-/
theorem sides (N D a b : ℤ) (hd : 0<D) (reg : band N D) (hb : 0<b)
    (fit : |b*N-a*D|<D) : 720995226*b≤a ∧ a≤805224406*b := by
  have err := abs_lt.mp fit
  constructor
  · by_contra! bad
    linarith only [err.2,mul_le_mul_of_nonneg_left reg.1 hb.le,
      mul_le_mul_of_nonneg_right (show a+1 ≤ 720995226*b by omega) hd.le]
  · by_contra! bad
    linarith only [err.1,mul_lt_mul_of_pos_left reg.2 hb,
      mul_le_mul_of_nonneg_right (show 805224406*b+1 ≤ a by omega) hd.le]

/--
id: F5004
from: [I0659, I0697, I0699, F4510, F4959, F4960, E04955]
keywords: [source congruence, independent cap, short cell, recovered integer]

Every source congruence with the preliminary energy cap
has the original input as its only possible representative.
-/
theorem source (x h a b E : ℤ) (ha : 0<a) (hb : 0<b) (u : a≤805224406*b)
    (src : |x|≤2^62) (cap : |h|≤8208) (valid : candidate x h a b E) :
    |x|≤J ∧ edges a E h (b*x-a*h) := by
  obtain ⟨_,y,eq,fit⟩ := valid
  have bd : |y|≤J := by
    have hh : |a*h| ≤ a*8208 := by
      rw [abs_mul,abs_of_pos ha]
      exact mul_le_mul_of_nonneg_left cap ha.le
    have s : |b*y| ≤ a*8209 := by
      unfold edges at fit
      rw [abs_le] at hh ⊢
      omega
    rw [abs_mul,abs_of_pos hb] at s
    apply le_of_mul_le_mul_left _ hb
    norm_num [J]
    omega
  have same : x=y := by
    apply CenteredLift.distance _ _ 1 0 (by decide) eq
    norm_num [m,J] at src bd ⊢
    omega
  rw [same]
  exact ⟨bd,fit⟩

/--
id: F5005
from: [I0659, I0696, I0697, I0698, I0699, F4510, F4912, F4959, F5004, E04955]
keywords: [three lifts, energy and dot, address independence, short signed cells]

Recover the integer norm, every source and the undoubled dot
in that order, without a fit assumption on the error.
-/
theorem restore (x h : Row) (S P a b E : ℤ)
    (ha : 0<a) (hb : 0<b) (u : a≤805224406*b)
    (src : ∀ i, |x i|≤2^62) (tot : totals x h S P)
    (keys : ∀ i, candidate (x i) (h i) a b E) :
    RatioDirection.norm h=S ∧ dot x h=P ∧ InnerScore.cells x h a b E := by
  obtain ⟨sq,cap⟩ := StripOrder.energy x h S P tot (fun i => (keys i).1)
  have valid (i : Fin 1024) := source _ _ _ _ _ ha hb u (src i) (cap i) (keys i)
  obtain ⟨bd,pp,pw,_,pm⟩ := tot
  have bound := dotBound x h (fun i => (valid i).1)
    (by rw [sq]; linarith only [(abs_le.mp bd).2])
  refine ⟨sq,?_,fun i => (valid i).2⟩
  apply CenteredLift.distance _ _ 1 0 (by decide) pm
  norm_num [m,J,W,abs_of_pos pp] at pw bound ⊢
  omega

/--
id: F5006
from: [I0684, I0697, I0698, I0699, F4978, F5003, F5005, E04955]
keywords: [sharp order, lifted totals, signed normalization, full certificate]

The sharp order can now use the actual row. The reader never
assumes a radius bound for untrusted directions.
-/
theorem accepted (x h : Row) (S P a b E : ℤ) (hb : 0<b)
    (eq : E=b*(2*P)-a*(A+S)) (fit : 16383*|E|<A+S)
    (src : ∀ i, |x i|≤2^62) (tot : totals x h S P) (reg : band (2*P) (A+S))
    (keys : ∀ i, candidate (x i) (h i) a b E) :
    RatioDirection.norm h=S ∧ dot x h=P ∧ cert x h 8192 (2*P) (A+S) := by
  have nn := abs_nonneg E
  obtain ⟨l,u⟩ := sides _ _ a b (by omega : 0<A+S) reg hb (by rw [← eq]; omega)
  have ha : 0<a := by omega
  obtain ⟨sq,dp,all⟩ := restore x h S P a b E ha hb u src tot keys
  have d : den 8192 h=A+S := by unfold den; rw [sq]; norm_num [A]
  have n : num x h=2*P := by change 2*dot x h=2*P; rw [dp]
  refine ⟨sq,dp,?_⟩
  rw [← n,← d]
  exact InnerOrder.accepted x h a b 8192 E (by decide) ha hb
    (by rw [n]; have := tot.2.1; omega) (by rw [n,d]; exact eq)
    (by rw [d]; exact fit) all

end Akita.WindowLift
