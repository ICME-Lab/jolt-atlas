import Akita.MassTail
import Akita.Carrier

/-! I0774. A fixed quadratic on all blocks. Split the two
field equalities before applying any bound on a scattered value. -/
namespace Akita.SwitchedTail
open Finset RoundTie MomentTail
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩
variable {I : Type*}

/--
id: F5783
from: [I0774, F0058, F1885]
keywords: [unsigned lift, proof field, full interval, no wrap]

Center an unsigned residue interval before applying F0058.
-/
theorem lift {a b : ℤ} (ha : 0 ≤ a ∧ a < P) (hb : 0 ≤ b ∧ b < P)
    (e : (a : ZMod P) = b) : a=b := by
  let t : ℤ := 9223372036854775778
  have mid : (P:ℤ) = 2*t+1 := by decide
  have h : a-t=b-t := by
    apply Parity.no_wrap (p:=P) (M:=t) (by rw [abs_le]; omega)
      (by rw [abs_le]; omega) (by decide)
    simp only [Int.cast_sub,e]
  omega

/--
id: F5784
from: [I0774, F0049, F5783, E05476]
keywords: [incidence, sparse scatter, multiplicity, duplicate detection]

There is no quadratic upper bound on the number of records.
A single linear bound on count plus center suffices.
-/
theorem unique (m c : ℤ) (hm : 0 ≤ m) (hc : 0 ≤ c) (small : m+c<P)
    (test : (m : ZMod P)*(m-1+c) = 0) : m=0 ∨ (m=1 ∧ c=0) := by
  rcases mul_eq_zero.mp test with h|h
  · left
    exact lift ⟨hm,by omega⟩ (b:=0) (by decide) (by simpa using h)
  · have hs : m+c=1 := by
      apply lift (by omega) (by decide)
      push_cast
      linear_combination h
    omega

/--
id: F5785
from: [I0774, F1880, F1881, F1883, F1884, E05478]
keywords: [triangular numbers, lattice reflection, upper address bound]

The strict triangular margin excludes both ends of the interval.
-/
theorem both (s : Finset I) (d : I → ℤ) (c : ℤ) (hc : 0 ≤ c)
    (pass : 0 < margin s d c) :
    ∀ i ∈ s, 0 ≤ d i ∧ d i ≤ 2*c+1 := by
  intro i hi
  refine ⟨accept hc pass i hi, ?_⟩
  by_contra! neg
  have e : tri (2*c+1-d i-c) = tri (d i-c) := by
    nlinarith [twice (2*c+1-d i-c),twice (d i-c)]
  have b := bad hc (show 2*c+1-d i < 0 by omega)
  rw [e] at b
  exact (not_le_of_gt (sub_pos.mp pass)) (b.trans
    (single_le_sum (f:=fun j => tri (d j-c)) (fun _ _ => pos _) hi))

def cost (m z : ℤ) := z*(z-1+m)

/--
id: F5786
from: [I0774, F1880, F1884, E05477]
keywords: [empty block, triangular margin, switch, quadratic identity]

The no-hit equation represents precisely the old integer margin.
-/
theorem empty (s : Finset I) (d : I → ℤ) (c w : ℤ) :
    ((∑ i ∈ s, cost 0 (d i-c))+2*w=c*(c+3)) ↔ margin s d c=w+1 := by
  have e : (∑ i ∈ s, cost 0 (d i-c))=2*(∑ i ∈ s,tri (d i-c)) := by
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by simp [cost,twice]
  rw [e,margin]
  constructor <;> intro h <;> nlinarith [twice (-1-c)]

/--
id: F5787
from: [I0774, F5784, E05477]
keywords: [occupied block, sum of squares, exact records, coincidence]

The single-hit equation enforces all entries individually.
-/
theorem occupied (s : Finset I) (d x : I → ℤ) (w : ℤ) (hw : 0 ≤ w) :
    ((∑ i ∈ s, cost 1 (d i-x i))+2*w=0) ↔
      w=0 ∧ ∀ i ∈ s, d i=x i := by
  have e (z : ℤ) : cost 1 z = z^2 := by unfold cost; ring
  simp_rw [e]
  constructor
  · intro h
    have h0 := sum_nonneg (s:=s) fun i _ => sq_nonneg (d i-x i)
    refine ⟨by omega, ?_⟩
    intro i hi
    have u := single_le_sum (s:=s) (f:=fun j => (d j-x j)^2) (fun _ _ => sq_nonneg _) hi
    nlinarith
  · rintro ⟨rfl,h⟩
    rw [sum_eq_zero fun i hi => by rw [h i hi]; ring]
    norm_num


/--
id: F5788
from: [I0774, F5784, F1882]
keywords: [switched square, bounded lift, two branches]

Bound the polynomial after a valid incidence test, with a
common envelope for both branches.
-/
theorem bound (m z r : ℤ) (mode : m=0 ∨ m=1) (hz : |z|≤r) :
    0 ≤ cost m z ∧ cost m z ≤ r*(r+1) := by
  rw [abs_le] at hz
  unfold cost
  rcases mode with rfl|rfl
  · have u : |z|≤r := abs_le.mpr hz
    constructor <;> nlinarith [twice z,twice (-r),pos z,envelope u]
  · constructor <;> nlinarith [sq_nonneg z,mul_nonneg (show 0≤r-z by omega) (show 0≤r+z by omega)]

/--
id: F5789
from: [I0774, F5783, F5784, F5785, F5786, F5787, F5788]
keywords: [switched tail, characteristic, packed block, field soundness]

Only require a bound on a single valid record. All sums are over
the keys of this block. No bound on the raw sum of many offsets
is assumed or used.
-/
theorem certify (s : Finset I) (d x : I → ℤ) (c m w r : ℤ)
    (hc : 0≤c) (hm : 0≤m) (hw : 0≤w) (small : m+c<P)
    (miss : m=0 → ∀ i ∈ s, x i=0)
    (rad : m≤1 → ∀ i ∈ s, |d i-x i-c|≤r)
    (capacity : (s.card:ℤ)*(r*(r+1))+2*w<P) (cut : c*(c+3)<P)
    (count : (m : ZMod P)*(m-1+c)=0)
    (score : (∑ i ∈ s, (cost m (d i-x i-c) : ZMod P))+2*w=c*(c+3)) :
    (m=0 ∧ ∀ i ∈ s, 0≤d i ∧ d i≤2*c+1) ∨
    (m=1 ∧ c=0 ∧ w=0 ∧ ∀ i ∈ s, d i=x i) := by
  have branch := unique m c hm hc small count
  have h (i) (hi : i∈s) := bound m (d i-x i-c) r
    (by omega) (rad (by omega) i hi)
  have lo := sum_nonneg (s:=s) fun i hi => (h i hi).1
  have hi := sum_le_sum (s:=s) fun i hi => (h i hi).2
  rw [sum_const,nsmul_eq_mul] at hi
  have e : (∑ i ∈ s, cost m (d i-x i-c))+2*w=c*(c+3) := by
    apply lift (by omega) ⟨by positivity,cut⟩
    push_cast
    exact score
  rcases branch with h0|⟨h1,hc0⟩
  · left
    refine ⟨h0, both s d c hc ?_⟩
    have eq : margin s d c = w+1 := by
      apply (empty s d c w).mp
      rw [← e,h0]
      congr 1
      exact sum_congr rfl fun i hi => by rw [miss h0 i hi,sub_zero]
    omega
  · right
    refine ⟨h1,hc0, (occupied s d x w hw).mp ?_⟩
    simpa only [h1,hc0,sub_zero,zero_mul] using e

/--
id: F5790
from: [I0774, F5789, E05478]
keywords: [eight keys, signed scores, unsigned slack, characteristic, width]

A concrete envelope tolerates score differences up to 2^30,
a 17-bit diagonal gap, a 17-bit explicit gap and a 16-bit
center. The 32-bit slack covers a wider fallback layout.
-/
theorem capacity (n w c : ℤ) (hn : n≤8) (hw : w<2^32)
    (hc : 0≤c ∧ c<2^16) :
    n*((2^30+2^19)*(2^30+2^19+1))+2*w<P ∧ c*(c+3)<P := by
  have up : c*(c+3) ≤ 65535*(65535+3) := by
    gcongr <;> omega
  unfold P
  omega

/--
id: F5791
from: [I0774, F5785, F5789, E05478]
keywords: [zero tail, reflected interval, gap dictionary, upper bound]

For both tested thresholds the true address remains a 17-bit word.
-/
theorem address (c d T : ℤ) (tc : 0≤T ∧ T≤17231) (cc : c≤56919)
    (ok : 0≤d ∧ d≤2*c+1) : T≤d+T ∧ d+T<2^17 := by omega

end Akita.SwitchedTail
