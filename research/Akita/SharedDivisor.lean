import Akita.CausalMaverick
import Mathlib.Data.Nat.Log

/-! I0267. The range of a quotient can be selected at the row level.
Two signed branches and the same low table work for scalar and row checks. -/
namespace Akita.SharedDivisor
open Finset RoundTie
set_option exponentiation.threshold 256

def signed (q k b : ℤ) : Prop :=
  (b = 0 ∧ 0 ≤ k ∧ k < q) ∨ (b = 1 ∧ -q ≤ k ∧ k < 0)

def low (B x : ℤ) : Prop := 0 ≤ x ∧ x < B

def channel (B M q x : ℤ) : Prop :=
  ∃ k b, signed q k b ∧ low B (x-M*b-B*k)

def row (B M q u : ℤ) : Prop := signed q u 0 ∧ low B (M-B*(q+u))

/--
id: F1737
from: [I0267]
keywords: [signed high digit, Euclidean division, affine interval]

An integer high digit in a half-open interval and a low remainder
describe one complete scaled interval, also for a negative lower end. -/
theorem digit (B a b y : ℤ) (hB : 0 < B) :
    (∃ k, (a ≤ k ∧ k < b) ∧ low B (y-B*k)) ↔ B*a ≤ y ∧ y < B*b := by
  constructor
  · rintro ⟨k,⟨lo,hi⟩,h,hh⟩
    have h₁ := mul_le_mul_of_nonneg_left lo hB.le
    have h₂ := mul_le_mul_of_nonneg_left (show k+1 ≤ b by omega) hB.le
    rw [mul_add,mul_one] at h₂
    omega
  · rintro ⟨ha,hb⟩
    rw [mul_comm B a] at ha
    rw [mul_comm B b] at hb
    refine ⟨y/B,⟨(Int.le_ediv_iff_mul_le hB).mpr ha,(Int.ediv_lt_iff_lt_mul hB).mpr hb⟩,?_⟩
    rw [← Int.emod_def]
    exact ⟨Int.emod_nonneg y hB.ne',Int.emod_lt_of_pos y hB⟩

/--
id: F1738
from: [I0267, F1737]
keywords: [row certificate, shared divisor, signed start table]

A row certificate requires an ordinary positive-branch lookup and a
low lookup. It need not use another table for the quotient. -/
theorem rowRange (B M q : ℤ) (hB : 0 < B) :
    (∃ u, row B M q u) ↔ B*q ≤ M ∧ M < 2*(B*q) := by
  have v := digit B 0 q (M-B*q) hB
  simp only [row,signed,zero_ne_one,false_and,or_false,true_and,mul_add,← sub_sub]
  rw [v]
  omega

/--
id: F1739
from: [I0267, F1737]
keywords: [overlapping intervals, signed branch, low lookup]

The exact image is a union even for an incorrect row claim. -/
theorem image (B M q x : ℤ) (hB : 0 < B) :
    channel B M q x ↔ (0 ≤ x ∧ x < B*q) ∨ (M-B*q ≤ x ∧ x < M) := by
  have a := digit B 0 q x hB
  have b := digit B (-q) 0 (x-M) hB
  rw [mul_zero] at a
  rw [mul_neg,mul_zero] at b
  constructor
  · rintro ⟨k,t,h,e⟩
    rcases h with ⟨rfl,h⟩ | ⟨rfl,h⟩
    · simp only [mul_zero,sub_zero] at e
      exact Or.inl (a.mp ⟨k,h,e⟩)
    · rw [mul_one] at e
      have := b.mp ⟨k,h,e⟩
      omega
  · rintro (h|h)
    · obtain ⟨k,hk,e⟩ := a.mpr h
      exact ⟨k,0,Or.inl ⟨rfl,hk⟩,by simpa using e⟩
    · obtain ⟨k,hk,e⟩ := b.mpr (by omega)
      exact ⟨k,1,Or.inr ⟨rfl,hk⟩,by simpa using e⟩

/--
id: F1740
from: [I0267, F1739]
keywords: [soundness, completeness, endpoints, converse, interval cover]

The lower bound prevents overhang. The upper bound prevents holes.
They are necessary separately, even if the high tables are trusted. -/
theorem exactWindow (B M q : ℤ) (hB : 0 < B) (hm : 0 < M) :
    ((∀ x, channel B M q x → low M x) ↔ B*q ≤ M) ∧
    ((∀ x, low M x → channel B M q x) ↔ M ≤ 2*(B*q)) := by
  simp only [image B M q _ hB,low]
  constructor
  · constructor
    · intro h
      by_contra e
      have := h M (by omega)
      omega
    · intro _ _ _
      omega
  · constructor
    · intro h
      by_contra e
      have hg : 0 < B*q := by
        have := h 0 (by omega)
        omega
      have := h (B*q) (by omega)
      omega
    · intro _ _ _
      omega

/--
id: F1741
from: [I0267, F1740]
keywords: [constant bucket obstruction, range variation, simultaneous completeness]

A single pair of fixed windows cannot handle a width ratio above two. -/
theorem obstruction (B a b q : ℤ) (hp : 0 < B) (ha : 0 < a) (hb : 2*a < b)
    (ok : ∀ x, channel B a q x → low a x) :
    ¬ (∀ x, low b x → channel B b q x) := by
  intro h
  have := (exactWindow B a q hp ha).1.mp ok
  have := (exactWindow B b q hp (by omega)).2.mp h
  omega

/--
id: F1742
from: [I0267, F1738]
keywords: [dyadic width, adaptive bucket, arbitrary radix, fanout]

A dyadic bucket suffices for every width at least the public radix. -/
theorem dyadic (B M : ℤ) (hB : 0 < B) (h : B ≤ M) :
    ∃ e : ℕ, ∃ u, row B M (2^e) u := by
  let t := (M/B).toNat
  have ht : 1 ≤ M/B := (Int.le_ediv_iff_mul_le hB).mpr (by simpa)
  have he := Nat.pow_log_le_self 2 (show t ≠ 0 by unfold t;omega)
  have hf := Nat.lt_pow_succ_log_self (by decide : 1 < 2) t
  rw [pow_succ] at hf
  let e := Nat.log 2 t
  have h₁ : (2:ℤ)^e ≤ M/B := by
    rw [← Int.toNat_of_nonneg (by omega : 0 ≤ M/B)]
    exact_mod_cast he
  have h₂ : M/B < (2:ℤ)^e*2 := by
    rw [← Int.toNat_of_nonneg (by omega : 0 ≤ M/B)]
    exact_mod_cast hf
  refine ⟨e,(rowRange B M _ hB).mpr ⟨?_,?_⟩⟩
  · rw [mul_comm]
    exact (Int.le_ediv_iff_mul_le hB).mp h₁
  · convert (Int.ediv_lt_iff_lt_mul hB).mp h₂ using 1
    ring

/--
id: F1743
from: [I0267, F1738, F1740]
keywords: [shared divisor, exact interval, signed start]

One row certificate suffices for any number of signed channel tests. -/
theorem account (B M q u : ℤ) (hB : 0 < B) (h : row B M q u) :
    ∀ x, channel B M q x ↔ low M x := by
  have hr := (rowRange B M q hB).mp ⟨u,h⟩
  have hw := exactWindow B M q hB (by omega)
  exact fun x => ⟨hw.1.mpr hr.1 x,hw.2.mpr hr.2.le x⟩

/--
id: F1744
from: [I0267, F1743, F0648]
keywords: [round-to-nearest, arbitrary denominator, negative ties, complementary slack]

Use the Q10 quotient equivalence with a row-dependent bound. -/
theorem rounded (B Z q u n o : ℤ) (hB : 0 < B) (hz : 0 < Z) (h : row B (2*Z) q u) :
    channel B (2*Z) q (Quotient.lo n Z o) ↔ o = (2*n+Z)/(2*Z) := by
  rw [account B (2*Z) q u hB h,← Quotient.rounding n Z o Z (by omega)]
  unfold low Quotient.hi
  omega

/--
id: F1745
from: [I0267, F0058]
keywords: [signed bounds, fixed scale, range test, field lift]

A fixed positive scale can align the low table. The bound is required
on the integer expression before the modular comparison. -/
theorem scaleLift (B s x r : ℤ) (hB : 0 < B ∧ B ≤ 8192)
    (hs : 1 ≤ s ∧ s ≤ 512) (hx : |x| ≤ 2^51) (hr : low (s*B) r)
    (he : ((s*x : ℤ) : ZMod P) = (r : ZMod P)) : low B x := by
  have h₁ : |s*x| ≤ 2^60 := by
    rw [abs_mul,abs_of_pos (by omega : 0 < s)]
    exact mul_le_mul hs.2 hx (abs_nonneg _) (by decide)
  have h₂ : |r| ≤ 2^60 := by
    have := mul_le_mul hs.2 hB.2 hB.1.le (by decide)
    unfold low at hr
    rw [abs_le]
    omega
  have e := Parity.no_wrap h₁ h₂ (by decide) he
  have hp : 0 < s := by omega
  rw [← e] at hr
  exact ⟨nonneg_of_mul_nonneg_right hr.1 hp,(mul_lt_mul_iff_right₀ hp).mp hr.2⟩

/--
id: F1746
from: [I0267]
keywords: [integer bounds, low digit, private selector, shared divisor]

Uniform bounds for the two row examples, including a dishonest output.
No inferred shortness of the original source is used here. -/
theorem residual (B Z q k b n o : ℤ) (hB : 0 < B ∧ B ≤ 8192)
    (hz : 0 < Z ∧ Z ≤ 2^24) (hq : 1 ≤ q ∧ q ≤ 1024) (hk : signed q k b)
    (hn : |n| ≤ 2^47) (ho : |o| ≤ 2^23) :
    |Quotient.lo n Z o-2*Z*b-B*k| ≤ 2^51 := by
  have h₁ : |B*k| ≤ 8192*1024 := by
    rw [abs_mul,abs_of_pos hB.1]
    exact mul_le_mul hB.2 (by unfold signed at hk;rw [abs_le];omega) (abs_nonneg _) (by decide)
  have h₂ : |2*Z*o| ≤ (2:ℤ)^25*2^23 := by
    rw [abs_mul]
    exact mul_le_mul (by rw [abs_le];omega) ho (abs_nonneg _) (by decide)
  rw [abs_le] at hn h₁ h₂ ⊢
  unfold Quotient.lo
  rcases hk with ⟨rfl,_⟩ | ⟨rfl,_⟩ <;> simp only [mul_zero,mul_one] <;> omega

/--
id: F1747
from: [I0267, F1745, F1746, F1744]
keywords: [modular division, authenticated row, high selector, scalar range]

The row and channel tests lift even when their two remainders are
available only as field expressions against a common low table. -/
theorem sound (B Z q u s k b n o r d : ℤ) (hB : 0 < B ∧ B ≤ 8192)
    (hz : 0 < Z ∧ Z ≤ 2^24) (hq : 1 ≤ q ∧ q ≤ 1024) (hs : 1 ≤ s ∧ s ≤ 512)
    (hu : signed q u 0) (hk : signed q k b) (hn : |n| ≤ 2^47) (ho : |o| ≤ 2^23)
    (hr : low (s*B) r) (hd : low (s*B) d)
    (er : ((s*(2*Z-B*(q+u)):ℤ) : ZMod P) = (r : ZMod P))
    (ed : ((s*(Quotient.lo n Z o-2*Z*b-B*k):ℤ) : ZMod P) = (d : ZMod P)) :
    o = (2*n+Z)/(2*Z) := by
  have hrange : |2*Z-B*(q+u)| ≤ 2^51 := by
    unfold signed at hu
    have lo := mul_nonneg hB.1.le (show 0 ≤ q+u by omega)
    have hi := mul_le_mul hB.2 (show q+u ≤ 2048 by omega) (by omega) (by decide)
    rw [abs_le]
    omega
  have h : row B (2*Z) q u := ⟨hu,scaleLift _ _ _ _ hB hs hrange hr er⟩
  exact (rounded B Z q u n o hB.1 hz.1 h).mp
    ⟨k,b,hk,scaleLift _ _ _ _ hB hs (residual _ _ _ _ _ _ _ hB hz hq hk hn ho) hd ed⟩

/--
id: F1748
from: [I0267, F0704]
keywords: [weighted average, shared denominator, projection, virtual low word]

Use the projected output plus the selector bit. The row term changes
only the coefficient of the existing denominator sum. -/
theorem contract {R J D : Type*} [CommRing R] [Fintype J] [Fintype D]
    (w : J → R) (v : J → D → R) (o y k x : D → R) (B q u a c : R)
    (e : ∑ j, x j = 1) :
    (∑ i, x i * (a * (Winner.lower w v (fun j => o j+y j) i - B*k i))) +
      c*(2*(∑ j, w j)-B*(q+u)) =
    (∑ j, w j * (2*a*(Readback.dot x (v j) - Readback.dot x (fun i => o i+y i)) + (a+2*c))) -
      a*B*Readback.dot x k - c*B*(q+u) := by
  have h := Winner.slacks w v (fun j => o j+y j) a 0 x e
  simp only [zero_mul,add_zero,sub_zero] at h
  simp_rw [mul_sub a, mul_sub (x _), sum_sub_distrib]
  rw [h]
  have e₁ : ∑ i, x i * (a*(B*k i)) = a*B*Readback.dot x k := by
    unfold Readback.dot
    rw [mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  have e₂ (j : J) : w j * (2*a*(Readback.dot x (v j) - Readback.dot x (fun i => o i+y i)) + (a+2*c)) =
      w j * (2*a*(Readback.dot x (v j) - Readback.dot x (fun i => o i+y i)) + a) + 2*c*w j := by ring
  simp_rw [e₂]
  rw [sum_add_distrib,← mul_sum,e₁]
  ring

end Akita.SharedDivisor
