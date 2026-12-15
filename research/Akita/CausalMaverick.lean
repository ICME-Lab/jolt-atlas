import Akita.NormSums
import Akita.SlackCarries
import Akita.SelectedKeys
import Akita.BlockScores

/-! I0264. Reuse the Q10 maximum, address, weighted output and quotient
arguments. Isolate the changed integer and layout conditions. -/
namespace Akita.CausalMaverick
open Finset RoundTie
noncomputable section

def soft (e : ℤ → ℤ) : Prop := e 0 = 4096 ∧
  ∀ i, 0 ≤ i → 0 ≤ e i ∧ e i ≤ 4096 ∧ (e i = 0 ↔ 2307 ≤ i)

def start (e : ℤ → ℤ) (a w : ℤ) : Prop :=
  (∃ k, 0 ≤ k ∧ k < 18456 ∧ a = 16*k ∧ w = e (k/8)) ∨
  (w = 0 ∧ ((∃ k, 0 ≤ k ∧ k < 32726 ∧ a = 295296 + 32768*k) ∨ a = 1072660737))

def rest (r w : ℤ) : Prop := 0 ≤ r ∧ r < (if w = 0 then 32768 else 16)

/--
id: F1718
from: [I0264]
keywords: [softmax, zero tail, tagged residual, exact score gap]

The shared weight identifies the appropriate remaining width.
No extra flag is required in either half. -/
theorem decode {e : ℤ → ℤ} (he : soft e) (a w r : ℤ)
    (ha : start e a w) (hr : rest r w) :
    0 ≤ a+r ∧ a+r ≤ 1072693504 ∧ w = e ((a+r)/128) := by
  unfold rest at hr
  rcases ha with ⟨k,hk,hk',rfl,rfl⟩|⟨rfl,h⟩
  · have nz : e (k/8) ≠ 0 := by
      rw [Ne, (he.2 _ (show 0 ≤ k/8 by omega)).2.2]
      omega
    rw [if_neg nz] at hr
    have h : (16*k+r)/128 = k/8 := by omega
    rw [h]
    omega
  · rw [if_pos rfl] at hr
    have t : 295296 ≤ a ∧ a ≤ 1072660737 := by
      rcases h with ⟨k,hk,hk',rfl⟩|rfl <;> omega
    refine ⟨by omega,by omega,?_⟩
    exact ((he.2 _ (by omega)).2.2.mpr (by omega)).symm

/--
id: F1719
from: [I0264]
keywords: [attention interval cover, last overlap, softmax, completeness]

The final short overlap stays on the zero plateau and covers both endpoints. -/
theorem encode {e : ℤ → ℤ} (he : soft e) (d : ℤ) (hd : 0 ≤ d ∧ d ≤ 1072693504) :
    ∃ r, start e (d-r) (e (d/128)) ∧ rest r (e (d/128)) := by
  by_cases short : d < 295296
  · refine ⟨d%16,.inl ⟨d/16,by omega,by omega,by omega,?_⟩,?_⟩
    · rw [show d/16/8=d/128 by omega]
    · unfold rest;split_ifs <;> omega
  · have zero : e (d/128) = 0 := (he.2 _ (by omega)).2.2.mpr (by omega)
    rw [zero]
    by_cases last : 1072660737 ≤ d
    · refine ⟨d-1072660737,.inr ⟨rfl,.inr (by omega)⟩,?_⟩
      unfold rest;rw [if_pos rfl];omega
    · refine ⟨(d-295296)%32768,.inr ⟨rfl,.inl ⟨(d-295296)/32768,by omega,by omega,by omega⟩⟩,?_⟩
      unfold rest;rw [if_pos rfl];omega

variable {I : Type*}

/--
id: F1720
from: [I0264]
keywords: [bounded dot product, query key score, attention, 128 channels]

The clipped query and key imply a signed score bound.
This estimate applies also to tied and omitted scores. -/
theorem score (s : Finset I) (hn : s.card ≤ 128) (q k : I → ℤ)
    (hq : ∀ i ∈ s, |q i| ≤ 2047) (hk : ∀ i ∈ s, |k i| ≤ 2047) :
    |∑ i ∈ s, q i*k i| ≤ 536346752 := by
  calc
    _ ≤ ∑ i ∈ s, |q i*k i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (2047:ℤ)*2047 := by
      apply sum_le_sum
      intro i hi
      rw [abs_mul]
      exact mul_le_mul (hq i hi) (hk i hi) (abs_nonneg _) (by decide)
    _ ≤ _ := by rw [sum_const,nsmul_eq_mul];omega

/--
id: F1721
from: [I0264, F0058, F1718]
keywords: [score difference, modular lift, softmax, causal maximum]

One accepted start and remainder give an ordinary ordered difference
and the exact clipped exponential. -/
theorem gap {e : ℤ → ℤ} (he : soft e) (m s a r w : ℤ)
    (hm : |m| ≤ 536346752) (hs : |s| ≤ 536346752)
    (ha : start e a w) (hr : rest r w)
    (h : ((m-s:ℤ) : ZMod P) = ((a+r:ℤ) : ZMod P)) :
    s ≤ m ∧ w = e ((m-s)/128) := by
  have hx := decode he a w r ha hr
  rw [abs_le] at hs hm
  have z := Parity.no_wrap (M:=2^31) (ha:=show |m-s| ≤ 2^31 by rw [abs_le];omega)
    (hb:=show |a+r| ≤ 2^31 by rw [abs_le];omega) (by decide) h
  exact ⟨by omega,by rw [z];exact hx.2.2⟩

/--
id: F1722
from: [I0264, F0698, F0699]
keywords: [causal reference score, diagonal omission, repeated maximum, selected key]

The existing involution recovers the entire causal order from comparisons
on the strict interval. No tie breaker on the maximizing score is needed. -/
theorem omitted {n : ℕ} (i p : Fin n) (hp : p ≤ i) (s : Fin n → ℤ)
    (ho : ∀ j, j < i → s (Winner.swapKey i p j) ≤ s p) :
    ∀ j, j ≤ i → s j ≤ s p := by
  intro j hj
  obtain ⟨hb,hs⟩ := Winner.causal i p j hp hj
  rcases hb.eq_or_lt with h|h
  · have je : j = p := by
      rw [← hs, (Winner.winner i p _).mpr h]
    rw [je]
  · have u := ho _ h
    rwa [hs] at u

/--
id: F1723
from: [I0264]
keywords: [softmax, denominator, weighted value bound, rounded attention]

One attained peak gives a positive denominator. The full sum and numerator
fit the Q10 integer lemma's hypotheses even with the new peak. -/
theorem bounds (s : Finset I) (hn : s.card ≤ 1024) (e v : I → ℤ)
    (he : ∀ i ∈ s, 0 ≤ e i ∧ e i ≤ 4096)
    (hv : ∀ i ∈ s, |v i| ≤ 2047) (p : I) (hp : p ∈ s) (top : e p = 4096) :
    (4096 ≤ ∑ i ∈ s, e i) ∧ (∑ i ∈ s, e i) ≤ 2^22 ∧ |∑ i ∈ s, e i*v i| < 2^33 := by
  refine ⟨?_,?_,?_⟩
  · rw [← top]
    exact single_le_sum (f:=e) (fun i hi => (he i hi).1) hp
  · calc
      _ ≤ ∑ _i ∈ s, (4096:ℤ) := sum_le_sum fun i hi => (he i hi).2
      _ ≤ _ := by rw [sum_const,nsmul_eq_mul];omega
  · calc
      _ ≤ ∑ i ∈ s, |e i*v i| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i ∈ s, (4096:ℤ)*2047 := by
        apply sum_le_sum
        intro i hi
        rw [abs_mul,abs_of_nonneg (he i hi).1]
        exact mul_le_mul (he i hi).2 (hv i hi) (abs_nonneg _) (by decide)
      _ < _ := by rw [sum_const,nsmul_eq_mul];omega

def split (x : ℤ) : Prop := ∃ a b : ℤ, 0 ≤ a ∧ a < 32768 ∧ 0 ≤ b ∧ b < 256 ∧ x = a+32768*b

/--
id: F1724
from: [I0264]
keywords: [radix 32768, byte carry, slack, virtual low digit]

Every 23-bit nonnegative slack admits a low word and a high byte. -/
theorem twoWords (x : ℤ) : split x ↔ 0 ≤ x ∧ x < 2^23 := by
  constructor
  · rintro ⟨a,b,ha,hb,hc,hd,rfl⟩;omega
  · exact fun h => ⟨x%32768,x/32768,by omega,by omega,by omega,by omega,by omega⟩

/--
id: F1725
from: [I0264, F0649, F1724]
keywords: [Q10 proof transfer, modular slack, signed rounding, weighted average]

The bound parameter of the Q10 modular lift can be larger than the
number of causal positions. The same proof applies to the two new words. -/
theorem quotient (n z o a b : ℤ) (hz : 0 < z ∧ z ≤ 2^22)
    (hn : |n| < 2^33) (ho : |o| ≤ 2047) (ha : split a) (hb : split b)
    (ea : (Quotient.lo n z o : ZMod P) = (a : ZMod P))
    (eb : (Quotient.hi n z o : ZMod P) = (b : ZMod P)) :
    o = (2*n+z)/(2*z) := by
  rw [twoWords] at ha hb
  exact Quotient.roundedLift n z o 65536 a b (by decide) (by omega) (by omega) (by omega)
    (by omega) (by omega) ea eb

/--
id: F1726
from: [I0264, F1097, F1724]
keywords: [Q10 slack recovery, completeness, virtual remainder, attention quotient]

The same complement argument produces both short words for every
correctly rounded output. -/
theorem complete (n z o : ℤ) (hz : 0 < z ∧ z ≤ 2^22)
    (h : o = (2*n+z)/(2*z)) : split (Quotient.lo n z o) ∧ split (Quotient.hi n z o) := by
  obtain ⟨a,b,c⟩ := SlackCarries.recover n z o hz.1 h
  rw [twoWords,twoWords]
  omega

variable {R : Type*} [CommRing R]

/--
id: F1727
from: [I0264, F0704]
keywords: [virtual low words, Q10 channel weights, true and complementary slacks]

Subtract the two carry contributions at their own coefficients.
The single public constant remains the negative upper coefficient. -/
theorem weighted {J D : Type*} [Fintype J] [Fintype D]
    (w : J → R) (v : J → D → R) (o : D → R) (a b : R)
    (x lo hi : D → R) (unit : ∑ c, x c = 1) :
    (∑ c, x c * (a * (Winner.lower w v o c - 32768 * lo c) +
                    b * (Winner.upper w v o c - 32768 * hi c))) =
      (∑ j, w j * (2*(a-b)*(Readback.dot x (v j) - Readback.dot x o) + (a+b))) - b -
      32768 * ∑ c, x c * (a * lo c + b * hi c) := by
  rw [← Winner.slacks w v o a b x unit,mul_sum,← sum_sub_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F1728
from: [I0264, F0858]
keywords: [selected key, centered K, value correction, cubic endpoint]

Adding the direct query and output contribution to the old scatter
relation preserves the opposite signs for the two swapped columns. -/
theorem combine {n : ℕ} (i p : Fin n) (hp : p ≤ i)
    (k v b c : Fin n → R) (r s w t q o : R) :
    q + o + (r*k p - s*(∑ j, if j < i then b j * k (Winner.swapKey i p j) else 0) +
      w*v p + t*(∑ j, if j < i then c j * v (Winner.swapKey i p j) else 0)) =
    q + o + (-s*(∑ j, if j < i then b j*k j else 0) + t*(∑ j, if j < i then c j*v j else 0) +
    SelectedKeys.selected r s (b p) (k p) (k i) + SelectedKeys.selected w (-t) (c p) (v p) (v i)) := by
  rw [SelectedKeys.reads i p hp k v b c r s w t]

/--
id: F1729
from: [I0264]
keywords: [packed triangle, five query heads, GQA, address bit, time plane]

The same query head has three distinct addresses in the trace. -/
theorem layout (h u j t : ℕ) (hh : h < 40) (hu : u < 128) (hj : j < 10) (ht : t < 1024) :
    h/5 < 8 ∧ 128*(h/5)+u < 1024 ∧ h/8 < 5 ∧ 128*(h%8)+u < 1024 ∧
    h/2 < 20 ∧ t/512 < 2 ∧ 512*(h%2)+t%512 < 1024 ∧ 64*j+h < 640 ∧
    (64*j+h)%64 = h ∧ (64*j+h)/64 = j := by omega

/--
id: F1730
from: [I0264]
keywords: [signed source, 423 polynomials, degree bound, response width, 64-bit offset]

The same signed response fits a 32-bit accumulator at the larger
catalog. Use wider unsigned addressing for the source. -/
theorem response {I : Type*} (s : Finset I) (n : s.card ≤ 423*4*31)
    (x : I → ℤ) (hx : ∀ i ∈ s, |x i| ≤ 32768) :
    2^32 < (423:ℕ)*2^24 ∧ |∑ i ∈ s, x i| < 2^31 := by
  refine ⟨by decide,?_⟩
  calc
    _ ≤ ∑ i ∈ s, |x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (32768:ℤ) := sum_le_sum hx
    _ < _ := by rw [sum_const,nsmul_eq_mul];omega

/--
id: F1731
from: [I0264]
keywords: [physical support, typed product, GKR, 1024 positions, 40 heads]

Given the checked count of 966 distinct positive weights, the table,
the two packed argument families and the openings fit together. -/
theorem budget :
    18456+32727+966*16+32768+256 = (99663:ℕ) ∧
    99663 < (2:ℕ)^17 ∧ 40*1024*1025/2 = (20:ℕ)*2^20 + 40*512 ∧
    20*2+5*4 = (60:ℕ) ∧ (228+40+10+4)*24 = 16*(423:ℕ) := by decide

end
end Akita.CausalMaverick
