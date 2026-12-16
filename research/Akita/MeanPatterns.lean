import Akita.SparseMean
import Akita.AffineLookup

/-! I0495. A shared partial prescription and an untrusted row scale. -/
namespace Akita.MeanPatterns
open RoundTie SparseMean Finset
noncomputable section

abbrev limit : ℤ := 2^46+2^44

/--
id: F3358
from: [I0495, F0058, F3353, F3356, E03519, E03523]
keywords: [hidden scale, field division, asymmetric bound, private overlap, virtual range]

The multiplier is an arbitrary field element. Only its product with m
has a small positive representative, supplied by the two row words.
-/
theorem recover (m x u v t y : ℤ) (r : ZMod P)
    (hm : 0 < m ∧ m ≤ 2^18) (hx : |x| ≤ limit)
    (hu : word u) (hv : word v) (ht : 0 ≤ t ∧ t ≤ u+v) (hy : word y)
    (a : r*m=((B+u+v:ℤ):ZMod P)) (b : r*x=((y+t:ℤ):ZMod P)) :
    0 ≤ x ∧ x < m := by
  have eq : (((B+u+v)*x:ℤ):ZMod P)=((m*(y+t):ℤ):ZMod P) := by
    rw [Int.cast_mul,Int.cast_mul,a.symm,b.symm]
    ring
  have h : 0 < B+u+v ∧ B+u+v ≤ 3*65536 := by
    unfold word B at hu hv
    unfold B
    omega
  have l : |(B+u+v)*x| ≤ 3*65536*limit := by
    rw [abs_mul,abs_of_pos h.1]
    exact mul_le_mul h.2 hx (abs_nonneg _) (by decide)
  have w : 0 ≤ y+t ∧ y+t < B+u+v := by unfold word at hy; omega
  have k : |m*(y+t)| ≤ 2^36 := by
    rw [abs_mul,abs_of_pos hm.1,abs_of_nonneg w.1]
    exact (mul_le_mul hm.2 (w.2.le.trans h.2) w.1 (by decide)).trans (by decide)
  have d := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ P).mp eq
  have same : (B+u+v)*x=m*(y+t) := by
    rw [abs_le] at l k
    unfold limit at l
    unfold P at d
    exact (sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs d (by omega))).symm
  refine ⟨(mul_nonneg_iff_of_pos_left h.1).mp ?_,(mul_lt_mul_iff_right₀ h.1).mp ?_⟩
  · rw [same]; exact mul_nonneg hm.1.le w.1
  · rw [same,mul_comm (B+u+v)]
    exact mul_lt_mul_of_pos_left w.2 hm.1

/--
id: F3359
from: [I0495, F3345, F3346, F3351, E03523]
keywords: [doubled slack, Q10 attention, loose output, signed value, denominator]

Two ways to satisfy the lifted bound for the doubled slack.
-/
theorem doubled (n d o : ℤ) (hd : 0 < d ∧ d ≤ 130048)
    (bounds : (|n| ≤ d*2^23 ∧ |o| ≤ RotaryRectangle.cap) ∨
      (|n| ≤ d*2^27 ∧ |o| ≤ 2^27)) : |Quotient.lo n d o| ≤ limit := by
  unfold Quotient.lo limit
  rw [mul_assoc 2 d o,abs_le]
  rcases bounds with ⟨a,b⟩|⟨a,b⟩
  · have z : |d*o| ≤ 130048*RotaryRectangle.cap := by
      rw [abs_mul,abs_of_pos hd.1]
      exact mul_le_mul hd.2 b (abs_nonneg _) (by decide)
    unfold RotaryRectangle.cap at z
    rw [abs_le] at z a
    omega
  · have z : |d*o| ≤ 130048*2^27 := by
      rw [abs_mul,abs_of_pos hd.1]
      exact mul_le_mul hd.2 b (abs_nonneg _) (by decide)
    rw [abs_le] at z a
    omega

/--
id: F3360
from: [I0495, F0648, F3358, F3359, E03519]
keywords: [doubled denominator, hidden scale, exact attention, parity-free check]

No parity check is needed on rows covered by the doubled variant.
-/
theorem direct (n d o u v t y : ℤ) (r : ZMod P)
    (hd : 0 < d ∧ d ≤ 130048) (h : |Quotient.lo n d o| ≤ limit)
    (hu : word u) (hv : word v) (ht : 0 ≤ t ∧ t ≤ u+v) (hy : word y)
    (a : r*((2*d:ℤ):ZMod P)=((B+u+v:ℤ):ZMod P))
    (b : r*(Quotient.lo n d o : ZMod P)=((y+t:ℤ):ZMod P)) :
    o=(2*n+d)/(2*d) := by
  have z := recover _ _ _ _ _ _ r (by omega) h hu hv ht hy a b
  apply (Quotient.rounding n d o 1024 hd).mp
  unfold Quotient.hi
  omega

/--
id: F3361
from: [I0495, F1755, F1756, F2473, F3345, F3358, E03519, E03523]
keywords: [half denominator, integer parity, shared overlap, secret row scale]

With an authenticated half, even a loose value and output fit.
-/
theorem half (n d o u v t y h e : ℤ) (r : ZMod P)
    (hd : 0 < d ∧ d ≤ 130048)
    (hn : |n| ≤ d*RotaryRectangle.cap) (ho : |o| ≤ RotaryRectangle.cap)
    (hh : word h) (he : 0 ≤ e ∧ e < 2)
    (hp : ((2*h+e:ℤ):ZMod P)=(d:ZMod P))
    (hu : word u) (hv : word v) (ht : 0 ≤ t ∧ t ≤ u+v) (hy : word y)
    (a : r*d=((B+u+v:ℤ):ZMod P))
    (b : r*((n+h-d*o:ℤ):ZMod P)=((y+t:ℤ):ZMod P)) :
    o=(2*n+d)/(2*d) := by
  have p : 2*h+e=d := by
    simpa using IntervalStride.parity d 0 h e (by omega)
      (by unfold SharedDivisor.low; omega) hh he (by simpa using hp)
  have z : |d*o| ≤ 130048*RotaryRectangle.cap := by
    rw [abs_mul,abs_of_pos hd.1]
    exact mul_le_mul hd.2 ho (abs_nonneg _) (by decide)
  have size : |n+h-d*o| ≤ limit := by
    unfold RotaryRectangle.cap at hn z
    unfold limit
    rw [abs_le] at z hn ⊢
    omega
  exact (IntervalStride.half n d o h e hd.1 p he).mp
    (recover d _ _ _ _ _ r (by omega) size hu hv ht hy a b)

/--
id: F3362
from: [I0495, F3352, F3353, E03519, E03522]
keywords: [partial Boolean prescription, forced tails, interval overlap, shared selector]

A scaled valid value needs only one specified bit, or neither bit.
-/
theorem allowed (a Y : ℤ) (hy : 0 ≤ Y ∧ Y < B+a) (b : Bool) :
    word (Y - if b then a else 0) ↔
      (B ≤ Y → b=true) ∧ (Y < a → b=false) := by
  unfold word at *
  cases b <;> simp <;> omega

/--
id: F3363
from: [I0495, I0334, F3362, E03522]
keywords: [conflict graph, compatible prescriptions, common mask, partial assignment]

For fixed orientations it suffices to rule out every pair of
opposite forced bits on a common coordinate, including the diagonal.
-/
theorem compatible {I J : Type*} (yes no : I → J → Prop) :
    (∃ b : J → Bool, ∀ i j, (yes i j → b j=true) ∧ (no i j → b j=false)) ↔
      ∀ i k j, yes i j → ¬ no k j := by
  classical
  constructor
  · rintro ⟨b,h⟩ i k j u v
    have l := (h i j).1 u
    have r := (h k j).2 v
    simp [l] at r
  · intro ok
    refine ⟨fun j => decide (∃ i, yes i j),?_⟩
    intro i j
    constructor
    · intro h
      exact decide_eq_true ⟨i,h⟩
    · intro h
      exact decide_eq_false fun ⟨k,hk⟩ => ok k i j hk h

/--
id: F3364
from: [I0495, F1967, F2364, F3357, E03521, E03522]
keywords: [separable projection, shared dictionary, weighted lookup, partial assignment]

One public function of the bound index handles the correction for
an entire feature point. Other numerators remain on their prior read.
-/
theorem terminal {R I J K : Type*} [CommRing R] [Fintype I] [Fintype J]
    (p : I → R) (w : J → R) (r u v : I → R) (x : I → J → R)
    (k : I → K) (mask : K → J → R) :
    (∑ i, p i*∑ j, w j*(r i*x i j-u i-(v i-u i)*mask (k i) j)) =
    (∑ i, p i*(r i*(∑ j, w j*x i j)-u i*(∑ j, w j))) -
    ∑ i, p i*(v i-u i)*(∑ j, w j*mask (k i) j) := by
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [mul_sum,← sum_sub_distrib]
  exact sum_congr rfl fun _ _ => by ring

end
end Akita.MeanPatterns
