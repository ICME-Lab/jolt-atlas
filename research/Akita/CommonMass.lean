import Akita.RoundTie
import Mathlib.Tactic.Ring

/-! I0435. Two neighboring normalization columns, a dyadic total,
one visible anchor and a single rounding after the output projection. -/
namespace Akita.CommonMass
open Finset
variable {J C : Type*} [Fintype J] [Fintype C]

/--
id: F2957
from: [I0435, E00049, E00052]
keywords: [log partition, shifted exponential, threshold uniqueness]

Consecutive row totals certify the same threshold even on a plateau. -/
theorem first (f : ℤ → ℤ) (hf : Antitone f) (A i j : ℤ)
    (hi : f i ≤ A ∧ A < f (i-1)) (hj : f j ≤ A ∧ A < f (j-1)) :
    i=j := by
  rcases lt_trichotomy i j with lt|eq|gt
  · have := hf (show i ≤ j-1 by omega)
    omega
  · exact eq
  · have := hf (show j ≤ i-1 by omega)
    omega

def portion (K A Z Y : ℤ) := K*(A-Z)/(Y-Z)
def left (K A Z Y : ℤ) := K*(A-Z)%(Y-Z)

/--
id: F2958
from: [I0435, E03023, E03025]
keywords: [dyadic interpolation, consecutive mass, anchor remainder]

Interpolate toward the preceding table and keep only a single
remainder smaller than the distance between the two masses. -/
theorem split (K A Z Y : ℤ) (hk : 0 < K) (hz : Z ≤ A) (hy : A < Y) :
    0 ≤ portion K A Z Y ∧ portion K A Z Y < K ∧
    0 ≤ left K A Z Y ∧ left K A Z Y < Y-Z ∧
    (K-portion K A Z Y)*Z + portion K A Z Y*Y + left K A Z Y = K*A := by
  have hp : 0 < Y-Z := by omega
  refine ⟨Int.ediv_nonneg (mul_nonneg hk.le (by omega)) hp.le,
    (Int.ediv_lt_iff_lt_mul hp).mpr (mul_lt_mul_of_pos_left (by omega) hk),
    Int.emod_nonneg _ hp.ne', Int.emod_lt_of_pos _ hp, ?_⟩
  have e : left K A Z Y + (Y-Z)*portion K A Z Y = K*(A-Z) := Int.emod_add_mul_ediv _ _
  linear_combination e

section Mass
variable [DecidableEq J]
def weight (e f : J → ℤ) (a : J) (K k d : ℤ) (j : J) :=
  (K-k)*e j + k*f j + if j=a then d else 0

/--
id: F2959
from: [I0435, F2958]
keywords: [attention, exact mass, nonnegative coefficients, constant preservation]

The interpolated row and one visible correction define nonnegative
integer weights of total mass independent of the head and position. -/
theorem total (e f : J → ℤ) (a : J) (K A : ℤ) (hk : 0 < K)
    (he : ∀ j, 0 ≤ e j) (hf : ∀ j, 0 ≤ f j)
    (hz : ∑ j, e j ≤ A) (hy : A < ∑ j, f j) :
    let k := portion K A (∑ j, e j) (∑ j, f j)
    let d := left K A (∑ j, e j) (∑ j, f j)
    (∀ j, 0 ≤ weight e f a K k d j) ∧ ∑ j, weight e f a K k d j = K*A := by
  obtain ⟨kl,ku,dl,_,eq⟩ := split K A _ _ hk hz hy
  dsimp only
  constructor
  · intro j
    exact add_nonneg (add_nonneg (mul_nonneg (sub_nonneg.mpr ku.le) (he j))
      (mul_nonneg kl (hf j))) (by split <;> omega)
  · simpa only [weight, sum_add_distrib, ← mul_sum, sum_ite_eq', mem_univ,
      if_true] using eq
end Mass

section Error
variable {R : Type*} [Field R] [LinearOrder R] [IsStrictOrderedRing R]

/--
id: F2960
from: [I0435, E03025]
keywords: [exponential quantization, interpolation, absolute error]

Two rounded multiples of the same ideal profile retain a uniform
half-unit error per unit of interpolation weight. -/
theorem blend (e f a b p K k : R) (hk : 0 ≤ k) (hu : k ≤ K)
    (he : |e-a*p| ≤ 1/2) (hf : |f-b*p| ≤ 1/2) :
    |(K-k)*e+k*f-((K-k)*a+k*b)*p| ≤ K/2 := by
  rw [show (K-k)*e+k*f-((K-k)*a+k*b)*p =
      (K-k)*(e-a*p)+k*(f-b*p) by ring]
  apply (abs_add_le _ _).trans
  rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr hu), abs_of_nonneg hk]
  exact (add_le_add (mul_le_mul_of_nonneg_left he (sub_nonneg.mpr hu))
    (mul_le_mul_of_nonneg_left hf hk)).trans_eq (by ring)

/--
id: F2961
from: [I0435, F2960, E03025]
keywords: [normalization, total variation, fixed total, anchor]

Given entrywise errors against a common multiple L of a probability
vector, the fixed-mass row has L1 error at most nK plus twice the
residual, measured in units of the integer weights. -/
theorem variation [DecidableEq J] (w p : J → R) (a : J) (M L K d : R)
    (hp : ∀ j, 0 ≤ p j) (norm : ∑ j, p j = 1) (total : ∑ j, w j = M)
    (err : ∀ j, |w j - L*p j| ≤ K/2 + if j=a then d else 0) :
    ∑ j, |w j - M*p j| ≤ (Fintype.card J : R)*K + 2*d := by
  have h : ∑ j, |w j - L*p j| ≤ (Fintype.card J : R)*(K/2) + d := by
    apply (sum_le_sum (s:=univ) fun j _ => err j).trans_eq
    simp [sum_add_distrib]
  have m : |L-M| ≤ (Fintype.card J : R)*(K/2) + d := by
    rw [abs_sub_comm]
    have t := (abs_sum_le_sum_abs (fun j => w j - L*p j) univ).trans h
    simpa only [sum_sub_distrib, ← mul_sum, total, norm, mul_one] using t
  calc
    _ ≤ ∑ j, (|w j-L*p j| + |L-M| * p j) := by
      apply sum_le_sum
      intro j _
      rw [show w j-M*p j = w j-L*p j + (L-M)*p j by ring]
      exact (abs_add_le _ _).trans_eq (by rw [abs_mul,abs_of_nonneg (hp j)])
    _ ≤ _ := by
      rw [sum_add_distrib, ← mul_sum, norm, mul_one]
      exact (add_le_add h m).trans_eq (by ring)
end Error

/--
id: F2962
from: [I0435, F2959, F0694, I0286]
keywords: [fused output projection, attention, projected values, public correction]

Move the projected output matrix weights inside both reads. The
diagonal is an explicit term and requires no direction of its own. -/
theorem project {R : Type*} [CommRing R] (w : C → R)
    (v : J → C → R) (a : J) (e f : J → R) (K k d : R) :
    ∑ c, w c * ((∑ j, ((K-k)*e j+k*f j)*v j c) + d*v a c) =
      (K-k)*(∑ j, e j*(∑ c, w c*v j c)) +
      k*(∑ j, f j*(∑ c, w c*v j c)) + d*(∑ c, w c*v a c) := by
  simp only [mul_add, mul_sum, sum_add_distrib, add_mul]
  rw [sum_comm (s:=univ) (t:=univ) (f:=fun c j => w c * ((K-k)*e j * v j c)),
      sum_comm (s:=univ) (t:=univ) (f:=fun c j => w c * (k*f j * v j c))]
  simp only [mul_assoc, mul_comm, mul_left_comm]

/--
id: F2963
from: [I0435, F2959, F0159]
keywords: [accumulator, projected value, signed lift, column envelope]

The per-channel value peaks and absolute output matrix entries suffice
to bound every product before the unique final rounding. -/
theorem bound (w : C → ℤ) (v p : C → J → ℤ) (m : C → ℤ) (M : ℤ)
    (hp : ∀ c j, 0 ≤ p c j) (ht : ∀ c, ∑ j, p c j = M)
    (hv : ∀ c j, |v c j| ≤ m c) :
    |∑ c, w c*(∑ j, p c j*v c j)| ≤ M*(∑ c, |w c| * m c) := by
  apply (abs_sum_le_sum_abs _ _).trans
  rw [mul_sum]
  apply sum_le_sum
  intro c _
  have h : |∑ j, p c j*v c j| ≤ M*m c := by
    apply (abs_sum_le_sum_abs _ _).trans
    rw [← ht c, sum_mul]
    exact sum_le_sum fun j _ => by
      rw [abs_mul,abs_of_nonneg (hp c j)]
      exact mul_le_mul_of_nonneg_left (hv c j) (hp c j)
  rw [abs_mul]
  exact (mul_le_mul_of_nonneg_left h (abs_nonneg _)).trans_eq (by ring)

/--
id: F2964
from: [I0435, F0058, F0160, F2963]
keywords: [round after projection, dyadic denominator, 40 bits, integer lift]

At Q28 probability mass and Q12 output weights, 40 remainder bits
verify one signed result if the projected accumulator is bounded. -/
theorem wide (x y r : ℤ) (hx : |x| ≤ 2^62) (hy : |y| ≤ 2^22)
    (hr : 0 ≤ r ∧ r < 2^40)
    (eq : (x : ZMod RoundTie.P) = ((2^40*y+r-2^39 : ℤ) : ZMod RoundTie.P)) :
    y = (x+2^39)/2^40 ∧ r = (x+2^39)%2^40 := by
  have h := Parity.no_wrap (M := 2^62+2^39) (by omega)
    (by rw [abs_le] at hy ⊢; omega) (by decide) eq
  omega

/--
id: F2965
from: [I0435, F0058, F0160, F2963]
keywords: [two digits, 32-bit remainder, integer lift, fused projection]

Q20 mass leaves exactly two radix-65536 positions at Q12 output weights. -/
theorem short (x y r : ℤ) (hx : |x| ≤ 2^62) (hy : |y| ≤ 2^23)
    (hr : 0 ≤ r ∧ r < 2^32)
    (eq : (x : ZMod RoundTie.P) = ((2^32*y+r-2^31 : ℤ) : ZMod RoundTie.P)) :
    y = (x+2^31)/2^32 ∧ r = (x+2^31)%2^32 := by
  have h := Parity.no_wrap (M := 2^62) hx
    (by rw [abs_le] at hy ⊢; omega) (by decide) eq
  omega
end Akita.CommonMass
