import Akita.ClampStarts

/-! I0263. Integer recovery of the exact five-limb norm in a smaller field. -/
namespace Akita.NormSums
open Finset
noncomputable section

def digits (z b h : ℤ) : Prop :=
  |z| ≤ 16255 ∧ -32768 ≤ b ∧ b < 32768 ∧ 0 ≤ h ∧ h ≤ 1235
def upper (b h : ℤ) := b + 54073*h - 33390077
def value (z b h : ℤ) := z + 16384*upper b h

/--
id: F1706
from: [I0263]
keywords: [signed state, overlap, redundant radix, five limbs]

Every admitted representation satisfies both the state and high-word bounds. -/
theorem valid (z b h : ℤ) (hd : digits z b h) :
    |upper b h| ≤ 33422845 ∧ |value z b h| ≤ 547599908735 := by
  unfold digits at hd
  unfold value upper
  simp only [abs_le] at hd ⊢
  omega

/--
id: F1707
from: [I0263]
keywords: [stream encoding, coverage, boundary saturation, signed quotient]

Clamp the intermediate quotient and cap its last block to cover both endpoints. -/
theorem cover (x : ℤ) (hx : |x| ≤ 547599908735) :
    ∃ z b h, digits z b h ∧ value z b h = x := by
  let y := max (-33422845) (min 33422845 ((x+8192)/16384))
  let h := min 1235 ((y+33422845)/54073)
  have hy : |y| ≤ 33422845 := by unfold y;rw [abs_le];omega
  refine ⟨x-16384*y,y-54073*h+33390077,h,?_,?_⟩
  · unfold digits
    constructor
    · unfold y;rw [abs_le] at hx ⊢;omega
    · unfold h;rw [abs_le] at hy;omega
  · unfold value upper
    ring

variable {I : Type*}
def sqs (s : Finset I) (f : I → ℤ) := ∑ i ∈ s, f i ^ 2
def join (z y : I → ℤ) (i : I) := z i + 16384*y i
def delta (s : Finset I) (z y : I → ℤ) := sqs s (join z y) - 2^28*sqs s y

/--
id: F1708
from: [I0263]
keywords: [quadratic form, cross term, small energy, integer lift]

Both short-word energies can be formed without a field wrap. -/
theorem small (s : Finset I) (hs : s.card ≤ 5120) (z y : I → ℤ)
    (hz : ∀ i ∈ s, |z i| ≤ 16255) (hy : ∀ i ∈ s, |y i| ≤ 33422845) :
    0 ≤ sqs s z ∧ sqs s z < 2^41 ∧ 0 ≤ sqs s y ∧ sqs s y ≤ 6000000000000000000 := by
  have bound (f : I → ℤ) (n : ℤ) (hf : ∀ i ∈ s, |f i| ≤ n) :
      0 ≤ sqs s f ∧ sqs s f ≤ 5120*n^2 := by
    refine ⟨sum_nonneg fun i _ => sq_nonneg _,?_⟩
    calc
      _ ≤ ∑ _i ∈ s, n^2 := by
        apply sum_le_sum
        intro i hi
        nlinarith [hf i hi, sq_abs (f i), abs_nonneg (f i)]
      _ ≤ 5120*n^2 := by
        rw [sum_const,nsmul_eq_mul]
        exact mul_le_mul_of_nonneg_right (by omega) (sq_nonneg n)
  have a := bound z _ hz
  have b := bound y _ hy
  omega

/--
id: F1709
from: [I0263]
keywords: [sum of squares, cross term, overflow avoidance, small correction]

Subtract the large term before summation so that all remaining products fit. -/
theorem expand (s : Finset I) (z y : I → ℤ) :
    delta s z y = ∑ i ∈ s, (z i ^ 2 + 32768 * z i * y i) := by
  unfold delta sqs join
  rw [mul_sum,← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F1710
from: [I0263, F1709]
keywords: [weighted squares, bounded cross term, energy discrepancy, signed accumulator]

After binding the high-word energy, the lower contribution fits with
a margin even when the high-word sum is at its public bound. -/
theorem boundDelta (s : Finset I) (z y : I → ℤ)
    (hz : sqs s z < 2^41) (hy : sqs s y < 2^52) :
    |delta s z y| < 2^62 := by
  rw [expand]
  calc
    _ ≤ ∑ i ∈ s, |z i ^ 2 + 32768*z i*y i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ s, ((1+2^20)*z i^2 + 2^8*y i^2) := by
      apply sum_le_sum
      intro i hi
      rw [abs_le]
      constructor
      · nlinarith [sq_nonneg (1024*z i+16*y i),sq_nonneg (z i)]
      · nlinarith [sq_nonneg (1024*z i-16*y i)]
    _ < _ := by
      rw [sum_add_distrib,← mul_sum,← mul_sum]
      unfold sqs at hz hy
      omega

/--
id: F1711
from: [I0263, F1710]
keywords: [honest norm, high sum bound, low sum bound, 78-bit energy]

Every allowed row has labels fitting the public bounds. -/
theorem honest (s : Finset I) (z y : I → ℤ)
    (hz : sqs s z < 2^41) (hx : sqs s (join z y) + 53687 < 2^78) :
    sqs s y < 2^52 ∧ |delta s z y| < 2^62 := by
  have h : 2^28*sqs s y ≤ 2*sqs s (join z y)+2*sqs s z := by
    unfold sqs join
    rw [mul_sum,mul_sum,mul_sum,← sum_add_distrib]
    apply sum_le_sum
    intro i hi
    nlinarith [sq_nonneg (2*z i+16384*y i)]
  have hy : sqs s y < 2^52 := by omega
  exact ⟨hy,boundDelta _ _ _ hz hy⟩

/--
id: F1712
from: [I0263, F0058, F1708, F1710]
keywords: [two norm labels, exact integer energy, field alias, modular recovery]

Lift the high-word sum first. Only then can the bound on the difference
certify the exact integer sum of squares. -/
theorem exactEnergy (s : Finset I) (hs : s.card ≤ 5120) (z y : I → ℤ)
    (hz : ∀ i ∈ s, |z i| ≤ 16255) (hy : ∀ i ∈ s, |y i| ≤ 33422845)
    (u d : ℤ) (hu : 0 ≤ u ∧ u < 2^52) (hd : |d| < 2^62)
    (a : (sqs s y : ZMod RoundTie.P) = u) (b : (delta s z y : ZMod RoundTie.P) = d) :
    sqs s (join z y) = 2^28*u+d := by
  obtain ⟨_,h1,h2,h3⟩ := small _ hs _ _ hz hy
  have h4 := Parity.no_wrap (M:=6000000000000000000) (by rw [abs_le];omega)
    (by rw [abs_le];omega) (by decide) a
  have h5 := boundDelta _ _ _ h1 (show sqs s y < 2^52 by omega)
  have h6 := Parity.no_wrap (M:=2^62) h5.le hd.le (by decide) b
  unfold delta at h6
  omega

/--
id: F1713
from: [I0263]
keywords: [square root, norm reciprocal, rounding bound, scale exponent]

The root and rounded reciprocal imply a small product and an admitted
quotient for every member of the row, even with exponent 44. -/
theorem quotient (x s h k q : ℤ) (hx : x^2 ≤ s) (hs : s+53687 < 2^78)
    (hh : 0 < h) (root : h^2 ≤ s+53687 ∧ s+53687 < (h+1)^2)
    (hk : k=2^43 ∨ k=2^44) (hq : q=(k+h/2)/h) :
    |x*q| ≤ 2^44+2^38 ∧ |(x*q+2^31)/2^32| ≤ 4160 := by
  have hc : h < 2^39 := by
    by_contra! bad
    nlinarith [root.1]
  have bound : |x| ≤ h := by
    rw [abs_le]
    constructor <;> by_contra! bad <;> nlinarith [root.2]
  have hq0 : 0 ≤ q := by rw [hq];exact Int.ediv_nonneg (by omega) hh.le
  have hq1 : q*h ≤ k+h/2 := by
    rw [hq]
    exact Int.ediv_mul_le _ (by omega)
  have h0 : |x*q| ≤ 2^44+2^38 := by
    rw [abs_mul,abs_of_nonneg hq0]
    exact (mul_le_mul_of_nonneg_right bound hq0).trans (by rw [mul_comm];omega)
  refine ⟨h0,?_⟩
  rw [abs_le] at h0 ⊢
  omega

/--
id: F1714
from: [I0263, F0058]
keywords: [integer rounding, signed remainder digits, reciprocal, norm lift]

Two centered 16-bit digits and the table quotient are sufficient to
enforce the exact right shift. -/
theorem rounded (v w a b : ℤ) (hv : |v| ≤ 2^44+2^38) (hw : |w| ≤ 4160)
    (ha : -32768 ≤ a ∧ a < 32768) (hb : -32768 ≤ b ∧ b < 32768)
    (he : ((v+2^31 : ℤ) : ZMod RoundTie.P) = ((2^32*w+a+32768+65536*(b+32768) : ℤ) : ZMod RoundTie.P)) :
    (v+2^31)/2^32 = w := by
  rw [abs_le] at hv hw
  have h := Parity.no_wrap (M:=2^46) (by rw [abs_le];omega) (by rw [abs_le];omega) (by decide) he
  omega

/--
id: F1715
from: [I0263, F1681]
keywords: [bounded adjacent states, output projection, down projection, integer increment]

A field increment carrying no integer range guarantee of its own can be
interpreted as the difference between the two bounded states. -/
theorem increment (x y a b t h : ℤ) (d : ZMod RoundTie.P)
    (hx : |x| ≤ 547599908735) (hy : |y| ≤ 547599908735) (link : (x : ZMod RoundTie.P)+d=y)
    (hb : 0 ≤ b ∧ b < 131072) (ht : 0 < t) (hh : t*(2*h)=131072)
    (ha : |t*(a+h)| ≤ 2^62-1)
    (e : ((t*(a+h) : ℤ) : ZMod RoundTie.P) = 131072*d+b) :
    (a+h)/(2*h) = y-x := by
  have eq : d = ((y-x : ℤ) : ZMod RoundTie.P) := by rw [Int.cast_sub,← link];abel
  refine (StateLink.rounded x y a b t h (by omega) (by omega) hb ht hh ha ?_).1
  rw [e,eq]
  push_cast
  rfl

/--
id: F1716
from: [I0263]
keywords: [attention output, clipped value, fixed point, range proof]

The clamp graph alone also checks all operands of the output projection. -/
theorem fixed (o : ℤ) : ClampStarts.clip o = o ↔ |o| ≤ 2047 := by
  unfold ClampStarts.clip
  rw [abs_le]
  omega

/--
id: F1717
from: [I0263]
keywords: [signed response, uint64 offsets, sparse shifts, norm trace]

342 polynomials require widened source indexing. The signed response
still fits int32 even when all shifts choose a largest magnitude digit. -/
theorem response {I : Type*} (s : Finset I) (n : s.card ≤ 342*4*31)
    (x : I → ℤ) (hx : ∀ i ∈ s, |x i| ≤ 32768) :
    2^32 < (342:ℕ)*2^24 ∧ |∑ i ∈ s, x i| < 2^31 := by
  refine ⟨by decide,?_⟩
  calc
    _ ≤ ∑ i ∈ s, |x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (32768:ℤ) := sum_le_sum hx
    _ < _ := by rw [sum_const,nsmul_eq_mul];omega

end
end Akita.NormSums
