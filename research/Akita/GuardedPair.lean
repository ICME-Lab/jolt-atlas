import Akita.IntervalStride
import Akita.CoupledRounding
import Akita.ValueDirection

/-! I0480. A pair of exact remainder tests with a common middle word. -/
namespace Akita.GuardedPair
open SharedDivisor IntervalStride Finset

def plan (B b C t D : ℤ) : Prop :=
  0 < B ∧ 0 < b ∧ 0 < C ∧ C ≤ B*b ∧ 0 < t ∧ t ≤ B*b ∧ B-b ≤ t ∧
    D = B*b+t+C*(B-1)

/--
id: F3278
from: [I0480, F3015, E03411, E03412]
keywords: [paired residual, common middle digit, signed lift, ordinary branch]

Every combination of the three tested words gives a valid remainder.
-/
theorem ordinary {B b C t D x y h : ℤ} (p : plan B b C t D)
    (hx : low B x) (hy : low B y) (hh : low B h) :
    low D (x+b*y+C*h) := by
  obtain ⟨_,hb,hC,_,_,_,ht,hd⟩ := p
  have a := mul_nonneg hb.le hy.1
  have c := mul_nonneg hC.le hh.1
  have b₁ := mul_le_mul_of_nonneg_left (show y ≤ B-1 by unfold low at hy; omega) hb.le
  have c₁ := mul_le_mul_of_nonneg_left (show h ≤ B-1 by unfold low at hh; omega) hC.le
  rw [mul_sub,mul_one,mul_comm b B] at b₁
  unfold low at hx ⊢
  omega

/--
id: F3279
from: [I0480, F1737, F1749, E03411, E03412]
keywords: [overlapping intervals, radix split, edge switch, completeness]

A shifted two-digit decomposition covers the entire range. The two
radices may be reversed, as needed by the other channel.
-/
theorem edge {B b C t D U V : ℤ} (p : plan B b C t D) (hu : 0 < U)
    (e : U*V=B*b) (r : ℤ) :
    low D r ↔ ∃ h s a, low B h ∧ low 2 s ∧ low V a ∧ low U (r-C*h-t*s-U*a) := by
  obtain ⟨hB,_,hC,hc,ht,hs,_,hd⟩ := p
  rw [hd,← image (B*b+t) (B-1) C r (by omega) ⟨hC,by omega⟩]
  unfold enc
  simp_rw [show ∀ y, low (B*b+t) y ↔ enc (B*b) 1 t y from fun y => by
    simpa using (image (B*b) 1 t y (by decide) ⟨ht,hs⟩).symm]
  have small (z) : low (B*b) z ↔ ∃ a, low V a ∧ low U (z-U*a) := by
    simpa only [mul_zero,e,low] using (digit U 0 V z hu).symm
  simp only [enc,small]
  simp only [low]
  constructor
  · rintro ⟨h,h₀,h₁,s,s₀,s₁,a,ha,hz⟩
    exact ⟨h,s,a,by omega,by omega,ha,hz⟩
  · rintro ⟨h,s,a,hh,hss,ha,hz⟩
    exact ⟨h,hh.1,by omega,s,hss.1,by omega,a,ha,hz⟩

/--
id: F3280
from: [I0480, F3278, F3279, E03411]
keywords: [40-bit quotient, shared word, Q12 value, fixed denominator]

The near-maximal stride uses the same range at all five roles.
-/
theorem fixed : plan 65536 256 16777215 65535 (2^40) := by
  unfold plan
  norm_num

/--
id: F3281
from: [I0480, F2853, F3278, F3279, E03412, E03413]
keywords: [Gated DeltaNet, window radix, affine divisor, precision, mantissa]

Any multiple of 65536 in the full window interval has an affine plan.
-/
theorem affine (z : ℤ) (hz : 2^39 ≤ 65536*z ∧ 65536*z ≤ 2^40) :
    plan 65536 256 (z-129) (z-8323201) (65536*z) := by
  unfold plan
  omega

/--
id: F3282
from: [I0480, F2282, E03415]
keywords: [base field, extension tag, singleton, typed lookup, multiplicity]

Each marked key consumes a singleton. Its public count precludes
any ordinary key from taking that label.
-/
theorem marked {K F I : Type*} [Field K] [Field F] [DecidableEq F]
    (f : K →+* F) (ρ : F) (outside : ∀ k, f k ≠ ρ)
    (s a : Finset I) (sub : a ⊆ s) (x : I → K) (key : I → F)
    (mark : ∀ i ∈ a, key i = f (x i)+ρ)
    (valid : ∀ i ∈ a, key i=ρ ∨ ∃ k, key i=f k)
    (count : #{i ∈ s | key i=ρ} ≤ a.card) :
    (∀ i ∈ a, x i=0) ∧ {i ∈ s | key i=ρ} = a := by
  have hit (i) (hi : i ∈ a) : key i=ρ := by
    rcases valid i hi with h|⟨k,h⟩
    · exact h
    · exact (outside (k-x i) (by rw [map_sub,←h,mark i hi]; ring)).elim
  have h : a ⊆ {i ∈ s | key i=ρ} := fun i hi => mem_filter.mpr ⟨sub hi,hit i hi⟩
  refine ⟨?_,(eq_of_subset_of_card_le h count).symm⟩
  intro i hi
  have e := hit i hi
  rw [mark i hi,add_eq_right] at e
  exact (map_eq_zero_iff f f.injective).mp e

/--
id: F3283
from: [I0480, F3016, E03410, E03411]
keywords: [virtual low words, linear terminal, common numerator, paired range]

Read the two independent virtual digits and the middle source together.
Public displacements have no effect on the numerator coefficients.
-/
theorem terminal {F : Type*} [Field F] (p q a b x y z l r c d h k u v : F)
    (hb : b ≠ 0) (left : l=x+a*y+c*h+u) (right : r=y+b*z+d*k+v) :
    p*x + q*z =
      p*l + q/b*r - (p*a+q/b)*y - p*c*h - q/b*d*k - p*u - q/b*v := by
  rw [left,right]
  field_simp
  ring

/--
id: F3284
from: [I0480, F3017, F3280, E03414]
keywords: [difference lattice, collision, finite box, residue holes]

All differences giving the same ordinary pair are in a seven-point set.
The high words determine the three low differences.
-/
theorem kernel (x y z h k : ℤ) (hx : |x| < 65536) (hy : |y| < 65536)
    (hz : |z| < 65536) (left : x+256*y+16777215*h=0)
    (right : y+256*z+16777215*k=0) :
    |h| ≤ 1 ∧ |k| ≤ 1 ∧ |h-k| ≤ 1 ∧
    x = -65535*h+65280*k ∧ y = -65280*h-255*k ∧ z = 255*h-65535*k := by
  rw [abs_lt] at hx hy hz
  have hh : -1 ≤ h ∧ h ≤ 1 := by omega
  have hk : -1 ≤ k ∧ k ≤ 1 := by omega
  have gap : -1 ≤ h-k ∧ h-k ≤ 1 := by omega
  let w := z-255*h+65535*k
  have wp : x = -65535*h+65280*k+65536*w := by dsimp [w]; omega
  have yp : y = -65280*h-255*k-256*w := by dsimp [w]; omega
  have zw : w=0 := by
    by_cases e : h=1
    · dsimp [w] at *; omega
    by_cases d : h= -1
    · dsimp [w] at *; omega
    dsimp [w] at *
    omega
  simp only [abs_le]
  dsimp [w] at zw
  omega

/--
id: F3285
from: [I0480, F2853, F3281, E03417]
keywords: [mantissa parity, window exponent, maximal stride, affine lookup]

The tight W=9 stride requires just one additional bit of the mantissa.
-/
theorem tight (s : ℤ) (hs : 256 ≤ s ∧ s ≤ 512) :
    let D := 2^31*s
    let C := 32768*s+s/2-257
    let t := 65279+32768*(s%2)+s/2
    C = (D-1)/65535-257 ∧ plan 65536 256 C t D := by
  dsimp [plan]
  omega

end Akita.GuardedPair
