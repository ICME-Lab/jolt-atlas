import Akita.IntervalStride
import Akita.DeltaInnovation

/-! I0423. Move clock precision without growing the residual catalog. -/
namespace Akita.WindowRadix
open SharedDivisor RoundTie Finset

def stride (D : ℤ) := (D-2^28)/4096

/--
id: F2853
from: [I0423, F2687, F2789]
keywords: [window exponent, dyadic normalization, mantissa, fixed range]

Take p equal to the window power of two and H the minimum mantissa.
The divisor range is invariant when pH is fixed.
-/
theorem scale (p H s : ℤ) (pos : 0 < p) (eq : p*H=2^17)
    (mant : H ≤ s ∧ s ≤ 2*H) :
    let D := 2^22*p*s
    2^39 ≤ D ∧ D ≤ 2^40 ∧ D%4096=0 := by
  have l := mul_le_mul_of_nonneg_left mant.1 pos.le
  have h := mul_le_mul_of_nonneg_left mant.2 pos.le
  dsimp
  rw [mul_assoc]
  rw [show p*(2*H)=2*(p*H) by ring] at h
  omega

/--
id: F2854
from: [I0423, F1737, F1749, F2762]
keywords: [overlapping intervals, three digits, variable stride, fixed range]

Two 14-bit low tests and one 4097-entry high test describe the entire interval.
No high digit is conditioned on the mantissa.
-/
theorem cover (D X : ℤ) (lo : 2^39 ≤ D) (cap : D ≤ 2^40) (mul : D%4096=0) :
    (∃ h a, low 4097 h ∧ low 16384 a ∧ low 16384 (X-stride D*h-16384*a)) ↔
      low D X := by
  have w : 0 < stride D ∧ stride D ≤ 2^28 := by unfold stride; omega
  have e : 2^28+stride D*4096=D := by unfold stride; omega
  have ci := IntervalStride.image (2^28) 4096 _ X (by decide) w
  rw [e] at ci
  have inner (h : ℤ) :
      (∃ a, low 16384 a ∧ low 16384 (X-stride D*h-16384*a)) ↔
        low (2^28) (X-stride D*h) := by
    have k := digit 16384 0 16384 (X-stride D*h) (by decide)
    rw [mul_zero] at k
    exact k
  rw [← ci]
  constructor
  · rintro ⟨h,a,hh,ha,hr⟩
    unfold low at hh
    exact ⟨h,hh.1,by omega,(inner h).mp ⟨a,ha,hr⟩⟩
  · rintro ⟨h,hp,hq,hr⟩
    obtain ⟨a,ha,r⟩ := (inner h).mpr hr
    exact ⟨h,a,⟨hp,by omega⟩,ha,r⟩

/--
id: F2855
from: [I0423, F2854, F1755]
keywords: [centered division, negative tie, signed remainder, overlapping digits]

The result also holds for negative numerators including negative half ties.
-/
theorem centered (D E : ℤ) (lo : 2^39 ≤ D) (cap : D ≤ 2^40) (mul : D%4096=0) :
    (∃ h a, low 4097 h ∧ low 16384 a ∧
      low 16384 (E+D/2-stride D*h-16384*a)) ↔ -D ≤ 2*E ∧ 2*E < D := by
  rw [cover _ _ lo cap mul]
  unfold low
  omega

/--
id: F2856
from: [I0423, F2855, F2687]
keywords: [causal lift, congruence, projected residual, nearest quotient, Akita]

The modular representation supplies a bounded error for the causal lift.
The virtual low value is checked as a field element. No lift of the true numerator is assumed.
-/
theorem checked (D N o h a r : ℤ) (lo : 2^39 ≤ D) (cap : D ≤ 2^40) (mul : D%4096=0)
    (ho : |(o:ℝ)| ≤ 8388608) (hh : low 4097 h) (ha : low 16384 a) (hr : low 16384 r)
    (res : (((N-D*o+D/2-stride D*h-16384*a : ℤ) : ZMod P)) = r) :
    DeltaLift.checked ((N:ℝ)/D) o := by
  let E := r-D/2+stride D*h+16384*a
  have bound := (centered D E lo cap mul).mp
    ⟨h,a,hh,ha,by rw [show E+D/2-stride D*h-16384*a=r by unfold E;ring]; exact hr⟩
  rw [ZMod.intCast_eq_intCast_iff_dvd_sub] at res
  obtain ⟨z,hz⟩ := res
  have ne : 0 < D := by omega
  have pos : (0:ℝ) < D := by exact_mod_cast ne
  refine ⟨ho,D,E,-z,pos,by exact_mod_cast cap,by exact_mod_cast bound.1,
    by exact_mod_cast bound.2,?_⟩
  have rel : N-D*o-E=(2^64-59)*(-z) := by
    unfold E
    change r-(N-D*o+D/2-stride D*h-16384*a)=18446744073709551557*z at hz
    linear_combination -hz
  rw [mul_sub,mul_div_cancel₀ _ pos.ne']
  exact_mod_cast rel

/--
id: F2857
from: [I0423, F2856, F2687]
keywords: [integer soundness, signed quotient, nearest rounding]

Under the same causal numerator allowance the checked quotient rounds the exact ratio.
-/
theorem sound (D N o h a r : ℤ) (lo : 2^39 ≤ D) (cap : D ≤ 2^40) (mul : D%4096=0)
    (ho : |(o:ℝ)| ≤ 8388608) (hh : low 4097 h) (ha : low 16384 a) (hr : low 16384 r)
    (res : (((N-D*o+D/2-stride D*h-16384*a : ℤ) : ZMod P)) = r)
    (lim : |(N:ℝ)/D| ≤ 6400000) : DeltaLift.nearest ((N:ℝ)/D) o :=
  DeltaLift.lift _ _ (checked _ _ _ _ _ _ lo cap mul ho hh ha hr res) lim

/--
id: F2858
from: [I0423, F1749, F2854]
keywords: [variable stride, short intervals, two digits, carry]

A lower divisor frontier permits just one early word and one virtual remainder.
-/
theorem two (D X : ℤ) (lo : 65536 < D) (cap : D ≤ 2^31) (div : D%32768=0) :
    (∃ h, low 32769 h ∧ low 65536 (X-(D/32768-2)*h)) ↔ low D X := by
  have w : 0 < D/32768-2 ∧ D/32768-2 ≤ 65536 := by omega
  have e : 65536+(D/32768-2)*32768=D := by omega
  have b := IntervalStride.image 65536 32768 _ X (by decide) w
  rw [e] at b
  rw [← b]
  unfold IntervalStride.enc low
  simp_rw [show ∀ h : ℤ, h < 32769 ↔ h ≤ 32768 from fun _ => by omega]
  simp [and_assoc]

/--
id: F2859
from: [I0423, F0124, F2854, F2858]
keywords: [alphabet size, information bound, two digits, surjection]

Two isolated 16-bit lookups cannot decode every residual of a fixed large divisor.
This statement assumes a deterministic total decoder and no other varying input.
-/
theorem obstruction (D : ℕ) (large : 2^32 < D)
    (decode : Fin 65536 × Fin 65536 → Fin D) : ¬ Function.Surjective decode := by
  intro h
  have n := Fintype.card_le_of_surjective decode h
  rw [Fintype.card_prod,Fintype.card_fin,Fintype.card_fin] at n
  omega

/--
id: F2860
from: [I0423, F2854, F2856, F2789]
keywords: [terminal projection, shared divisor, variable stride, quotient, Akita]

After clearing the stride denominator the only nonconstant row product
is D times a linear combination of the quotient, high word and a constant.
-/
theorem terminal {R J : Type*} [CommRing R] [Fintype J]
    (D C Z : R) (div : 4096*C=D-2^28) (center : 2*Z=D)
    (N o h a w : J → R) :
    4096*(∑ i, w i*(N i-D*o i+Z-C*h i-16384*a i)) =
      (∑ i, w i*(4096*N i+2^28*h i-2^26*a i)) +
        D*(∑ i, w i*(2048-4096*o i-h i)) := by
  rw [mul_sum,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  linear_combination -w i*h i*div + 2048*w i*center

/--
id: F2861
from: [I0423, F2859]
keywords: [lookup alphabet, common low table, catalog size, information bound]

A 14-bit catalog partitioned into B low labels and H high labels cannot decode
the entire largest interval using two low and one high lookups.
-/
theorem padded (B H : ℕ) (small : B+H ≤ 16384)
    (decode : Fin B × Fin B × Fin H → Fin (2^40)) : ¬ Function.Surjective decode := by
  intro h
  have n := Fintype.card_le_of_surjective decode h
  simp only [Fintype.card_prod,Fintype.card_fin] at n
  have k : (2:ℤ)^40 ≤ B*(B*(H:ℤ)) := by exact_mod_cast n
  have u : ((B:ℤ)+H)^3 ≤ 16384^3 := by
    exact pow_le_pow_left₀ (by positivity) (by exact_mod_cast small) 3
  have t := mul_nonneg (sq_nonneg (2*(H:ℤ)-B)) (show (0:ℤ) ≤ 4*B+H by positivity)
  linarith only [k,u,t]

/--
id: F2862
from: [I0423, F2763, F2854, F2858, F2861]
keywords: [typed catalog, lookup count, radix, Akita]

Count raw labels separately from the next power of two and from lookup occurrences.
-/
theorem counts :
    16384+4097=20481 ∧ 20481 ≤ (2:ℕ)^15 ∧
    25344+32768=58112 ∧ 2^15 < (58112:ℕ) ∧ 58112 ≤ (2:ℕ)^16 ∧
    65536+32769=98305 ∧ 2^16 < (98305:ℕ) ∧ 98305 ≤ (2:ℕ)^17 := by
  decide

end Akita.WindowRadix
