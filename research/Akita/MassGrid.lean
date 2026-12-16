import Akita.IntervalStride

/-! I0414. Choose a denominator grid whose exact rounded quotient has two short keys. -/
namespace Akita.MassGrid
open SharedDivisor RoundTie IntervalStride

def bandFits (z m : ℤ) : Prop :=
  (m = 1 ∨ 1 + 65535*m < z) ∧ z ≤ 1 + 131070*m

def code (z q : ℤ) := (z-65536+q-1)/(2*q)

/--
id: F2750
from: [I0414, E02858, E02860]
keywords: [attention weight, dyadic scale, upper envelope, Softmax]

The thirteen dyadic rows cover the entire range of mass through 4096
keys with peak 65536. -/
theorem covers (z : ℤ) (hz : z ≤ 2^28) :
    ∃ j : ℕ, j ≤ 12 ∧ bandFits z (2^j) := by
  have ex : ∃ j : ℕ, z ≤ 1+131070*(2:ℤ)^j := ⟨12, by norm_num at *; omega⟩
  refine ⟨Nat.find ex, Nat.find_min' ex (m:=12) (by norm_num at *; omega),
    ?_, Nat.find_spec ex⟩
  cases h : Nat.find ex with
  | zero => left; simp
  | succ j =>
    right
    have less := Nat.find_min ex (show j < Nat.find ex by omega)
    rw [pow_succ]
    omega

/--
id: F2751
from: [I0414, E02858, E02860]
keywords: [canonical scale, dyadic table, unique interval]

The strict lower endpoint prevents choosing a different row at a tie. -/
theorem unique (z : ℤ) (i j : ℕ) (hi : bandFits z (2^i)) (hj : bandFits z (2^j)) :
    i = j := by
  suffices one : ∀ a b : ℕ, bandFits z (2^a) → bandFits z (2^b) → b ≤ a by
    exact le_antisymm (one j i hj hi) (one i j hi hj)
  intro a b ha hb
  by_contra! h
  have hpow : (2:ℤ)^(a+1) ≤ 2^b :=
    pow_le_pow_right₀ (by decide) h
  rw [pow_succ] at hpow
  have one : 1 ≤ (2:ℤ)^a := one_le_pow₀ (by decide)
  unfold bandFits at *
  omega

/--
id: F2752
from: [I0414, F2750, E02858, E02860]
keywords: [odd stride, least increment, denominator quantization, quotient interval]

On a chosen row the unique signed offset satisfying the two small
slacks gives the least odd coefficient covering the mass. -/
theorem canonical (z q c : ℤ) (hz : 65536 ≤ z) (hq : 1 ≤ q)
    (top : z ≤ 65536 + 65535*q) :
    (0 ≤ c ∧ c < 32768 ∧ low (2*q) (65536+(2*c+1)*q-z)) ↔ c = code z q := by
  have pos : 0 < 2*q := by omega
  have b := Int.ediv_mul_le (z-65536+q-1) pos.ne'
  have e := Int.lt_ediv_add_one_mul_self (z-65536+q-1) pos
  change code z q * (2*q) ≤ _ at b
  change _ < (code z q + 1) * (2*q) at e
  constructor
  · rintro ⟨_,_,hl,hr⟩
    apply le_antisymm
    · exact (Int.le_ediv_iff_mul_le pos).mpr (by nlinarith)
    · apply Int.le_of_lt_add_one
      exact (Int.ediv_lt_iff_lt_mul pos).mpr (by nlinarith)
  · rintro rfl
    refine ⟨(Int.le_ediv_iff_mul_le pos).mpr (by nlinarith),
      (Int.ediv_lt_iff_lt_mul pos).mpr (by nlinarith), ?_, ?_⟩ <;> nlinarith

/--
id: F2753
from: [I0414, F2750, E02858]
keywords: [convex average, diagonal correction, attention error, added mass]

The added mass is less than four parts in 65535 of the original mass.
The dyadic band is the only scale assumption. -/
theorem relative (z m d : ℤ) (hz : 65536 ≤ z) (row : bandFits z m)
    (hd : low (2*(2*m-1)) d) : 65535*d < 4*z := by
  unfold bandFits at row
  unfold low at hd
  omega

/--
id: F2754
from: [I0414, F2753, E02858]
keywords: [attention value, perturbation bound, channel range, normalized weight]

If V and the original weighted mean differ by at most w, so does the
adjusted mean up to the given multiplicative factor. -/
theorem bias (N V Z d w : ℝ) (hz : 0 < Z) (hd : 0 ≤ d) (hw : 0 ≤ w)
    (rangeV : |V - N/Z| ≤ w) (cap : 65535*d ≤ 4*Z) :
    |(N+d*V)/(Z+d) - N/Z| ≤ 4*w/65535 := by
  have h : 0 < Z+d := by linarith
  have eq : (N+d*V)/(Z+d) - N/Z = d*(V-N/Z)/(Z+d) := by
    field_simp
    ring
  rw [eq,abs_div,abs_mul,abs_of_nonneg hd,abs_of_pos h]
  apply (div_le_div_iff₀ h (by norm_num)).mpr
  nlinarith only [mul_le_mul_of_nonneg_left rangeV hd, mul_le_mul_of_nonneg_right cap hw,
    mul_nonneg hd hw]

/--
id: F2755
from: [I0414, F1753, E02860]
keywords: [power of two, odd coefficient, coprime, stride]

The Bézout witness follows from the shape of the mass grid. -/
theorem unit (t n c : ℤ) (base : t*n = 65536) :
    ∃ a b, a*t+b*(2*c+1)=1 := by
  have cop : IsCoprime (2 : ℤ) (2*c+1) := ⟨-c,1,by ring⟩
  have top : IsCoprime ((2 : ℤ)^16) (2*c+1) := cop.pow_left
  exact top.of_isCoprime_of_dvd_left ⟨n,by norm_num; omega⟩

/--
id: F2756
from: [I0414, F1749, F1753, F1755, F2755, E02858, E02860]
keywords: [rounded quotient, single committed word, parity, overlapping interval]

For every allowed row and odd stride, the two half-open 16-bit tests
characterize nearest division including negative ties. -/
theorem two (N M o m c t : ℤ) (hm : 1 ≤ m) (ht : 0 < t) (base : t*(2*m)=65536)
    (hc : 0 ≤ c ∧ c < 32768) (mass : M=65536+(2*c+1)*(2*m-1)) :
    (∃ h r, low 65536 h ∧ low 65536 r ∧
      t*(N+(M-1)/2-M*o-r)=(2*c+1)*h) ↔ o=(2*N+M)/(2*M) := by
  have hq : 0 ≤ 2*m-1 := by omega
  have stride : 0 < 2*c+1 ∧ 2*c+1 ≤ 65536 := by omega
  have pos : 0 < M := by have := mul_nonneg stride.1.le hq; omega
  have parity : 2*((M-1)/2)+1=M := by
    have : M=2*(32767+2*c*m-c+m)+1 := by rw [mass]; ring
    omega
  have both := twoReads t 0 (2*m-1) 65536 0 (2*c+1) (N+(M-1)/2-M*o)
    ht ⟨le_rfl,ht⟩ (by constructor <;> nlinarith) (unit t (2*m) c base)
  simp only [mul_zero,zero_add,sub_zero] at both
  rw [both, IntervalStride.image _ _ _ _ hq stride, ← mass]
  exact half N M o ((M-1)/2) 1 pos parity ⟨by decide,by decide⟩

/--
id: F2757
from: [I0414, F0058, F1758, F2756, E02860]
keywords: [Akita, cleared denominator, modular lift, shared stride, no wrap]

Bound the product of the row stride with the adjusted mass, even at the
largest exponent. This suffices to lift both channel reads. -/
theorem channel (N M o m c t : ℤ) (hm : 1 ≤ m) (ht : 0 < t) (base : t*(2*m)=65536)
    (hc : 0 ≤ c ∧ c < 32768) (mass : M=65536+(2*c+1)*(2*m-1))
    (hn : |N| ≤ M*2^23) (ho : |o| ≤ 2^23) :
    (∃ h r : ℤ, low 65536 h ∧ low 65536 r ∧
      ((t*(N+(M-1)/2-M*o-r) : ℤ) : ZMod P)=(((2*c+1)*h : ℤ) : ZMod P)) ↔
      o=(2*N+M)/(2*M) := by
  rw [← two N M o m c t hm ht base hc mass]
  constructor
  · rintro ⟨h,r,hh,hr,e⟩
    refine ⟨h,r,hh,hr,?_⟩
    have hq : 0 ≤ 2*m-1 := by omega
    have lim := mul_le_mul_of_nonneg_right (show 2*c+1 ≤ 65536 by omega) hq
    have pos : 0 < M := by
      have := mul_nonneg (show 0 ≤ 2*c+1 by omega) hq
      omega
    have cap : t*M ≤ 2^32 := calc
      _ ≤ t*(65536*(2*m)) := mul_le_mul_of_nonneg_left (by omega) ht.le
      _ = 2^32 := by linear_combination 65536 * base
    have vo : |M*o| ≤ M*2^23 := by
      rw [abs_mul,abs_of_pos pos]
      exact mul_le_mul_of_nonneg_left ho pos.le
    have lx : |N+(M-1)/2-M*o-r| ≤ M*2^25 := by
      rw [abs_le] at hn vo ⊢
      unfold low at hr
      omega
    apply Parity.no_wrap (M:=2^58) _ _ (by decide) e
    · rw [abs_mul,abs_of_pos ht]
      have bound := mul_le_mul_of_nonneg_left lx ht.le
      rw [← mul_assoc] at bound
      omega
    · rw [abs_mul,abs_of_pos (by omega : 0 < 2*c+1)]
      unfold low at hh
      exact (mul_le_mul (show 2*c+1 ≤ 65536 by omega)
        (show |h| ≤ 65536 by rw [abs_le];omega) (abs_nonneg _) (by decide)).trans (by decide)
  · rintro ⟨h,r,hh,hr,e⟩
    exact ⟨h,r,hh,hr,congrArg (fun z : ℤ => (z : ZMod P)) e⟩

/--
id: F2758
from: [I0414, F2750, F2752, F2757, E02860, E02861]
keywords: [dyadic band, row test, two slacks, affine lookup]

The one lower slack and two bounds on the mass increment characterize
the canonical row. The upper band needs no separate key. -/
theorem row (z m c : ℤ) (hz : 65536 ≤ z) (hm : 1 ≤ m) :
    (0 ≤ z-2-65535*m+(if m=1 then 1 else 0) ∧
      0 ≤ c ∧ c < 32768 ∧ low (2*(2*m-1)) (65536+(2*c+1)*(2*m-1)-z)) ↔
      (bandFits z m ∧ c=code z (2*m-1)) := by
  have hq : 1 ≤ 2*m-1 := by omega
  constructor
  · rintro ⟨hs,step⟩
    have lim := mul_le_mul_of_nonneg_right (show 2*c+1 ≤ 65535 by omega)
      (show 0 ≤ 2*m-1 by omega)
    have top : z ≤ 65536+65535*(2*m-1) := by
      have := step.2.2.1
      omega
    refine ⟨⟨?_,by omega⟩,(canonical _ _ _ hz hq top).mp step⟩
    split at hs <;> omega
  · rintro ⟨⟨l,u⟩,e⟩
    exact ⟨by split <;> omega,(canonical _ _ _ hz hq (by omega)).mpr e⟩

/--
id: F2759
from: [I0414, I0285, I0349, F2756, E02861]
keywords: [attention, diagonal increment, weighted lookup, affine terminal, public projection]

A projected low digit uses one ordinary exponential direction and one
diagonal value. The projected constant vector need not have mass one. -/
theorem terminal {R J : Type*} [CommRing R] [Fintype J]
    (E V : J → R) (Z M o v k C t b A H U : R) (hz : Z=∑ j, E j) :
    A*(2*((∑ j, E j*V j)+(M-Z)*v)+(M-1)*b-2*M*o-2*C*k) + H*(t*k) + U*Z =
      (∑ j, E j*(2*A*(V j-v)+U)) +
      A*(M*(2*(v-o)+b)-b-2*C*k) + H*(t*k) := by
  have s : (∑ j, E j*(2*A*(V j-v)+U)) =
      2*A*(∑ j, E j*V j) + (U-2*A*v)*Z := by
    rw [hz,Finset.mul_sum,Finset.mul_sum,← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [s]
  ring

/--
id: F2760
from: [I0414, F0058, F2758, E02864]
keywords: [row binding, lifted comparison, adjusted denominator, affine range]

Use two 16-bit digits for the band lower test and one for each slack.
The field equalities pin the unique row and coefficient. -/
theorem bind (z m c a b d e : ℤ) (hz : 65536 ≤ z ∧ z ≤ 2^28)
    (hm : 1 ≤ m ∧ m ≤ 4096) (hc : low 32768 c)
    (ha : low 65536 a) (hb : low 65536 b) (hd : low 65536 d) (he : low 65536 e)
    (eq : ((z-2-65535*m+(if m=1 then 1 else 0) : ℤ) : ZMod P) =
      ((a+65536*b : ℤ) : ZMod P))
    (de : ((65536+(2*c+1)*(2*m-1)-z : ℤ) : ZMod P)=(d : ZMod P))
    (sum : ((2*(2*m-1)-1 : ℤ) : ZMod P)=((d+e : ℤ) : ZMod P)) :
    bandFits z m ∧ c=code z (2*m-1) ∧ 65536+(2*c+1)*(2*m-1)=z+d := by
  unfold low at *
  have prod := mul_le_mul (show 2*c+1 ≤ 65535 by omega)
    (show 2*m-1 ≤ 8191 by omega) (by omega) (by decide)
  have pos := mul_nonneg (show 0 ≤ 2*c+1 by omega) (show 0 ≤ 2*m-1 by omega)
  have lo := Parity.no_wrap (M:=2^34) (by rw [abs_le];split <;> omega) (by rw [abs_le];omega) (by decide) eq
  have delta := Parity.no_wrap (M:=2^34) (by rw [abs_le];omega) (by rw [abs_le];omega) (by decide) de
  have endpt := Parity.no_wrap (M:=2^34) (by rw [abs_le];omega) (by rw [abs_le];omega) (by decide) sum
  have both := (row z m c hz.1 hm.1).mp
    ⟨by omega,hc.1,hc.2,by omega,by omega⟩
  exact ⟨both.1,both.2,by omega⟩

/--
id: F2761
from: [I0414, F2757, F2760, E02864]
keywords: [attention, diagonal correction, convex combination, signed output bound]

Use the bound on the original aggregate and the diagonal input to
obtain exactly the hypothesis of the lifted channel test. -/
theorem adjusted (N v z d o m c t : ℤ) (hm : 1 ≤ m) (ht : 0 < t)
    (base : t*(2*m)=65536) (hc : low 32768 c) (hd : 0 ≤ d)
    (mass : 65536+(2*c+1)*(2*m-1)=z+d) (hn : |N| ≤ z*2^23)
    (hv : |v| ≤ 2^23) (ho : |o| ≤ 2^23) :
    (∃ h r : ℤ, low 65536 h ∧ low 65536 r ∧
      ((t*(N+d*v+(z+d-1)/2-(z+d)*o-r) : ℤ) : ZMod P) =
      (((2*c+1)*h : ℤ) : ZMod P)) ↔ o=(2*(N+d*v)+(z+d))/(2*(z+d)) := by
  refine channel _ _ _ _ _ _ hm ht base hc mass.symm ?_ ho
  apply (abs_add_le _ _).trans
  rw [abs_mul,abs_of_nonneg hd,add_mul]
  exact add_le_add hn (mul_le_mul_of_nonneg_left hv hd)

end Akita.MassGrid
