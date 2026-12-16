import Akita.MassGrid

/-! I0419. Eliminate the RMS root using the exact preimages of the denominator bins. -/
namespace Akita.RootGrid
open MassGrid SharedDivisor RoundTie

def mass (m c : ℤ) := 65536+(2*c+1)*(2*m-1)
def prev (m c : ℤ) :=
  max (1+65535*m-(if m=1 then 1 else 0)) (mass m c-2*(2*m-1))
def edge (k x : ℤ) := x/k+1

/--
id: F2800
from: [I0419, F2750]
keywords: [RMSNorm, odd stride, dyadic bucket, upper bound]

Fifteen scale choices cover every integer up to the last 31-bit endpoint.
-/
theorem cover (z : ℤ) (hz : z ≤ 1+65535*32768) :
    ∃ j : ℕ, j ≤ 14 ∧ bandFits z (2^j) := by
  have ex : ∃ j : ℕ, z ≤ 1+131070*(2:ℤ)^j := ⟨14, by omega⟩
  refine ⟨Nat.find ex,Nat.find_min' ex (m:=14) (by omega),?_,Nat.find_spec ex⟩
  cases h : Nat.find ex with
  | zero => left; simp
  | succ j =>
    right
    have less := Nat.find_min ex (show j < Nat.find ex by omega)
    rw [pow_succ]
    omega

/--
id: F2801
from: [I0419, F2758]
keywords: [RMSNorm, interval preimage, predecessor, denominator quantization]

Use the previous band endpoint on the first bin and the preceding grid point elsewhere.
-/
theorem interval (z m c : ℤ) (hm : 1 ≤ m) :
    (0 ≤ c ∧ c < 32768 ∧ prev m c < z ∧ z ≤ mass m c) ↔
    (65536 ≤ z ∧ bandFits z m ∧ c = code z (2*m-1)) := by
  have eq := MassGrid.row z m c
  constructor
  · rintro ⟨a,b,l,u⟩
    unfold prev at l
    rw [max_lt_iff] at l
    have base : 65536 ≤ z := by split at l <;> omega
    refine ⟨base,(eq base hm).mp ?_⟩
    unfold low
    unfold mass at l u
    omega
  · rintro ⟨a,b⟩
    have v := (eq a hm).mpr b
    unfold low at v
    unfold prev mass
    rw [max_lt_iff]
    omega

/--
id: F2802
from: [I0419]
keywords: [integer square root, threshold, scaled floor, exact division]

Transport one integer endpoint through a scaled floor square root.
-/
theorem threshold (a h k v : ℤ) (hh : 0 ≤ h) (hk : 0 < k) (hv : 0 ≤ v)
    (root : h^2 ≤ a ∧ a < (h+1)^2) :
    k*h ≤ v ↔ a < (edge k v)^2 := by
  have test : k*h ≤ v ↔ h ≤ v/k := by rw [Int.le_ediv_iff_mul_le hk,mul_comm h]
  have n := Int.ediv_nonneg hv hk.le
  rw [test]
  unfold edge
  constructor
  · intro l
    exact root.2.trans_le (pow_le_pow_left₀ (by omega) (by omega) 2)
  · intro b
    by_contra! bad
    exact (not_le.mpr b) ((pow_le_pow_left₀ (by omega) (show v/k+1 ≤ h by omega) 2).trans root.1)

/--
id: F2803
from: [I0419, F2801, F2802]
keywords: [integer RMSNorm, inverse image, square slack, dyadic scale]

The energy interval alone selects the grid, including the lower cutoff.
-/
theorem select (a h k m c : ℤ) (hh : 0 ≤ h) (hk : 0 < k) (hm : 1 ≤ m)
    (hc : 0 ≤ c ∧ c < 32768) (root : h^2 ≤ a ∧ a < (h+1)^2) :
    ((edge k (prev m c))^2 ≤ a ∧ a < (edge k (mass m c))^2) ↔
    (65536 ≤ k*h ∧ bandFits (k*h) m ∧ c = code (k*h) (2*m-1)) := by
  have p : 0 ≤ prev m c := by unfold prev; split <;> omega
  have v : 0 ≤ mass m c := by
    have := mul_nonneg (show 0 ≤ 2*c+1 by omega) (show 0 ≤ 2*m-1 by omega)
    unfold mass
    omega
  rw [← interval _ _ _ hm,← not_lt,← threshold _ _ _ _ hh hk p root,
      ← threshold _ _ _ _ hh hk v root]
  omega

/--
id: F2804
from: [I0419]
keywords: [root grid, interval width, integer endpoints, slack]

Bound the gap between the two unscaled endpoints before squaring.
-/
theorem width (p v k D T : ℤ) (hk : 0 < k) (hp : 0 ≤ p) (hd : p < v)
    (gap : v-p ≤ D*k) (top : v < T*k) :
    0 ≤ edge k p ∧ edge k p ≤ edge k v ∧ edge k v ≤ T ∧ edge k v-edge k p ≤ D := by
  have l := Int.ediv_mul_le p hk.ne'
  have r := Int.lt_ediv_add_one_mul_self p hk
  have le := (Int.le_ediv_iff_mul_le hk).mpr (show p/k*k ≤ v by omega)
  have hi := (Int.ediv_lt_iff_lt_mul hk).mpr top
  have w : v/k < p/k+1+D := (Int.ediv_lt_iff_lt_mul hk).mpr (by nlinarith)
  unfold edge
  have := Int.ediv_nonneg hp hk.le
  omega

/--
id: F2805
from: [I0419, F2804]
keywords: [integer lift, root interval, scaled denominator, radix 65536]

For a nonempty grid bin both energy distances fit three base-65536 digits.
A shift of eight or more reduces this to two digits each.
-/
theorem distances (m c k : ℤ) (hm : 1 ≤ m ∧ m ≤ 16384)
    (hc : 0 ≤ c ∧ c < 32768) (hk : 1 ≤ k) (nonempty : prev m c < mass m c) :
    let L := edge k (prev m c)
    let U := edge k (mass m c)
    0 ≤ L ∧ L ≤ U ∧ U ≤ 2^31 ∧ U-L ≤ 65534 ∧ U^2-L^2 < 2^48 ∧
      (256 ≤ k → U^2-L^2 < 2^32) := by
  have p : 0 ≤ prev m c := by unfold prev; split <;> omega
  have q : mass m c-prev m c ≤ 65534 := by unfold prev; omega
  have v : mass m c ≤ 2147450881 := by
    have := mul_le_mul (show 2*c+1 ≤ 65535 by omega) (show 2*m-1 ≤ 32767 by omega)
      (show 0 ≤ 2*m-1 by omega) (by decide)
    unfold mass
    omega
  dsimp only
  obtain ⟨a,b,d,e⟩ := width _ _ k 65534 (2^31) hk p nonempty (by omega) (by omega)
  refine ⟨a,b,d,e,?_,?_⟩
  · have h := mul_le_mul e (show edge k (mass m c)+edge k (prev m c) ≤ 2^32 by omega)
      (by omega) (by decide)
    nlinarith only [h]
  · intro big
    obtain ⟨_,_,f,g⟩ := width _ _ k 256 8388481 hk p nonempty (by omega) (by omega)
    have h := mul_le_mul g (show edge k (mass m c)+edge k (prev m c) ≤ 16776962 by omega)
      (by omega) (by decide)
    nlinarith only [h]

/--
id: F2806
from: [I0419, F0058]
keywords: [RMSNorm, signed lift, energy interval, square slack]

Two short distances in the prime field enforce membership in the integer interval.
-/
theorem bind (a L U : ℤ) (ha : 0 ≤ a ∧ a ≤ 2^59)
    (hl : 0 ≤ L ∧ L ≤ U) (hu : U ≤ 2^31) (gap : U^2-L^2 < 2^48) :
    (∃ d e, low (2^48) d ∧ low (2^48) e ∧
       ((a-L^2 : ℤ) : ZMod P) = d ∧ ((U^2-1-a : ℤ) : ZMod P) = e) ↔
      L^2 ≤ a ∧ a < U^2 := by
  have uu := pow_le_pow_left₀ (show 0 ≤ U by omega) hu 2
  norm_num at uu
  have ll := pow_le_pow_left₀ hl.1 hl.2 2
  have nz := sq_nonneg L
  constructor
  · rintro ⟨d,e,hd,he,lo,hi⟩
    unfold low at hd he
    have l := Parity.no_wrap (a:=a-L^2) (b:=d) (p:=P) (M:=2^62+1) (by rw [abs_le]; omega)
      (by rw [abs_le]; omega) (by decide) lo
    have r := Parity.no_wrap (a:=U^2-1-a) (b:=e) (p:=P) (M:=2^62+1) (by rw [abs_le]; omega)
      (by rw [abs_le]; omega) (by decide) hi
    omega
  · rintro ⟨l,r⟩
    refine ⟨a-L^2,U^2-1-a,?_,?_,rfl,rfl⟩ <;> unfold low <;> omega

/--
id: F2807
from: [I0419]
keywords: [denominator grid, low bits, high endpoint, public shift]

The two short directory outputs determine both endpoints in the row check.
-/
theorem endpoints (k p v : ℤ) :
    k*edge k v = v + k - v%k ∧
    k*edge k p = v + k - v%k - k*(edge k v-edge k p) := by
  have h := Int.mul_ediv_add_emod v k
  unfold edge
  constructor <;> nlinarith

/--
id: F2808
from: [I0419]
keywords: [virtual digit, high source, division, unit, row projection]

The high digit itself can be committed. Its correction coefficient is a polynomial
in the two grid codes, divided by the public word radix.
-/
theorem replaceHigh {R : Type*} [CommRing R] (t m C r x M : R)
    (base : t*(2*m)=65536) (massEq : M=65536+C*(2*m-1)) (unit : IsUnit (2*m)) :
    t*x=C*r ↔ 65536*x=(M-65536+C)*r := by
  have eq : (M-65536+C)*r = 2*m*(C*r) := by rw [massEq]; ring
  have e : (65536:R)*x = 2*m*(t*x) := by rw [← base]; ring
  rw [eq,e]
  exact ⟨fun h => by rw [h],unit.mul_left_cancel⟩

/--
id: F2809
from: [I0419]
keywords: [rotary embedding, direct quotient, input radius, normalization bound]

An output coefficient cap sufficient for the signed division lift.
-/
theorem numerator (x y a b h M : ℤ) (bound : 5*|x| ≤ h ∧ 5*|y| ≤ h)
    (coeff : |a|+|b| ≤ 5*2^23) (hm : h ≤ M) :
    |a*x+b*y| ≤ M*2^23 := by
  have e := abs_add_le (a*x) (b*y)
  rw [abs_mul,abs_mul] at e
  have f := mul_le_mul_of_nonneg_left bound.1 (abs_nonneg a)
  have g := mul_le_mul_of_nonneg_left bound.2 (abs_nonneg b)
  have l := mul_le_mul_of_nonneg_right coeff (show 0 ≤ h by have := abs_nonneg x; omega)
  nlinarith

/--
id: F2810
from: [I0419, F0058, F1755]
keywords: [RMSNorm, wide denominator, small root, rounded division, signed lift]

Outside the directory use the exact unadjusted divisor and two nonnegative
distances. W can be 65536 for a small root or 2^48 for a wide denominator.
-/
theorem outer (N D o W : ℤ) (hd : 1 ≤ D ∧ D ≤ 2^39) (hw : D ≤ W ∧ W ≤ 2^48)
    (hn : |N| ≤ 2^49) (ho : |o| ≤ 2^23) :
    (∃ a b, low W a ∧ low W b ∧
      ((N+D/2-D*o : ℤ) : ZMod P) = a ∧ ((D-1-(N+D/2-D*o) : ℤ) : ZMod P) = b) ↔
      o=(2*N+D)/(2*D) := by
  rw [← IntervalStride.half N D o (D/2) (D%2) hd.1 (by omega) (by unfold low; omega)]
  have de : |D*o| ≤ 2^62 := by
    rw [abs_mul,abs_of_pos hd.1]
    exact (mul_le_mul hd.2 ho (abs_nonneg _) (by decide)).trans (by decide)
  rw [abs_le] at de hn
  constructor
  · rintro ⟨a,b,x,y,e,f⟩
    unfold low at x y ⊢
    have r := Parity.no_wrap (a:=N+D/2-D*o) (b:=a) (p:=P) (M:=2^62+2^50)
      (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by decide) e
    have s := Parity.no_wrap (a:=D-1-(N+D/2-D*o)) (b:=b) (p:=P) (M:=2^62+2^50)
      (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by decide) f
    omega
  · intro h
    unfold low at h
    exact ⟨_,_,show low W (N+D/2-D*o) by unfold low; omega,
      show low W (D-1-(N+D/2-D*o)) by unfold low; omega,rfl,rfl⟩

/--
id: F2811
from: [I0419, F0841]
keywords: [RMSNorm, energy, integer root, coordinate bound, fixed point]

The standard Q10 projected input bound supplies the scalar prerequisites.
-/
theorem rootRadius (S x h : ℤ) (hs : x^2 ≤ S ∧ S ≤ 2^53) (hh : 0 ≤ h)
    (floorRoot : h^2 ≤ 32*S+4295 ∧ 32*S+4295 < (h+1)^2) :
    65 ≤ h ∧ h ≤ 2^29 ∧ 5*|x| ≤ h ∧ 0 ≤ 32*S+4295 ∧ 32*S+4295 ≤ 2^59 := by
  have small : 65 ≤ h := by
    by_contra! bad
    have := pow_le_pow_left₀ (show 0 ≤ h+1 by omega) (show h+1 ≤ 65 by omega) 2
    nlinarith [sq_nonneg x]
  have big : h ≤ 2^29 := by
    by_contra! bad
    have := pow_le_pow_left₀ (by decide : (0:ℤ) ≤ 2^29+1) (show 2^29+1 ≤ h by omega) 2
    nlinarith
  refine ⟨small,big,?_,by nlinarith [sq_nonneg x],by omega⟩
  by_contra! bad
  have e := pow_le_pow_left₀ (show 0 ≤ h+1 by omega) (show h+1 ≤ 5*|x| by omega) 2
  rw [mul_pow,sq_abs] at e
  nlinarith [sq_nonneg x]

/--
id: F2812
from: [I0419]
keywords: [signed output, nearest division, completeness, range]

A public quotient cap at an integer endpoint is inclusive on both sides.
-/
theorem quotient (N D : ℤ) (hd : 0 < D) (cap : |N| ≤ D*2^23) :
    |(2*N+D)/(2*D)| ≤ 2^23 := by
  rw [abs_le] at cap ⊢
  have pos : 0 < 2*D := by omega
  have u : (2*N+D)/(2*D) < 2^23+1 := (Int.ediv_lt_iff_lt_mul pos).mpr (by omega)
  exact ⟨(Int.le_ediv_iff_mul_le pos).mpr (by omega),by omega⟩

end Akita.RootGrid
