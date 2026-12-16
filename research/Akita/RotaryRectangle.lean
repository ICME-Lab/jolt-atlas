import Akita.Rotated
import Akita.LowEnergy

/-! I0493. Combine a loose matrix check with the exact Gaussian image. -/
namespace Akita.RotaryRectangle
open Finset RoundTie Rotated
noncomputable section
abbrev cap : ℤ := 2^28+2^23
abbrev limit : ℤ := 1024*65535

/--
id: F3345
from: [I0493, F3337, F3338, E03508]
keywords: [short filter, head width, public high, loose response]

Restore a high correction without claiming that the low is canonical.
-/
theorem rough (a : ZMod P) (h : ℤ) (hi : |h| ≤ 127)
    (ok : ShortRectangle.near (4*limit) a) :
    ∃ l : ℤ, (l:ZMod P)=a ∧ |l+65536*h| ≤ cap := by
  obtain ⟨l,hl,eq⟩ := ok
  refine ⟨l,eq,?_⟩
  unfold limit at hl
  unfold cap
  rw [abs_le] at hi hl ⊢
  omega

/--
id: F3346
from: [I0493, F0344, F3323, F3339, F3345, E03508]
keywords: [QK energy, head normalization, signed projection, value bound]

The actual head length lets a scalar energy restore every signed
coordinate once the filter guarantees only a much larger bound.
-/
theorem head (x : Fin 128 → ℤ) (s : ℤ) (hr : ∀ i, |x i| ≤ cap)
    (hs : 0 ≤ s ∧ s ≤ 2^46) (eqn : ((∑ i, x i^2 : ℤ) : ZMod P) = (s : ZMod P)) :
    ∑ i, x i^2 = s ∧ ∀ i, x i^2 ≤ s ∧ |x i| ≤ 2^23 := by
  have h := CubicRead.energy x (fun _ => cap) (s:ZMod P) hr
    (by norm_num [cap,P]) eqn.symm
  rw [ZMod.val_intCast,Int.emod_eq_of_lt hs.1 (by unfold P; omega)] at h
  refine ⟨h.symm,fun i => ?_⟩
  have b : x i ^ 2 ≤ s := by
    rw [h]
    exact single_le_sum (f:=fun j => x j ^ 2) (fun j _ => sq_nonneg _) (mem_univ i)
  refine ⟨b,(sq_le_sq₀ (abs_nonneg _) (by decide : (0:ℤ) ≤ 2^23)).mp ?_⟩
  rw [sq_abs]
  omega

/--
id: F3347
from: [I0493, F0347, F1749, E03501, E03505]
keywords: [trailing bits, normalization remainder, public gain, byte lane]

Any positive divisor of 256 common to the gain and the grid
leaves one full virtual word and a short high symbol.
-/
theorem digits (p n r : ℤ) (hp : 0 < p) (tile : p*n=256) :
    (p ∣ r ∧ 0 ≤ r ∧ r < 2^24) ↔
      ∃ h l, (0 ≤ h ∧ h < n) ∧ (0 ≤ l ∧ l < 65536) ∧ r=p*(l+65536*h) := by
  have t : 2^24 = p*(65536*n) := by rw [mul_left_comm,tile]; norm_num
  rw [t]
  constructor
  · rintro ⟨⟨v,rfl⟩,lo,hi⟩
    have a := (mul_lt_mul_iff_right₀ hp).mp hi
    have b : 0 ≤ v := (mul_nonneg_iff_of_pos_left hp).mp lo
    exact ⟨v/65536,v%65536,by omega,by omega,by rw [Int.emod_add_mul_ediv]⟩
  · rintro ⟨h,l,u,v,rfl⟩
    exact ⟨dvd_mul_right _ _,mul_nonneg hp.le (by omega),mul_lt_mul_of_pos_left (by omega) hp⟩

/--
id: F3348
from: [I0493, F0344, F0345, F3345, E03508]
keywords: [composed rotation, integer lift, Q4 phase, loose quotient]

For a valid numerator the composed equation itself tightens
the loose rotated coordinate before using the old image theorem.
-/
theorem tighten (a b c s z t : ℤ) (ha : |a| < 2^45) (hb : |b| < 2^45)
    (hc : |c| ≤ 16) (hs : |s| ≤ 16) (hz : |z| ≤ cap)
    (ht : -8 ≤ t ∧ t < 8)
    (eq : ((c*a+s*b:ℤ) : ZMod P)=((2^24*(16*z+t):ℤ) : ZMod P)) :
    |z| ≤ 2^22 := by
  have l : |c*a+s*b| ≤ 2^50 := by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul,abs_mul]
    exact (add_le_add (mul_le_mul hc ha.le (abs_nonneg _) (by decide))
      (mul_le_mul hs hb.le (abs_nonneg _) (by decide))).trans (by decide)
  have r : |2^24*(16*z+t)| ≤ 2^57 := by
    unfold cap at hz
    rw [abs_le] at hz ⊢
    omega
  have h := Parity.no_wrap (M:=2^57) (l.trans (by decide)) r (by decide) eq
  rw [abs_le] at l ⊢
  omega

/--
id: F3349
from: [I0493, F0342, F0350, F3347, F3348, E01076, E03501, E03508]
keywords: [Gaussian integer, exact QK normalization, quotient elimination, rotary embedding]

Recover the original integer intermediate and both signed rotated
coordinates without using a unary test on any of the three pairs.
-/
theorem recover (f g u z t : Pair) (hf : Rotated.sq f ≠ 0) (odd : Odd (Rotated.sq g))
    (div : Rotated.image f (16,0)) (hc : |(rot f g).1| ≤ 16) (hs : |(rot f g).2| ≤ 16)
    (hu : |u.1| < 2^45) (hv : |u.2| < 2^45)
    (hz : |z.1| ≤ cap) (hw : |z.2| ≤ cap)
    (ht : -8 ≤ t.1 ∧ t.1 < 8) (hk : -8 ≤ t.2 ∧ t.2 < 8)
    (ok : Rotated.image f t)
    (a : ((rot (rot f g) u).1 : ZMod P)=((sm (2^24) (sm 16 z+t)).1 : ZMod P))
    (b : ((rot (rot f g) u).2 : ZMod P)=((sm (2^24) (sm 16 z+t)).2 : ZMod P)) :
    |z.1| ≤ 2^22 ∧ |z.2| ≤ 2^22 ∧
      ∃ y, u = sm (2^24) y ∧ sm 16 z + t = rot (rot f g) y := by
  have z₀ : |z.1| ≤ 2^22 := by
    apply tighten u.1 u.2 (rot f g).1 (-(rot f g).2) _ t.1 hu hv hc
      (by simpa using hs) hz ht
    rw [neg_mul,← sub_eq_add_neg]
    exact a
  have z₁ := tighten u.1 u.2 (rot f g).2 (rot f g).1 z.2 t.2 hu hv hs hc hw hk b
  exact ⟨z₀,z₁,(joined f g u z t hf odd div hc hs hu hv
    (z₀.trans (by decide)) (z₁.trans (by decide)) ht hk).mp ⟨ok,a,b⟩⟩

/--
id: F3350
from: [I0493, I0242, F3347, F3349, E03501]
keywords: [inverse rotation, virtual remainder, linear read, determinant]

A pair of inverse expressions on the normalizer numerator is
equivalent to the two forward field equations for a nonzero determinant.
-/
theorem inverse {F : Type} [Field F] (c s u v a b : F)
    (nz : c^2+s^2 ≠ 0) :
    (u=(c*a+s*b)/(c^2+s^2) ∧ v=(c*b-s*a)/(c^2+s^2)) ↔
      (c*u-s*v=a ∧ s*u+c*v=b) := by
  constructor
  · rintro ⟨rfl,rfl⟩
    constructor <;> field_simp <;> ring
  rintro ⟨h,k⟩
  rw [←h,←k]
  constructor <;> field_simp <;> ring

/--
id: F3351
from: [I0493, F0058, F0648, F0649, F0659, F3345, E03508]
keywords: [attention value, output quotient, Q10, loose output, slack]

In a head with at most 1024 keys the existing slacks also
recover an output with only a loose preliminary bound.
-/
theorem value (n d v a b : ℤ) (hd : 0 < d ∧ d ≤ 130048)
    (hn : |n| ≤ 2^47) (hv : |v| ≤ cap)
    (ha : 0 ≤ a ∧ a < 65536) (hb : 0 ≤ b ∧ b < 65536)
    (ea : (Quotient.lo n d v : ZMod P)=(a : ZMod P))
    (eb : (Quotient.hi n d v : ZMod P)=(b : ZMod P)) :
    v=(2*n+d)/(2*d) := by
  have u : |2*d*v| ≤ (2:ℤ)^18*cap := by
    rw [abs_mul]
    exact mul_le_mul (by rw [abs_le]; omega) hv (abs_nonneg _) (by norm_num)
  unfold cap at u
  rw [abs_le] at hn u
  have x : Quotient.lo n d v = a := by
    refine Parity.no_wrap (M:=2^51) ?_ ?_ (by decide) ea
    · rw [abs_le]; unfold Quotient.lo; omega
    · rw [abs_le]; omega
  have y : Quotient.hi n d v = b := by
    refine Parity.no_wrap (M:=2^51) ?_ ?_ (by decide) eb
    · rw [abs_le]; unfold Quotient.hi Quotient.lo; omega
    · rw [abs_le]; omega
  exact (Quotient.rounding n d v 1024 hd).mp (by rw [x,y]; omega)

end
end Akita.RotaryRectangle
