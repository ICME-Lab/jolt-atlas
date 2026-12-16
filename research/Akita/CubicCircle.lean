import Akita.BilinearUnits

/-! I0487. A fixed-radius obstruction at a real integer normalizer. -/
namespace Akita.CubicCircle
open Finset

def mass (f : ℤ → ℤ → ℝ) : ℝ :=
    15*(f 3 4 + f 3 (-4) - f (-3) 4 - f (-3) (-4)) -
    20*(f 4 3 + f 4 (-3) - f (-4) 3 - f (-4) (-3)) +
    14*(f 5 0 - f (-5) 0)

def plane (a : Fin 3 → ℝ) (x y : ℤ) := a 0 + a 1*x + a 2*y

/--
id: F3316
from: [I0487, F3019, E03468]
keywords: [fixed radius, exact reciprocal, v16, integer preconditioning]

The v16 inverse and every coordinate of the normalized row are exact
on the indicated circle. The third nonzero coordinate is constant.
-/
theorem normalize (t s x : ℤ) (h : t^2+s^2=25) :
    let S := (409*t)^2+(409*s)^2+100^2
    let d := 1+Nat.sqrt (4*S+4295).toNat
    let r : ℕ := 2^28/d
    S = 4192025 ∧ d = 4096 ∧ r = 65536 ∧ (x*(r:ℤ)+32768)/65536 = x := by
  have he : (409*t)^2+(409*s)^2+100^2=4192025 := by linarith
  have hd : 1+Nat.sqrt (4*(4192025:ℤ)+4295).toNat=4096 := by
    have a : 4095 ≤ Nat.sqrt (4*(4192025:ℤ)+4295).toNat := Nat.le_sqrt'.mpr (by decide)
    have b : Nat.sqrt (4*(4192025:ℤ)+4295).toNat < 4096 := Nat.sqrt_lt'.mpr (by decide)
    omega
  dsimp only
  rw [he,hd,show (2^28:ℕ)/4096=65536 by decide]
  omega

/--
id: F3317
from: [I0487, F3101, E03467, E03468]
keywords: [fixed radius, cubic polynomial, signed functional, gate obstruction]

Every real cubic in the two active coordinates vanishes under this linear test.
-/
theorem cubic (a b c d e f g h i j : ℝ) :
    mass (fun x y => a+b*x+c*y+d*(x:ℝ)^2+e*x*y+f*(y:ℝ)^2+
      g*(x:ℝ)^3+h*(x:ℝ)^2*y+i*x*(y:ℝ)^2+j*(y:ℝ)^3) = 0 := by
  norm_num [mass]
  ring

/--
id: F3318
from: [I0487, F3101, E03463, E03468]
keywords: [three projections, cubic gate, full layer, mixed directions]

The same test cancels a sum of arbitrarily many products of three
affine reads. Coefficients such as Down can be absorbed into one leg.
-/
theorem layer {I : Type*} [Fintype I] (a b c : I → Fin 3 → ℝ) :
    mass (fun x y => ∑ j, plane (a j) x y * plane (b j) x y * plane (c j) x y) = 0 := by
  unfold mass
  simp only [← sum_add_distrib, ← sum_sub_distrib, mul_sum]
  apply sum_eq_zero
  intro j _
  norm_num [plane]
  ring

/--
id: F3319
from: [I0487, F3102, F3317, F3318, E03468]
keywords: [rounding, uniform error, signed sum, circle, integer separation]

An integer table within ε of one rounding of a cubic has mass at most
168 ε + 84. This uses only the ten sampled nodes.
-/
theorem limit (f p g : ℤ → ℤ → ℝ) (eps : ℝ) (hp : mass p=0)
    (hi : ∀ t s : ℤ, t^2+s^2=25 ∧ t ≠ 0 → |g t s-p t s| ≤ 1/2)
    (he : ∀ t s : ℤ, t^2+s^2=25 ∧ t ≠ 0 → |f t s-g t s| ≤ eps) :
    |mass f| ≤ 168*eps+84 := by
  have h (t s : ℤ) (hc : t^2+s^2=25 ∧ t ≠ 0) :
      -(eps+1/2) ≤ f t s-p t s ∧ f t s-p t s ≤ eps+1/2 := by
    apply abs_le.mp
    simpa only [sub_add_sub_cancel] using
      (abs_add_le (f t s-g t s) (g t s-p t s)).trans (add_le_add (he t s hc) (hi t s hc))
  have a := h 3 4 (by decide)
  have b := h 3 (-4) (by decide)
  have c := h (-3) 4 (by decide)
  have d := h (-3) (-4) (by decide)
  have e := h 4 3 (by decide)
  have k := h 4 (-3) (by decide)
  have l := h (-4) 3 (by decide)
  have m := h (-4) (-3) (by decide)
  have n := h 5 0 (by decide)
  have o := h (-5) 0 (by decide)
  unfold mass at hp ⊢
  rw [abs_le]
  constructor <;> linarith

/--
id: F3320
from: [I0487, F3317, F3318, F3319, E03469]
keywords: [Qwen3, cubic impossibility, constant energy, integer rounded output, last layer]

Conditional on the ten reported Q10 values, a fixed real cubic followed
by one rounding cannot be within 2079830 integer units everywhere.
-/
theorem witness (f p g : ℤ → ℤ → ℝ) (hp : mass p=0)
    (hi : ∀ t s : ℤ, t^2+s^2=25 ∧ t ≠ 0 → |g t s-p t s| ≤ 1/2)
    (ha : f 3 4 = -132529551) (hb : f 3 (-4) = 35563648)
    (hc : f (-3) 4 = -86484833) (hd : f (-3) (-4) = 30030042)
    (he : f 4 3 = -100100200) (hj : f 4 (-3) = 26127169)
    (hk : f (-4) 3 = -42326130) (hl : f (-4) (-3) = 18640376)
    (hm : f 5 0 = -3459391) (hn : f (-5) 0 = 16844) :
    ∃ t s : ℤ, (t^2+s^2=25 ∧ t ≠ 0) ∧ 2079830 < |f t s-g t s| := by
  by_contra! h
  have z := limit f p g 2079830 hp hi h
  norm_num [mass,ha,hb,hc,hd,he,hj,hk,hl,hm,hn] at z

end Akita.CubicCircle
