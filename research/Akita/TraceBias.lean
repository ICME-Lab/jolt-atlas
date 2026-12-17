import Akita.PoleAxis
import Akita.PublicPages

/-! I0590. The physical opening uses signed planes with zero padding.
The final product sumcheck uses logical values, including the row bias. -/
namespace Akita.TraceBias
open Finset LowProjection
noncomputable section
variable {F I : Type*} [Field F]

/--
id: F3943
from: [I0590, F0410]
keywords: [integer pair, sumcheck, first slot, quadratic coefficient]

The two transmitted statistics computed with small integer multipliers
give the entire first product polynomial given its Boolean sum. -/
theorem small (u v : ℤ) (a b t : F) :
    let s := (u:F)*a+(v:F)*b
    let x := a*(u:F)
    let z := (b-a)*((v-u:ℤ):F)
    ((u:F)+t*((v-u:ℤ):F))*mix t a b =
      x + (s-2*x)*t + z*t*(t-1) := by
  dsimp only
  push_cast
  rw [show (u:F)+t*((v:F)-u) = mix t u v from rfl, samples]
  ring

/--
id: F3944
from: [I0590, F0414, E04189]
keywords: [centered plane, padding, product, zero coefficient, folded row]

Replacing a logically centered padding value with zero preserves the
Boolean sum but can change the next value after mixing. -/
theorem discarded (x b y t : F) :
    x*y + b*0 = x*y + 0*0 ∧
    mix t x b * mix t y 0 - mix t x 0 * mix t y 0 = t*(1-t)*b*y := by
  unfold mix
  constructor <;> ring

/--
id: F3945
from: [I0590, F3944]
keywords: [padding counterexample, bilinear interpolation, missing offset]

For nonzero bias and live coefficient every non-Boolean challenge
distinguishes the two extensions. -/
theorem visible (x b y t : F) (hb : b ≠ 0) (hy : y ≠ 0) (ht : t ≠ 0) (h : t ≠ 1) :
    mix t x b * mix t y 0 ≠ mix t x 0 * mix t y 0 := by
  apply sub_ne_zero.mp
  rw [(discarded x b y t).2]
  exact mul_ne_zero (mul_ne_zero (mul_ne_zero ht (sub_ne_zero.mpr (Ne.symm h))) hb) hy

/--
id: F3946
from: [I0590, F3927]
keywords: [logical trace, centered plane, sparse correction, fold invariant]

A constant bias and additive corrections can stay separate through
any fold, with no nonzero challenge assumption. -/
theorem combine (a b u v bias r : F) :
    mix r (a+bias+u) (b+bias+v) = mix r a b + bias + mix r u v := by
  unfold mix
  ring

/--
id: F3947
from: [I0590, F3946, F0993]
keywords: [physical opening, sparse support, affine decoding, trace reduction]

The signed plane evaluation is determined by the logical terminal value,
one uniform bias and a partial sum over the correction support. -/
theorem terminal (s keep : Finset I) (sub : keep ⊆ s) (w x e : I → F) (b : F)
    (unit : ∑ i ∈ s, w i = 1) (support : ∀ i ∈ s, i ∉ keep → e i = 0) :
    (∑ i ∈ s, w i * (x i+b+e i)) - b - (∑ i ∈ keep, w i * e i) =
      ∑ i ∈ s, w i * x i := by
  have shrink : (∑ i ∈ keep, w i * e i) = ∑ i ∈ s, w i * e i :=
    sum_subset sub (fun i hi hi' => by rw [support i hi hi',mul_zero])
  simp only [mul_add, sum_add_distrib]
  rw [← sum_mul, unit, one_mul, shrink]
  ring

/--
id: F3948
from: [I0590, F3947]
keywords: [sparse correction, repeated index, physical opening, linearity]

A streamed list of corrections may repeat a coordinate if the logical
value includes their sum. No uniqueness assumption is needed. -/
theorem updates {J : Type*} [DecidableEq I] (s : Finset I) (edits : Finset J)
    (w : I → F) (key : J → I) (delta : J → F) (inside : ∀ j ∈ edits, key j ∈ s) :
    (∑ i ∈ s, w i * ∑ j ∈ edits, if key j = i then delta j else 0) =
      ∑ j ∈ edits, w (key j) * delta j := by
  simp only [mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro j hj
  rw [sum_eq_single_of_mem (key j) (inside j hj)]
  · simp
  · intro i _ ne
    simp [Ne.symm ne]

/--
id: F3949
from: [I0590, O0290, E04189]
keywords: [trace scratch, first fold, extension field, peak allocation]

For 451 planes of 1024 by 1024 entries and 16-byte fields, replacing
three full field arrays by two removes just over seven GiB. This
counts only the large plane arrays and excludes reduction scratch. -/
theorem bytes :
    let w := 451*1024*1024*16
    3*w-2*w = 7566524416 ∧ 7*2^30 < w ∧ w < 8*2^30 := by decide

end
end Akita.TraceBias
