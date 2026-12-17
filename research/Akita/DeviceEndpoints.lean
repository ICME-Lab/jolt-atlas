import Akita.PoleAxis
import Akita.MixedPoles
import Akita.PublicPages

/-! I0589. The inherited endpoints are at an already fixed suffix.
Keep the child slot and the numerator/denominator lanes through each fold. -/
namespace Akita.DeviceEndpoints
open Finset LowProjection TreeEndpoints
noncomputable section
variable {F I : Type*} [Field F]

def source (width i bit : ℕ) := 2 * width * (i/width) + i%width + bit*width

/--
id: F3935
from: [I0589, F0991, E04182]
keywords: [lane preservation, GKR, flat array, child bit, stride]

A flattened fold between two consecutive rows preserves every lane.
Both input addresses lie in the declared source extent. -/
theorem stride (width n j lane bit : ℕ) (h : lane < width) (hj : j < n) (hb : bit < 2) :
    source width (width*j+lane) bit = width*(2*j+bit)+lane ∧
    source width (width*j+lane) bit < 2*width*n := by
  have hw : 0 < width := by omega
  have addr : source width (width*j+lane) bit = width*(2*j+bit)+lane := by
    simp only [source,Nat.mul_add_div hw,Nat.div_eq_of_lt h,Nat.add_zero,
      Nat.mul_add_mod,Nat.mod_eq_of_lt h]
    ring
  refine ⟨addr, ?_⟩
  rw [addr]
  calc
    _ < width*(2*j+bit) + width := Nat.add_lt_add_left h _
    _ = width*(2*j+bit+1) := by ring
    _ ≤ width*(2*n) := Nat.mul_le_mul_left _ (by omega)
    _ = _ := by ring

/--
id: F3936
from: [I0589, F3935, F3927]
keywords: [fold order, pole axis, child pair, GKR]

The raw stride-two fold into the centered array is the same as
subtracting each key at the pole first and folding whole pairs. -/
theorem centered (w : ℕ → F) (v z t : F) (j lane : ℕ) (h : lane < 2) :
    let i := 2*j+lane
    v - w (source 2 i 0) - t*(w (source 2 i 1)-w (source 2 i 0)) + (z-v) =
      mix t (z - w (4*j+lane)) (z - w (4*j+2+lane)) := by
  dsimp only
  rw [(stride 2 (j+1) j lane 0 h (by omega) (by decide)).1,
      (stride 2 (j+1) j lane 1 h (by omega) (by decide)).1,
      show 2*(2*j+0)+lane = 4*j+lane by omega,
      show 2*(2*j+1)+lane = 4*j+2+lane by omega]
  unfold mix
  ring

/--
id: F3937
from: [I0589, F3936, E04182]
keywords: [counterexample, adjacent fold, child slot, pole shift]

On the word block 0, 0, 1, 0 even an unshifted Boolean fold can
distinguish the two child layouts over every field. -/
theorem mismatch (z : F) :
    mix 1 (z-0) (z-1) ≠ mix 1 (z-0) (z-0) := by simp [mix]

def record (s : Finset I) (h g w : I → F) (a b c : F) : F × F :=
  (∑ i ∈ s, h i * ((c-g i)*w i), ∑ i ∈ s, h i * ((a-g i)*(b-g i)))

/--
id: F3938
from: [I0589, F0718, F2980]
keywords: [unprojected endpoints, weighted lookup, shared suffix, mixed poles]

The unprojected numerator and denominator already sent at a suffix
suffice for every subsequent mixer. Use the full suffix including padding. -/
theorem known (s : Finset I) (h g w : I → F) (a b c r : F)
    (unit : ∑ i ∈ s, h i = 1) :
    proj r (record s h g w a b c) - r*(a-c)*(b-c) =
      ∑ i ∈ s, h i * ((c-g i)*(w i+r*(a+b-c-g i))) := by
  dsimp only [record, proj]
  rw [mul_sum, ← sum_add_distrib, ← MixedPoles.weighted s h g w a b c r unit]
  congr 1
  apply sum_congr rfl
  intro i _
  ring

/--
id: F3939
from: [I0589, F2979, F3929]
keywords: [curvature, raw address difference, projected denominator, common shift]

Both poles and the interpolation point disappear from the product
of differences. The fresh projection scalar remains. -/
theorem curvature (a b c g k w v r : F) :
    ((c-k)-(c-g))*((v+r*(a+b-c-k))-(w+r*(a+b-c-g))) =
      (g-k)*((v-w)+r*(g-k)) := by ring

/--
id: F3940
from: [I0589, F0722, F3938, F3939]
keywords: [endpoint reuse, bilinear gate, mixed poles, GKR, lookup]

At the fraction-to-scalar boundary the complete unscaled first round
uses the two endpoint records and a single sum over raw differences. -/
theorem transition (s : Finset I) (h g k w v : I → F) (a b c r t : F)
    (unit : ∑ i ∈ s, h i = 1) :
    (∑ i ∈ s, h i * (mix t (c-g i) (c-k i) *
      mix t (w i+r*(a+b-c-g i)) (v i+r*(a+b-c-k i)))) =
      quad t (proj r (record s h g w a b c) - r*(a-c)*(b-c))
        (proj r (record s h k v a b c) - r*(a-c)*(b-c))
        (∑ i ∈ s, h i * ((g i-k i)*((v i-w i)+r*(g i-k i)))) := by
  have step := TreeEndpoints.scalar s h (fun i => c-g i) (fun i => w i+r*(a+b-c-g i))
    (fun i => c-k i) (fun i => v i+r*(a+b-c-k i)) _ _
    (known s h g w a b c r unit) (known s h k v a b c r unit) t
  simp only [curvature] at step
  exact step

/--
id: F3941
from: [I0589, F3930, F3940]
keywords: [constant slot, fraction endpoint, sign, common correction]

Subtracting the public factor correction at the two endpoints
subtracts one scaled value from the transmitted constant. -/
theorem subtract (p x l r d k : F) :
    PoleAxis.cubic p x (l-k) (r-k) d =
      ((PoleAxis.cubic p x l r d).1 - p*(1-x)*k, (PoleAxis.cubic p x l r d).2) := by
  simpa only [sub_eq_add_neg, mul_neg] using PoleAxis.constantSlot p x l r d (-k)

/--
id: F3942
from: [I0589, F3939]
keywords: [sumcheck, shared key, affine projection, folded factors]

The final leaf fold may introduce both shifts and the tag after
the raw key and weight have been folded with the challenge. -/
theorem factors (a b c g k w v r t : F) :
    mix t (c-g) (c-k) = c-mix t g k ∧
    mix t (w+r*(a+b-c-g)) (v+r*(a+b-c-k)) =
      mix t w v+r*(a+b-c-mix t g k) := by
  unfold mix
  constructor <;> ring

end
end Akita.DeviceEndpoints
