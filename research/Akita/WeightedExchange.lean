import Akita.ShortSite

/-! I0772. Apply the suffix weight to the two cross sums, one
message per lane. Fold all products of one short dot together. -/
namespace Akita.WeightedExchange
open Finset GateLanes Fold59 ShortRebuild RoundTie
open scoped Classical

section
variable {F : Type*} [Field F]
/--
id: F5763
from: [I0772, F5585, F5586, F5587, F5588, E05460]
keywords: [pair exchange, delayed weight, fraction gate, curvature, switched endpoint]

In the fraction gate the lane carrying the first endpoint
accepts the second endpoint and returns its own curvature.
The two weighted values use opposite local orders.
-/
theorem exchange (x w t : F) (a b c d : F × F) :
    let i := GateLanes.lane x 1 a.1 b.2 c.1 d.2
    let j := GateLanes.lane x 1 a.2 (GateLanes.shift t b).1 c.2 (GateLanes.shift t d).1
    (w*(i.1+j.1),w*(j.2+i.2)) =
      (w*FoldCarry.pick x (target t a b) (target t c d),w*target t (c-a) (d-b)) := by
  rw [← ratios x w t a b c d]
  apply Prod.ext <;> simp [GateLanes.lane] <;> ring
end

/--
id: F5764
from: [I0772, F5507, E05461]
keywords: [wide carry, 32-bit correction, 59 fold, deferred reduction]

A high counter below 2^20 still fits the original correction
instruction, including the bias and both carries from below.
-/
theorem columns (l h c : ℕ) (hl : l < 2^64) (hh : h < 2^64) (hc : c < 2^20) :
    col0 l h < 2^38 ∧ col1 l h < 2^38 ∧ body l h < 2^64 ∧
    59 ≤ charge l h c ∧ charge l h c < 2^32 ∧
    l + 2^64*h + 2^128*c + 59 =
       body l h + charge l h c + P*(h + high (col1 l h) + (2^64+59)*c) := by
  unfold body charge col1 col0 high low base P
  omega

/--
id: F5765
from: [I0772, F5509, F5678, F5728, F5764]
keywords: [accumulated products, canonical reduction, short dot, high limb]

All operands may be arbitrary unsigned words. Only the exact
accumulated integer enters the single final reduction.
-/
theorem dot {I : Type*} (s : Finset I) (x y : I → ℕ) (l h c : ℕ)
    (n : s.card ≤ 2^20) (hx : ∀ i ∈ s, x i < 2^64) (hy : ∀ i ∈ s, y i < 2^64)
    (hl : l < 2^64) (hh : h < 2^64)
    (sum : (∑ i ∈ s, x i*y i) = l+2^64*h+2^128*c) :
    c<2^20 ∧ finish (body l h) (charge l h c) = (∑ i ∈ s, x i*y i)%P := by
  have small : (∑ i ∈ s, x i*y i) < 2^148 := by
    calc
      _ ≤ ∑ _i ∈ s, (2^64-1)*(2^64-1) :=
        sum_le_sum fun i hi => Nat.mul_le_mul (Nat.le_sub_one_of_lt (hx _ hi))
          (Nat.le_sub_one_of_lt (hy _ hi))
      _ < _ := by rw [sum_const,smul_eq_mul]; omega
  have hc : c<2^20 := by omega
  obtain ⟨_,_,hr,hd,hs,eq⟩ := columns l h c hl hh hc
  have e : (∑ i ∈ s, x i*y i) = (body l h + charge l h c - 59) +
      P*(h + high (col1 l h) + (2^64+59)*c) := by omega
  refine ⟨hc,?_⟩
  rw [ShortSite.cut _ _ hr hd (by unfold P; omega),e,Nat.add_mul_mod_self_left]

/--
id: F5766
from: [I0772, F5509, F5764, F5765]
keywords: [addc, carry chain, exact wide sum, limb update]

Two 64-bit additions and a high carry increment preserve the
exact value. The high limb has room even on the last step.
-/
theorem chain (l h c x y : ℕ) (hl : l < 2^64) (hh : h < 2^64)
    (hc : c < 2^20) (hx : x < 2^64) (hy : y < 2^64) :
    let a := l+x
    let b := h+y+a/2^64
    let next := c+b/2^64
    a/2^64 ≤ 1 ∧ b/2^64 ≤ 1 ∧ next<2^32 ∧
      a%2^64+2^64*(b%2^64)+2^128*next =
        l+2^64*h+2^128*c+(x+2^64*y) := by
  dsimp only
  omega

/--
id: F5767
from: [I0772, F5588, F5765]
keywords: [grid stride, equality tile, paired lanes, terms per coordinate]

For grids using 128 pairs per block, at most 2^30 sites and a
saturated 32768-block grid, each lane processes at most 256
sites. Before saturation the per-block count is at most 256.
Two base products per site fit either way.
-/
theorem visits (n grid j : ℕ) (size : n ≤ 2^30)
    (shape : grid=32768 ∨ n≤256*grid) (hit : j*(128*grid)<n) :
    j<256 ∧ 2*(j+1) ≤ 2^20 := by
  rcases shape with h|h
  · rw [h] at hit
    omega
  have j2 : j<2 := by
    by_contra! h2
    have t := Nat.mul_le_mul_right (128*grid) h2
    omega
  omega

end Akita.WeightedExchange
