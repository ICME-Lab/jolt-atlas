import Akita.AlignedRuns
import Akita.TwoPoints

/-! I0451. Compute the original dense messages for a nonconstant
prefix and an omitted suffix of complete homogeneous blocks. -/
namespace Akita.ConstantSuffix
open Finset QuotientReads TreeEndpoints
variable {F A B : Type*} [Field F]

def fill (k : ℕ) (v : ℕ → A) (a : A) (i : ℕ) := if i < k then v i else a

/--
id: F3074
from: [I0451, F2553, E03184, E03185]
keywords: [constant suffix, pair reduction, low bits, adjacent children]

Pairing an arbitrary even prefix leaves another arbitrary prefix
and a single repeated tail. No boundary node must be carried. -/
theorem pair (g : A → A → B) (a : A) (v : ℕ → A) (k : ℕ) :
    RepeatBlocks.liftPair g (fill (2*k) v a) =
      fill k (RepeatBlocks.liftPair g v) (g a a) := by
  funext i
  unfold RepeatBlocks.liftPair fill
  by_cases h : i < k
  · rw [if_pos (by omega : 2*i<2*k),if_pos (by omega : 2*i+1<2*k),if_pos h]
  · rw [if_neg (by omega : ¬2*i<2*k),if_neg (by omega : ¬2*i+1<2*k),if_neg h]

/--
id: F3075
from: [I0451, F0719, F3074, E03185]
keywords: [interleaved fold, paired endpoints, homogeneous blocks, sumcheck]

Folding across a non-sibling coordinate preserves both constant
endpoints, even for a challenge equal to zero or one. -/
theorem fold (g : A → A → A) (a : A) (v : ℕ → A) (k : ℕ) (fix : g a a = a) :
    (fun i => g (fill (4*k) v a (4*(i/2)+i%2))
      (fill (4*k) v a (4*(i/2)+2+i%2))) =
    fill (2*k) (fun i => g (v (4*(i/2)+i%2)) (v (4*(i/2)+2+i%2))) a := by
  funext i
  unfold fill
  by_cases h : i < 2*k
  · rw [if_pos (by omega : 4*(i/2)+i%2<4*k),
      if_pos (by omega : 4*(i/2)+2+i%2<4*k),if_pos h]
  · rw [if_neg (by omega : ¬4*(i/2)+i%2<4*k),
      if_neg (by omega : ¬4*(i/2)+2+i%2<4*k),if_neg h,fix]

/--
id: F3076
from: [I0451, F0718, F0719, F1472, E03184, E03185]
keywords: [fraction tree, padding, pole, repeated squaring, curvature]

The raw numerator stays zero and the denominator squares. The
constant group contributes zero curvature and the displayed endpoint. -/
theorem block (z t r : F) (h : ℕ) :
    let a := ((0:F),z^(2^h : ℕ))
    line t a a = a ∧ join a a = (0,z^(2^(h+1) : ℕ)) ∧
    proj r (join (a-a) (a-a)) = 0 ∧
    proj r (join a a) = r*z^(2^(h+1) : ℕ) := by
  simp [line,LowProjection.mix,join,proj,pow_succ,pow_mul]

/--
id: F3077
from: [I0451, F0784, F1140, F2552, F2559, F2560, E03185, E03186]
keywords: [sumcheck, aligned run, inactive tail, prefix mass, low bits]

A constant suffix of whole blocks contracts to one high mass.
The result covers a fully empty or a completely populated prefix. -/
theorem aggregate (lo hi : List F) (k : ℕ) (a : F) (fit : k ≤ 2^hi.length) :
    (∑ j ∈ range (2^hi.length-k), ∑ i ∈ range (2^lo.length),
      weight (lo++hi) (2^lo.length*(k+j)+i) * a) =
      (1-AlignedRuns.pref hi k)*a := by
  have e := AlignedRuns.run lo hi k (2^hi.length-k) (by omega) (fun _ => a)
  rw [Nat.add_sub_of_le fit,AlignedRuns.leftMass _ _ le_rfl,CutForest.mass,
    QuotientReads.dense] at e
  simp only [← sum_mul,CutForest.mass,one_mul] at e
  simpa only [← sum_mul] using e

/--
id: F3078
from: [I0451, F3076, F3077, E03184, E03185]
keywords: [tree message, active prefix, aggregated padding, weighted equality]

Replacing all inactive evaluations by one weighted term leaves
the dense result unchanged for every active table. -/
theorem dense (lo hi : List F) (k : ℕ) (a : F) (v : ℕ → ℕ → F)
    (fit : k ≤ 2^hi.length) :
    (∑ j ∈ range (2^hi.length), ∑ i ∈ range (2^lo.length),
      weight (lo++hi) (2^lo.length*j+i) * (if j<k then v j i else a)) =
    (∑ j ∈ range k, ∑ i ∈ range (2^lo.length),
      weight (lo++hi) (2^lo.length*j+i) * v j i) +
      (1-AlignedRuns.pref hi k)*a := by
  conv_lhs => arg 1; rw [← Nat.add_sub_of_le fit]
  rw [sum_range_add,← aggregate _ _ _ _ fit]
  apply congrArg₂ (· + ·)
  · exact sum_congr rfl fun j hj => sum_congr rfl fun i _ => by rw [if_pos (mem_range.mp hj)]
  · exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by rw [if_neg (show ¬k+j<k by omega)]

/--
id: F3079
from: [I0451, F1472, F1479, F3076, E03185]
keywords: [paired poles, interpolation, padding, known correction]

After mixing both raw roots, the ordinary shared-bottom correction
also applies to a pair of padded leaves with zero key and weight. -/
theorem mixed (z w t : F) :
    TwoPoints.line t (z*z) (w*w) - TwoPoints.corr t (w-z) (w-z) =
      TwoPoints.line t z w * TwoPoints.line t z w := by
  simpa only [sub_zero] using TwoPoints.scalar t (0:F) 0 z w

/--
id: F3080
from: [I0451, E03184, E03185, E03186]
keywords: [dyadic tile, active rows, capacity, integer bound]

Rounding up to whole tiles loses less than one tile, never
exceeds capacity and preserves the number of real rows. -/
theorem rows (t p n : ℕ) (hp : 0 < p) (cap : t ≤ p*n) :
    let k := (t+p-1)/p
    k ≤ n ∧ t ≤ p*k ∧ p*k < t+p := by
  dsimp
  have l := Nat.mod_lt (t+p-1) hp
  have e := Nat.mod_add_div (t+p-1) p
  refine ⟨?_,by omega,by omega⟩
  by_contra! h
  have := Nat.mul_le_mul_left p (show n+1 ≤ (t+p-1)/p by omega)
  rw [Nat.mul_add,Nat.mul_one] at this
  omega

end Akita.ConstantSuffix
