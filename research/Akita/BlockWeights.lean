import Akita.PackedForest
import Akita.DeviceEndpoints

/-! I0734. Row coefficients and a late common multiplier on a tile.
No identity requires an inverse or a nonzero equality factor. -/
namespace Akita.BlockWeights
open Finset QuotientReads
variable {F : Type*} [Field F]

/--
id: F5510
from: [I0734]
keywords: [attention row, affine occurrence, time coefficient, histogram, causal key]

The intercept and slope depend only on the query row. The last
projection uses the value at the reflected key position.
-/
theorem rowWeight (a u v z t k : F) :
    1+z*(a*(k-t)+u+z*v) = (1+z*(u+z*v)-(z*a)*t)+(z*a)*k := by
  ring

/--
id: F5511
from: [I0734, F3939]
keywords: [integer key, common mark, curvature, mixed fractions, signed difference]

An adjacent pair with a common mark uses a single integer difference
even when the weights include projected dictionary cells.
-/
theorem marked (a b c m w v r : F) (g k : ℤ) :
    ((c-(m+k))-(c-(m+g))) *
      ((v+r*(a+b-c-(m+k)))-(w+r*(a+b-c-(m+g)))) =
    (↑(g-k) : F)*((v-w)+r*↑(g-k)) := by
  rw [DeviceEndpoints.curvature, add_sub_add_left_eq_sub, Int.cast_sub]

/--
id: F5512
from: [I0734, F0920]
keywords: [equality suffix, contiguous tile, block reduction, sumcheck, high address]

At any high address, a tile contained in one low row can apply its
high weight once to the completed sum. Each component of the message
can use a different integrand on exactly the same indices.
-/
theorem tile (x y : List F) (k offset len : ℕ) (f : ℕ → F)
    (h : offset+len ≤ 2^x.length) :
    (∑ i ∈ range len, weight (x++y) (2^x.length*k+(offset+i)) * f i) =
    weight y k * ∑ i ∈ range len, weight x (offset+i) * f i := by
  rw [mul_sum]
  apply sum_congr rfl
  intro i hi
  have hh := mem_range.mp hi
  rw [PackedForest.factorWeight _ _ _ _ (by omega)]
  ring

/--
id: F5513
from: [I0734, F5512]
keywords: [aligned tile, CUDA block, low row, high address, equality sum]

A tile width dividing the low row length suffices at every block
index. The index is divided by the number of tiles in one row.
-/
theorem aligned (x y : List F) (width count block : ℕ) (f : ℕ → F)
    (hc : 0 < count) (hw : 2^x.length = width*count) :
    (∑ i ∈ range width, weight (x++y) (width*block+i) * f i) =
    weight y (block/count) * ∑ i ∈ range width, weight x (width*(block%count)+i) * f i := by
  have fit : width*(block%count)+width ≤ 2^x.length := by
    rw [hw, ← Nat.mul_succ]
    exact Nat.mul_le_mul_left _ (Nat.mod_lt block hc)
  rw [← tile _ _ _ _ _ _ fit]
  apply sum_congr rfl
  intro i _
  have split : width*block = 2^x.length*(block/count) + width*(block%count) := by
    rw [hw, Nat.mul_assoc, ← Nat.left_distrib, Nat.div_add_mod]
  rw [split, Nat.add_assoc]

end Akita.BlockWeights
