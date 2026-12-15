import Akita.SingleRoot

/-! A routed tile and a shared tile can contribute to the same down sum.
The public transcript still requires authenticated local values. -/
namespace Akita.MaverickProducts
open Finset
variable {F T I K J M : Type*} [Field F] [Fintype T] [Fintype I]
    [Fintype K] [Fintype J] [Fintype M] [DecidableEq M]

/--
id: F1583
from: [I0235, F0634, F0635]
keywords: [expert routing, raw output, common row projection, time projection]

Dispatch inside an unrounded product agrees with a time sum over
each expert's own operand, with zero outside its actual mask.
-/
theorem selected (a : I → F) (b : T → F) (w : M → I → K → F) (x : T → K → F)
    (pick : T → M) (tag : F) :
    tag * (∑ t, b t * ∑ i, a i * ∑ k, w (pick t) i k * x t k) =
    ∑ e, ∑ k, (∑ i, a i * w e i k) * (tag * ∑ t, b t * if pick t = e then x t k else 0) := by
  let z := fun (e : M) t k => if pick t = e then x t k else 0
  have eq := fun e => Routed.tile a b (w e) (z e) tag
  calc
    _ = ∑ e, tag * (∑ t, b t * ∑ i, a i * ∑ k, w e i k * z e t k) := by
      simp only [z, mul_sum]
      rw [sum_comm (s := (univ : Finset M))]
      refine sum_congr rfl fun t _ => ?_
      rw [sum_comm (s := (univ : Finset M))]
      refine sum_congr rfl fun i _ => ?_
      rw [sum_comm (s := (univ : Finset M))]
      refine sum_congr rfl fun k _ => ?_
      rw [←mul_sum, ←mul_sum, ←mul_sum, Routed.dispatch pick (fun e => w e i k)]
    _ = _ := sum_congr rfl fun e _ => eq e

/--
id: F1584
from: [I0235, F0635, F1583]
keywords: [shared down projection, routed expert, pre-shift product, integer inference]

The exact down output can be accumulated before the input and row
projections or after them. The same destination tag appears on both.
-/
theorem down (a : I → F) (b : T → F) (u : I → J → F) (y : T → J → F)
    (w : M → I → K → F) (x : T → K → F) (pick : T → M) (tag : F) :
    tag * (∑ t, b t * ∑ i, a i *
      ((∑ j, u i j * y t j) + ∑ k, w (pick t) i k * x t k)) =
    (∑ j, (∑ i, a i * u i j) * (tag * ∑ t, b t * y t j)) +
    ∑ e, ∑ k, (∑ i, a i * w e i k) * (tag * ∑ t, b t * if pick t = e then x t k else 0) := by
  simp only [mul_add, sum_add_distrib]
  rw [Routed.tile, selected]

/--
id: F1585
from: [I0234, E01964]
keywords: [GGUF, row tiling, column slab, invertible layout]

An expert-major slab in a possibly short row piece recovers the expert
and column. Four 256-value blocks determine the row and group.
-/
theorem inverse (cols e j i k u : ℕ) (hj : j < cols) (hk : k < 4) (hu : u < 256) :
    let slab := j+cols*e
    let index := (i*4+k)*256+u
    slab/cols=e ∧ slab%cols=j ∧ index/1024=i ∧ index/256%4=k ∧ index%256=u ∧
      1024*(slab%cols)+256*(index/256%4)+index%256 = 1024*j+256*k+u := by
  dsimp
  have h : 0 < cols := by omega
  rw [Nat.add_mul_div_left _ _ h, Nat.div_eq_of_lt hj, Nat.add_mul_mod_self_left,
    Nat.mod_eq_of_lt hj, zero_add]
  omega

/--
id: F1586
from: [I0235, E01967]
keywords: [double buffer, fold, working set, terminal verification]

At these extents no second or later fold can overwrite original local data
when the first fold targets the smaller buffer.
-/
theorem retained (rounds : ℕ) (hr : 2 ≤ rounds) :
    1673*2^20 / 2^rounds ≤ (373+52)*2^20 ∧
    (373+52+24*52)*2^20 = 1673*2^20 ∧
    1673*2^20 / 4 + 7077888 = (373+52)*2^20 := by
  have h : 4 ≤ (2:ℕ)^rounds := by
    simpa using Nat.pow_le_pow_right (by decide : 0 < 2) hr
  refine ⟨(Nat.div_le_div_left h (by decide)).trans (by decide), by decide, by decide⟩

/--
id: F1587
from: [I0234, I0235, E01966]
keywords: [Maverick, range, integer product, field reduction]

Even using the full SiLU and up bounds, a down product and its partial
sums stay below 2^53. The field separates any two such signed sums.
-/
theorem raw {H : Type*} (s : Finset H) (n : s.card ≤ 16384) (a w : H → ℤ)
    (ha : ∀ i ∈ s, |a i| ≤ 4095*32768) (hw : ∀ i ∈ s, |w i| ≤ 4095) :
    |∑ i ∈ s, a i*w i| < 2^53 ∧ 2*(2:ℤ)^53 < 2^64-59 := by
  refine ⟨?_, by decide⟩
  calc
    _ ≤ ∑ i ∈ s, |a i * w i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (4095:ℤ)*32768*4095 := by
      refine sum_le_sum fun i hi => ?_
      rw [abs_mul]
      exact mul_le_mul (ha i hi) (hw i hi) (abs_nonneg _) (by norm_num)
    _ < _ := by rw [sum_const, nsmul_eq_mul]; omega

end Akita.MaverickProducts
