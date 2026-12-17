import Akita.VocabularyRepair
import Akita.SharedRows

/-! I0565. Shared vocabulary model readings after sparse and dense
reductions, and signed lifting at the readout boundary. -/
namespace Akita.VocabularyProof
open Finset HeadCover FoldedCover

/--
id: F3816
from: [I0565, F0058, F0544, F3802, E03971]
keywords: [integer lift, raw score, exact comparison, signed vocabulary]

Both positive and negative raw scores lift at this registered radius.
-/
theorem original (w y : Row) (v : ℤ) (hw : HeadCover.sq w ≤ 2048^2)
    (hy : HeadCover.sq y ≤ (2^29)^2) (hv : |v| ≤ 2^40)
    (eq : (v : ZMod P) = (dot w y : ZMod P)) :
    v = dot w y := by
  have k : dot w y^2 ≤ HeadCover.sq w*HeadCover.sq y :=
    sum_mul_sq_le_sq_mul_sq univ w y
  have n : 0 ≤ HeadCover.sq y := sum_nonneg fun _ _ => sq_nonneg _
  have t := k.trans (mul_le_mul hw hy n (sq_nonneg _))
  have b : |dot w y| ≤ 2^40 := by
    rw [abs_le]
    constructor <;> nlinarith only [t]
  exact Parity.no_wrap hv b (by decide) eq

/--
id: F3817
from: [I0565, F0058, F3303, F3304, F3808, E03972]
keywords: [signed displacement, range lift, sparse comparison, low word]

A signed multiple of one alphabet can be restored on a direct cell.
-/
theorem direct (r k w : ℤ) (hr : |r| ≤ 2^23+2^21)
    (hk : |k| ≤ 256) (hw : 0 ≤ w ∧ w < 65536)
    (eq : (r : ZMod P) = (w : ZMod P)+65536*(k : ZMod P)) :
    r = w+65536*k ∧ (0 ≤ k → 0 ≤ r) := by
  rw [abs_le] at hk
  have e : r = w+65536*k := by
    apply Parity.no_wrap (p:=P) (M:=2^25) (hr.trans (by decide))
      (by rw [abs_le]; omega) (by decide)
    push_cast
    exact eq
  exact ⟨e,by omega⟩

variable {I T B D K F : Type*}

/--
id: F3818
from: [I0565, F1880, F1886, F3805, F3809, F3814, E03972]
keywords: [moment slack, public high word, range product, low digit]

The doubled equation handles the hidden low word and the publicly
bound high limb, including the minus one at the acceptance boundary.
-/
theorem slack (s : Finset I) (d : I → ℤ) (c h l : ℤ)
    (hh : 0 ≤ h ∧ h < 65536) (hl : 0 ≤ l ∧ l < 65536)
    (eq : (2:ZMod P)*l =
      (c : ZMod P)*(c+3) - 131072*(h:ZMod P) -
      ∑ i ∈ s, ((d i : ZMod P)-c)*(d i-c-1:ZMod P)) :
    (0 ≤ l+65536*h ∧ l+65536*h < 2^32) ∧
    (∑ i ∈ s, (MomentTail.tri (d i-c) : ZMod P)) +
      ((l+65536*h:ℤ) : ZMod P) = (MomentTail.tri (-1-c) : ZMod P)-1 := by
  refine ⟨by omega,?_⟩
  have two (x : ℤ) : (2:ZMod P)*MomentTail.tri x = (x:ZMod P)*(x-1) := by
    have t := congrArg (fun n : ℤ => (n:ZMod P)) (MomentTail.twice x)
    push_cast at t
    exact t
  have cancel (a b : ZMod P) (e : 2*a=2*b) : a=b := by
    calc
      a = 9223372036854775779*(2*a) := by
        rw [←mul_assoc, show (9223372036854775779:ZMod P)*2=1 by decide,one_mul]
      _ = b := by
        rw [e,←mul_assoc, show (9223372036854775779:ZMod P)*2=1 by decide,one_mul]
  apply cancel
  rw [mul_add,mul_sub,mul_sum,two]
  simp only [two]
  push_cast
  rw [mul_add (2:ZMod P) (l:ZMod P),eq]
  ring

variable [Field F] [Fintype B] [Fintype I] [Fintype T] [Fintype D] [Fintype K]

/--
id: F3819
from: [I0565, F0253, F1363, F3306, E03971]
keywords: [sparse read, exact edge, tied matrix, channel point]

Repeated tile-row indices combine after the edge rounds. The tags
on the other factor have already entered its channel vector.
-/
theorem edges [DecidableEq I] (slot : K → I) (g : K → F)
    (W : I → D → F) (Y : D → F) :
    (∑ j, (∑ k, g k * W (slot k) j) * Y j) =
    ∑ i, scatter slot g i * ∑ j, W i j * Y j := by
  rw [SharedRows.middle W]
  exact sum_congr rfl fun j _ => by rw [transpose slot g (fun i => W i j)]

/--
id: F3820
from: [I0565, F0252, F0253, F3819, E03973]
keywords: [direct projection, slab, tile, time contraction, vocabulary]

After contracting a direct slab, the residual term using W has
one low row factor and an unrestricted channel vector per tile.
-/
theorem slab (W : B → I → D → F) (Q : T → D → F) (p : I → F) (g : B → T → F) :
    (∑ b, ∑ t, g b t * ∑ i, p i * ∑ j, W b i j * Q t j) =
    ∑ b, ∑ j, (∑ i, p i * W b i j) * ∑ t, g b t * Q t j := by
  refine sum_congr rfl fun b _ => ?_
  simp only [SharedRows.middle (W b) p]
  simp only [mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun t _ => by ring

omit [Fintype T] in
/--
id: F3821
from: [I0565, F0256, F3819, F3820, E03971]
keywords: [one opening, channel merge, sparse score, vocabulary projection]

Merge any number of direct slabs, or a single dense moment read,
with the sparse terminal only after their common row point is known.
-/
theorem joined (W : B → I → D → F) (p : I → F)
    (X : K → B → D → F) (S : B → F) (Y : D → F) (u : F) :
    (∑ k, ∑ b, ∑ j, (∑ i, p i * W b i j) * X k b j) +
      u*(∑ b, S b * ∑ j, (∑ i, p i * W b i j) * Y j) =
    ∑ b, ∑ j, (∑ i, p i * W b i j) * ((∑ k, X k b j) + u*S b*Y j) := by
  rw [← SharedRows.merge (fun b j => ∑ i, p i * W b i j)
    (fun b j => ∑ k, X k b j) S Y u]
  congr 1
  rw [sum_comm]
  exact sum_congr rfl fun b _ => by simp only [mul_sum]; rw [sum_comm]

/--
id: F3822
from: [I0565, F0252, F0256, F3821, E03971]
keywords: [Akita columns, shared point, channel fold, signed model]

The two coordinate reductions present the same tensor read for
each column. The physical order stores the channel index first.
-/
theorem address (W : I → D → F) (p : I → F) (q : D → F) :
    (∑ j, q j * ∑ i, p i * W i j) =
    ∑ i, ∑ j, (p i*q j) * W i j := by
  rw [sum_comm (s:=univ) (t:=univ) (f:=fun i j => p i*q j * W i j)]
  simp only [mul_sum]
  exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring

end Akita.VocabularyProof
