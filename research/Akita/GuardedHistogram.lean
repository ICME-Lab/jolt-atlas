import Akita.ColumnLookup
import Akita.ShiftWork
import Akita.HistogramColumn

/-! I0744. A single guarded reciprocity check and a linear last layer.
The work bound is for one ideal query with a fixed false table. -/
namespace Akita.GuardedHistogram
open Finset LateResidues ColumnLookup ShiftWork Suffix
variable {F I : Type} [Field F]

/--
id: F5552
from: [I0744, F4412]
keywords: [weight normalization, reciprocal, zero coefficient, single pole]

Normalize a live occurrence and an appended dictionary entry with
the same unit, including when the live coefficient is zero.
-/
theorem cell [DecidableEq F] (θ w a z k d : F) :
    HistogramColumn.unit θ *
      (HistogramColumn.live θ * w / (z-k) + (-a / HistogramColumn.unit θ) / (z-d)) =
      θ * (w / (z-k)) - a / (z-d) := by
  obtain ⟨nz,eq⟩ := HistogramColumn.scale θ
  rw [mul_add,← mul_div_assoc,← mul_assoc,eq,← mul_div_assoc,
    mul_div_cancel₀ _ nz,neg_div,mul_div_assoc,← sub_eq_add_neg]

/--
id: F5553
from: [I0744, F5552]
keywords: [linear pair, multilinear leaf, key, weight, shared endpoint]

Two linear leaf coordinates at the fresh sibling coin require
no claimed product between the address and the weight.
-/
theorem sibling (z l h a b r : F) :
    z - ((1-r)*(z-l)+r*(z-h)) = (1-r)*l+r*h ∧
    a+r*(b-a) = (1-r)*a+r*b := by constructor <;> ring

/--
id: F5554
from: [I0744, F1810, F1333]
keywords: [late histogram, false table, ideal query, degree, pole exclusion]

For a fixed erroneous weighted histogram, price the full occurrence
and dictionary count. Include out-of-domain adversarial addresses.
-/
theorem protectLate [Fintype F] [DecidableEq F] (s : Finset I) (u w : I → F)
    (d : Finset F) (c : F → F) (bad : ∃ x ∈ poles s u d, bins s u w x - pad d c x ≠ 0)
    (a : Finset F) (ok : ∀ z ∈ a, passes s u w d c z)
    {b j : ℕ} (price : priced (Fintype.card F) (s.card+d.card-1) b j) :
    bound (2^b) 1 (allowed a j) := by
  have small := (ColumnLookup.late s u w d c bad a (fun z hz => (ok z hz).1)
    (fun z hz => (ok z hz).2)).2
  apply protect a _ (Fintype.card_pos (α := F)) price
  rw [bound]
  exact Nat.mul_le_mul_right _ small

def degreeCap (n : ℕ) := 684*512*n + 576*n*(n+1) + 2^23 - 1

def exactPrice (n j : ℕ) : Prop :=
  ¬ priced order (degreeCap n) 120 j ∧ priced order (degreeCap n) 120 (j+1)

/--
id: F5555
from: [I0744, F5554, E05303]
keywords: [causal triangle, degree cap, work bits, long context]

Minimum sufficient guard widths for this degree bound at five
context lengths, conditional on a single shared late table.
-/
theorem guards :
    exactPrice 1024 21 ∧ exactPrice 4096 25 ∧ exactPrice 8192 27 ∧
    exactPrice 16384 29 ∧ exactPrice 32768 31 := by
  unfold exactPrice priced degreeCap order
  decide

end Akita.GuardedHistogram
