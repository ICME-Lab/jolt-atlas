import Akita.JoinedColumn
import Akita.Exterior

/-! I0643. The late histogram at the new point is determined by the
signed limb openings. The claims below condition on that binding. -/
namespace Akita.HistogramColumn
open Finset
noncomputable section
variable {F I J : Type} [Field F]

/--
id: F4411
from: [I0643, F4391, E04613]
keywords: [histogram endpoint, mixed rational read, scalar projection]

The only use of the second endpoint is against the first. Send neither
when the first is already determined by the authenticated limbs.
-/
theorem eliminate (s : Finset I) (a l r : I → F) (g η θ k : F) :
    (∑ i ∈ s, a i*(l i+η*r i))=g+η*(θ*k) ↔
    (∑ i ∈ s, a i*l i)-g=η*(θ*k-∑ i ∈ s, a i*r i) := by
  have h : (∑ i ∈ s, a i*(l i+η*r i)) =
      (∑ i ∈ s, a i*l i)+η*(∑ i ∈ s, a i*r i) := by
    rw [mul_sum,← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [h]
  constructor <;> intro e <;> linear_combination e

def unit [DecidableEq F] (θ : F) := if θ=0 then 1 else θ
def live [DecidableEq F] (θ : F) : F := if θ=0 then 0 else 1

/--
id: F4412
from: [I0643, F4411, E04612]
keywords: [zero coordinate, weight normalization, Boolean selector]

The same scale normalizes every site. No branch divides by zero.
-/
theorem scale [DecidableEq F] (θ : F) :
    unit θ ≠ 0 ∧ unit θ*live θ=θ := by
  by_cases h : θ=0 <;> simp [unit,live,h]

/--
id: F4413
from: [I0643, F4411, F4412, F4295]
keywords: [negative histogram weights, equality point, occurrence tree, normalized probe]

One shared inverse applies only to the dictionary. No tag vector or
separate root is needed. A vanished corner leaves every key in place.
-/
theorem normalize [DecidableEq F] (s : Finset I) (a r : I → F) (θ k : F) :
    unit θ * (live θ*k + ∑ i ∈ s, (-(a i)/unit θ)*r i) =
      θ*k - ∑ i ∈ s, a i*r i := by
  rw [mul_add,← mul_assoc,(scale θ).2,mul_sum,sub_eq_add_neg,← sum_neg_distrib]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  have h := (scale θ).1
  field_simp

/--
id: F4414
from: [I0643, F4391, F4411, F4413]
keywords: [quadratic reduction, combined terminal, histogram, all-ones index]

The joined scalar equality is equivalent to the ordinary terminal
against both true operands at the very same point and messages.
-/
theorem terminal [DecidableEq F] (xs : List (F × F × F))
    (s : Finset I) (a l r : I → F) (v η k : F) :
    let x := xs.map Prod.fst
    let θ := QuotientReads.weight x (2^x.length-1)
    let fold := fun z => xs.foldl (fun g e => DeferredUpdates.nextClaim g e.2.1 e.2.2 e.1) z
    (∑ i ∈ s, a i*(l i+η*r i))=fold (v+η*k) ↔
    (∑ i ∈ s, a i*l i)-fold v=η*(unit θ*(live θ*k +
      ∑ i ∈ s, (-(a i)/unit θ)*r i)) := by
  dsimp only
  rw [JoinedColumn.owed,normalize,eliminate]

/--
id: F4415
from: [I0643, F4389, F4414]
keywords: [late scalar, linear residual, private label, independent projection]

After fixing all roots, mix the whole terminal with the earlier trace.
One bad fixed residual or one bad terminal leaves at most one scalar.
-/
theorem mix (old g v tag label η u root x y : F)
    (bad : old ≠ 0 ∨ v+tag*label-g ≠ η*(u*root))
    (p : old+x*(v-g-η*(u*root)) = -x*tag*label)
    (q : old+y*(v-g-η*(u*root)) = -y*tag*label) : x=y := by
  apply MatrixTerminal.late old (v+tag*label-g-η*(u*root)) x y
  · exact bad.imp_right sub_ne_zero.mpr
  · linear_combination p
  · linear_combination q

/--
id: F4416
from: [I0643, F4415]
keywords: [independent challenge, cancellation, challenge order]

A fixed nonzero prior error can be cancelled for any known nonzero
mixing scalar if the new residual is unconstrained until after it.
-/
theorem order (r x : F) (h : x ≠ 0) : ∃ c, r+x*c=0 := by
  exact ⟨-r/x,by field_simp; ring⟩

/--
id: F4417
from: [I0643, F4397, F4413]
keywords: [site weight, factored read, low equality, joint points]

The terminal weight of the additional complete blocks uses one shared
cross product of the two low equality vectors.
-/
theorem dot (s : Finset I) (v : Finset J) (h a : I → F) (b r : J → F) (u : F) :
    (∑ i ∈ s, ∑ j ∈ v, (h i*b j)*((-(a i)/u)*r j)) =
      (-(∑ i ∈ s, h i*a i)/u)*(∑ j ∈ v, b j*r j) := by
  rw [JoinedColumn.weights,← sum_neg_distrib,sum_div]
  congr 1
  exact sum_congr rfl fun _ _ => by ring

/--
id: F4418
from: [I0643, I0642, F4402, F4415]
keywords: [positive label, affine reconstruction, pair of quotients, signed trace]

The positive pair contributes just three traces with fixed constants
when all words are centered by 32768.
-/
theorem label (l h y z : F) :
    let v := 513+(l+32768)+65536*(h+32768)
    let w := 8*v-4+(y+32768)
    v+z*w = (1+8*z)*(513+32768+65536*32768)+z*(32768-4) +
      (1+8*z)*l+(1+8*z)*65536*h+z*y := by
  dsimp only
  ring

/--
id: F4419
from: [I0643, F4402, F4418]
keywords: [Gate key, affine reconstruction, centered digit, implicit constant]

A different point reads the positive key for the terminal. Include its
own low residual, even though the label does not need it.
-/
theorem key (l h y e : F) :
    let v := 513+(l+32768)+65536*(h+32768)
    let w := 8*v-4+(y+32768)
    1024*w+(e+32768)-512 =
      8192*(513+32768+65536*32768)+1024*(32768-4)+32768-512 +
      8192*l+8192*65536*h+1024*y+e := by
  dsimp only
  ring

/--
id: F4420
from: [I0643, F4410, F4411]
keywords: [application bytes, signed limb openings, trace width, histogram]

With one more histogram block and one, two or three extra source planes
the application suffix alone still shrinks before any prefix saving.
-/
theorem size (p : ℕ) (h : p=1 ∨ p=2 ∨ p=3) :
    25*(8+2)*16 - (26*8+p)*16 = (42-p)*16 ∧
    624 ≤ (42-p)*16 ∧ (42-p)*16 ≤ 656 := by omega

end
end Akita.HistogramColumn
