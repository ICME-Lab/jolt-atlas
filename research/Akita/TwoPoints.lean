import Akita.ShiftWork
import Akita.DirectEdges

/-! I0216. Independent tests with shared witnesses. Only the initial
comparison has squared loss. The last bilinear layer admits a public
correction, provided the differences between copies are public. -/
namespace Akita.TwoPoints
open Finset Suffix
noncomputable section
variable {A I F : Type*} [Field F] {d q : ℕ}

/--
id: F1468
from: [I0216, F1334]
keywords: [parallel repetition, common witness, conditional soundness]

The two trials may have arbitrary later messages. Acceptance still forces both coordinates into the fixed exceptional set.
-/
theorem twice [Fintype A] (s : Finset A) (bad : bound q d s) (a : Finset (A × A))
    (fixed : ∀ x ∈ a, x.1 ∈ s ∧ x.2 ∈ s) :
    bound (q*q) (d*d) a := by
  have h : a ⊆ s ×ˢ s := fun x hx => mem_product.mpr (fixed x hx)
  exact (Nat.mul_le_mul_right _ (card_le_card h)).trans (ShiftWork.independent s bad)

/--
id: F1469
from: [I0216, F1468]
keywords: [degree bound, independent copies, finite experiment]

A single unguarded unit suffices for a pair when the square of its one-trial loss does not exceed the field order.
-/
theorem unit [Fintype A] (s : Finset A) (bad : bound q d s) (a : Finset (A × A))
    (fixed : ∀ x ∈ a, x.1 ∈ s ∧ x.2 ∈ s) (hq : 0 < q) (small : d*d ≤ q) :
    bound q 1 a := by
  unfold bound
  apply Nat.le_of_mul_le_mul_left _ hq
  rw [one_mul]
  calc
    _ = a.card * (q*q) := by ring
    _ ≤ d*d * Fintype.card (A × A) := twice s bad a fixed
    _ ≤ _ := Nat.mul_le_mul_right _ small

/--
id: F1470
from: [I0216]
keywords: [Q10, comparison loss, independent points]

Bounds for the original two largest comparison losses only.
-/
theorem original :
    let q : ℕ := (2^64-59)^2
    let a := 254803968
    let b := 234946560
    a*a ≤ q ∧ b*b ≤ q ∧ a*a * 2^200 ≤ q*q ∧ b*b * 2^200 ≤ q*q := by decide

def line (t a b : F) := a+t*(b-a)
def corr (t u v : F) := t*(1-t)*u*v

/--
id: F1471
from: [I0216]
keywords: [bilinear gate, secant, correction]

The difference of a secant of products and the product of secants.
-/
theorem bilinear (t a b u v : F) :
    line t (a*b) ((a+u)*(b+v)) = (a+t*u)*(b+t*v) + corr t u v := by
  unfold line corr
  ring

/--
id: F1472
from: [I0216]
keywords: [grand product, copy bit, shifted leaf]

At the last scalar level the witness is independent of the copy bit.
-/
theorem scalar (t a b z w : F) :
    line t ((z-a)*(z-b)) ((w-a)*(w-b)) - corr t (w-z) (w-z) =
      (line t z w-a)*(line t z w-b) := by
  unfold corr line
  ring

/--
id: F1473
from: [I0216]
keywords: [affine offset, shared leaf, terminal read]

A common key or weight with two offsets becomes one read.
-/
theorem common (t a b x : F) :
    line t (a-x) (b-x) = line t a b-x ∧ line t (x+a) (x+b) = x+line t a b := by
  unfold line
  constructor <;> ring

/--
id: F1474
from: [I0216, F1472]
keywords: [multilinear weights, public correction, group shifts]

Apply the correction before combining different shifts or masks.
-/
theorem scalarProjection (s : Finset I) (r a b z w : I → F) (t : F) :
    (∑ i ∈ s, r i * line t ((z i-a i)*(z i-b i)) ((w i-a i)*(w i-b i))) -
      (∑ i ∈ s, r i * corr t (w i-z i) (w i-z i)) =
    ∑ i ∈ s, r i * ((line t (z i) (w i)-a i)*(line t (z i) (w i)-b i)) := by
  rw [← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by rw [← mul_sub, scalar]

/--
id: F1475
from: [I0216]
keywords: [endpoint correction, first round, weighted product]

The projection is affine. Correcting both endpoints recovers the current value and its difference even when the first coordinate is zero.
-/
theorem siblings (x a b u v : F) :
    line x a b - line x u v = line x (a-u) (b-v) ∧
    (b-a)-(v-u) = (b-v)-(a-u) := by
  unfold line
  constructor <;> ring

/--
id: F1476
from: [I0216]
keywords: [equal translation, terminal discrepancy]

Preserving the shifted first pair also preserves a false discrepancy.
-/
theorem preserves (p r e : F) : p-e = r-e ↔ p=r := sub_left_inj

/--
id: F1477
from: [I0216]
keywords: [multilinear extension, commuting folds]

One common copy coordinate is used on both sides of a product gate.
-/
theorem regroup (t r a b c d : F) :
    line r (line t a b) (line t c d) = line t (line r a c) (line r b d) := by
  unfold line
  ring

/--
id: F1478
from: [I0216, F1477]
keywords: [axis order, multilinear interpolation]

Swapping axes after a fresh draw reorders the equality weights, with no assumption that either coordinate avoids zero or one.
-/
theorem transpose (r t a b c d : F) :
    line r (line t a b) (line t c d) =
      (1-t)*((1-r)*a+r*c) + t*((1-r)*b+r*d) := by
  rw [regroup]
  unfold line
  ring

/--
id: F1479
from: [I0216, F1471]
keywords: [fraction tree, bilinear gate, group slope]

A fraction merge has two cross products and one denominator product.
-/
theorem fraction (t n m a b u v h k : F) :
    line t (n*b+m*a) ((n+u)*(b+k)+(m+v)*(a+h)) -
      (corr t u k + corr t v h) = (n+t*u)*(b+t*k)+(m+t*v)*(a+t*h) ∧
    line t (a*b) ((a+h)*(b+k)) - corr t h k = (a+t*h)*(b+t*k) := by
  have add (x y z w : F) : line t (x+y) (z+w) = line t x z + line t y w := by
    unfold line
    ring
  rw [add, bilinear, bilinear, bilinear]
  constructor <;> ring

/--
id: F1480
from: [I0216, F1479]
keywords: [fraction tree, public correction, weighted sumcheck]

Projecting two independently offset numerator and denominator reads is compatible with every fixed scalar projection of the merged pair.
-/
theorem fractionProjection (s : Finset I) (r n m a b u v h k : I → F) (t z : F) :
    (∑ i ∈ s, r i *
      (line t (n i*b i+m i*a i) ((n i+u i)*(b i+k i)+(m i+v i)*(a i+h i)) +
        z*line t (a i*b i) ((a i+h i)*(b i+k i)))) -
    (∑ i ∈ s, r i * (corr t (u i) (k i) + corr t (v i) (h i) + z*corr t (h i) (k i))) =
    ∑ i ∈ s, r i * ((n i+t*u i)*(b i+t*k i)+(m i+t*v i)*(a i+t*h i) +
      z*((a i+t*h i)*(b i+t*k i))) := by
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  obtain ⟨hn,hd⟩ := fraction t (n i) (m i) (a i) (b i) (u i) (v i) (h i) (k i)
  rw [← mul_sub, ← hn, ← hd]
  ring

/--
id: F1481
from: [I0216]
keywords: [coefficient mixing, squared shift, interpolation]

A projected square cannot in general be obtained by squaring a projection.
-/
theorem distinct (x y r : F) :
    line r (x*x) (y*y) - line r x y * line r x y = corr r (y-x) (y-x) := by
  unfold line corr
  ring

/--
id: F1482
from: [I0216]
keywords: [count planes, quadratic rounds, additional projection]

The full count-forest change has one more root bit and fifteen extra quadratic rounds. The last, largest level keeps its old depth.
-/
theorem countCost (k : ℕ) :
    (∑ i ∈ range 15, (k+1+i)) + (k+15) =
      (∑ i ∈ range 16, (k+i)) + 15 ∧
    (k+1) + 2*((∑ i ∈ range 15, (k+1+i)) + (k+15)) =
      k + 2*(∑ i ∈ range 16, (k+i)) + 31 ∧
    16*((2:ℕ)^9 + 2*15) = 8672 := by
  have h : (∑ i ∈ range 15, (k+1+i)) = (∑ i ∈ range 15, (k+i)) + 15 := by
    simp_rw [show ∀ i : ℕ, k+1+i = k+i+1 from fun i => by omega]
    simp [sum_add_distrib]
  rw [h, sum_range_succ (fun i => k+i) 15]
  omega

end
end Akita.TwoPoints
