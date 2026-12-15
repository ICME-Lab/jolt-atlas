import Akita.ProductLeaves

/-! I0221. Delay the restored arrays by one more weighted coordinate.
The corners already contain products at the shift for their own tile.
Here the outer multiplication is unshifted, even across multiple panels. -/

namespace Akita.PairedMemory
open Finset LowProjection TreeEndpoints WeightedRound ProductLeaves
variable {F I : Type*} [Field F]

def value (s : Finset I) (w : I → F) (a : I → F × F) :=
  ∑ i ∈ s, w i * ((a i).1 * (a i).2)

def curve (s : Finset I) (w : I → F) (a b : I → F × F) :=
  ∑ i ∈ s, w i * bend (a i) (b i)

def bind (r : F) (a b : I → F × F) (i : I) := line r (a i) (b i)

/--
id: F1509
from: [I0221, F0829]
keywords: [shifted pair, short reconstruction, finite difference]

A sum and a product of two input words determine a checkpoint entry at any shift.
-/
theorem expand (z a b : F) :
    ProductLeaves.prod z (a,b) = z*z - z*(a+b) + a*b := by
  simp only [ProductLeaves.prod]
  ring

/--
id: F1510
from: [I0221, F0829, F1509]
keywords: [pair restoration, affine interpolation, fixed shift]

The first restored pair can use one shifted product and one difference of products.
-/
theorem restorePair (z r : F) (a b : F × F) :
    mix r (ProductLeaves.prod z a) (ProductLeaves.prod z b) =
      ProductLeaves.prod z a + r * ProductLeaves.delta z a b := by
  simp only [mix, ProductLeaves.prod, ProductLeaves.delta]
  ring

/--
id: F1511
from: [I0221, F0734]
keywords: [product tree, streaming sumcheck, known endpoints, checkpoint]

The first curvature can be accumulated without retaining either column. The outputs after one draw are exactly the two elements of the new line.
-/
theorem single (s : Finset I) (w : I → F) (a b : I → F × F) (x r : F) :
    update x (mix x (value s w a) (value s w b)) (value s w b - value s w a)
      (curve s w a b) r = value s w (bind r a b) := by
  rw [show mix x (value s w a) (value s w b) =
    (1-x)*value s w a + x*value s w b by unfold mix; ring]
  exact scalarRound s w (fun i => (a i).1) (fun i => (a i).2)
    (fun i => (b i).1) (fun i => (b i).2) _ _ x r rfl rfl

/--
id: F1512
from: [I0221, F0733, F1511]
keywords: [grid, first message, weighted curvature, two checkpoints]

For two coordinates the known endpoints first average across the second old coordinate.
-/
theorem first (s : Finset I) (w : I → F) (a b c d : I → F × F) (x y r : F) :
    let p := mix y (value s w a) (value s w c)
    let q := mix y (value s w b) (value s w d)
    update x (mix x p q) (q-p) (mix y (curve s w a b) (curve s w c d)) r =
      mix y (value s w (bind r a b)) (value s w (bind r c d)) := by
  dsimp only
  rw [← single s w a b x r, ← single s w c d x r]
  unfold update mix
  ring

/--
id: F1513
from: [I0221, F0834, F1512]
keywords: [second message, grid statistics, arbitrary panels, mixed difference]

Two endpoint differences, four curvatures and one mixed product give the next message. Each tile may come from a different shift.
-/
theorem seven (s : Finset I) (w : I → F) (a b c d : I → F × F) (r : F) :
    value s w (bind r c d) - value s w (bind r a b) =
      quad r (value s w c - value s w a) (value s w d - value s w b)
        (curve s w c d - curve s w a b) ∧
    curve s w (bind r a b) (bind r c d) =
      quad r (curve s w a c) (curve s w b d)
        (∑ i ∈ s, w i * mixed (a i) (b i) (c i) (d i)) := by
  simpa only [value, curve, bind, ProductLeaves.prod, ProductLeaves.delta,
    zero_sub, neg_mul_neg, zero_mul, sub_zero, mul_sub, sum_sub_distrib] using
      ProductLeaves.messages s w a b c d 0 r

/--
id: F1514
from: [I0221, F0835, F1511, F1512, F1513]
keywords: [weighted sumcheck, restored values, two rounds, arbitrary old coordinate]

Even when the second old coordinate vanishes, the delayed expansion gives the ordinary two-fold product sum.
-/
theorem two (s : Finset I) (w : I → F) (a b c d : I → F × F) (x y r t : F) :
    let p := mix y (value s w a) (value s w c)
    let q := mix y (value s w b) (value s w d)
    let k := mix y (curve s w a b) (curve s w c d)
    let g := quad r (value s w c - value s w a) (value s w d - value s w b)
      (curve s w c d - curve s w a b)
    let h := quad r (curve s w a c) (curve s w b d)
      (∑ i ∈ s, w i * mixed (a i) (b i) (c i) (d i))
    update y (update x (mix x p q) (q-p) k r) g h t =
      value s w (bind t (bind r a b) (bind r c d)) := by
  obtain ⟨g,h⟩ := seven s w a b c d r
  dsimp only
  rw [first s w a b c d x y r, ← g, ← h]
  exact single s w _ _ y t

/--
id: F1515
from: [I0221, F0836, F1514]
keywords: [two coordinates, tensor weights, replay, restore pairs]

The two low binds on either restored column use the original little-endian four-corner order.
-/
theorem four (r t a b c d : F) :
    mix t (mix r a b) (mix r c d) =
      (1-r)*(1-t)*a + r*(1-t)*b + (1-r)*t*c + r*t*d := by
  simpa only [zero_sub, neg_neg, mul_neg, ← neg_add, neg_inj] using
    ProductLeaves.restore 0 r t (-a) (-b) (-c) (-d)

/--
id: F1516
from: [I0221, F1514]
keywords: [copy coordinate, aligned tile, sixteen words, panel boundary]

Each complete tile in either copy stays inside its original shift panel.
-/
theorem panel (width i j : ℕ) (lo : j < 16) :
    (16*i+j)/(16*width) = i/width := by
  rw [← Nat.div_div_eq_div_mul, Nat.mul_add_div (by decide : 0 < 16),
    Nat.div_eq_of_lt lo, Nat.add_zero]

/--
id: F1517
from: [I0221, F1511, F1514, O0071]
keywords: [restored vector, allocation overlap, peak memory, residual proof]

For the largest paired residual reduction one more binding halves the live size of each restored vector plus its first out-of-place fold. This count omits every other allocation.
-/
theorem storage :
    let factors : ℕ := 2*2^28
    let old := factors / 4
    let new := 2 * (factors / 16)
    old = 2^27 ∧ new = 2^26 ∧ 16*(old+old/2) = 3221225472 ∧
      16*(new+new/2) = 1610612736 := by decide

end Akita.PairedMemory
