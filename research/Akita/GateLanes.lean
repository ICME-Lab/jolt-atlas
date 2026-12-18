import Akita.TraceGrid
import Akita.FoldCarry

/-! I0751. Split a weighted product between the two components, or
a rational merge between its two cross terms. -/
namespace Akita.GateLanes
open Finset TraceLayout LowProjection FoldCarry
noncomputable section
open scoped Classical
variable {F I : Type*} [Field F]

/--
id: F5584
from: [I0751, F3957, F5582]
keywords: [scalar gate, endpoint exchange, curvature, zero selector]

The left lane receives the right endpoint. The right lane receives
the left difference. The switch at a zero coordinate is exact.
-/
theorem scalar (x w : F) (a b : F × F) :
    (w*(pick x a.1 b.1 * pick x a.2 b.2), w*((b.2-a.2)*(b.1-a.1))) =
    (w*pick x (a.1*a.2) (b.1*b.2), w*(wire a b).2) := by
  by_cases h : x = 0 <;> simp [pick,h,wire,mul_comm]

def shift (t : F) (z : F × F) := (z.1+t*z.2,z.2)
def cross (a b : F × F) := a.1*b.2+a.2*b.1
def target (t : F) (a b : F × F) := cross a b + t*(a.2*b.2)

/--
id: F5585
from: [I0751, F2003]
keywords: [triangular transformation, rational merge, distributed tag, cross terms]

Any additive split of the tag works. Taking one part zero means
just one lane performs a multiply. No denominator is inverted.
-/
theorem split (t u v : F) (h : u+v=t) (a b : F × F) :
    cross (shift u a) (shift v b) = target t a b := by
  rw [← h]
  unfold target cross shift
  ring

/--
id: F5586
from: [I0751, F5585]
keywords: [linear tag, commutation, affine fold, inverse]

A fixed tag can enter immediately after the first fold and be
subtracted immediately before the terminal read.
-/
theorem carry (t r : F) (a b : F × F) :
    line r (shift t a) (shift t b) = shift t (line r a b) ∧
    shift t b - shift t a = shift t (b-a) ∧
    shift (-t) (shift t a) = a := by
  refine ⟨?_,?_,?_⟩ <;> apply Prod.ext <;> simp [line,shift,mix] <;> ring

def lane (x w : F) (a b c d : F) :=
  (w*(pick x a c * pick x b d),w*((c-a)*(d-b)))

/--
id: F5587
from: [I0751, F5584, F5585, F5586]
keywords: [fraction gate, reversed operands, weighted endpoint, curvature, GKR]

At the two endpoints the pairs are (a,b) and (c,d). Shift only
the right child of each pair. One lane owns each cross term.
-/
theorem ratios (x w t : F) (a b c d : F × F) :
    lane x w a.1 b.2 c.1 d.2 +
      lane x w a.2 (shift t b).1 c.2 (shift t d).1 =
      (w*pick x (target t a b) (target t c d),w*target t (c-a) (d-b)) := by
  by_cases h : x = 0 <;> apply Prod.ext <;>
    simp [target,cross,lane,shift,pick,h] <;> ring

/--
id: F5588
from: [I0751, F5513]
keywords: [block stride, equality tile, paired threads, coverage]

In one 256-thread block, 128 pairs cover each iteration. The two
lanes at one site have exactly the same suffix index. The formulas
recover the iteration and pair from every local index.
-/
theorem tile (n k j : ℕ) (hk : k < 2*n) (hj : j < 256) :
    let t := 128*k+j/2
    t < 256*n ∧ t/128 = k ∧ t%128 = j/2 ∧
    2*(t%128)+j%2 = j ∧
    (∀ i < 256*n, i/128 < 2*n ∧
      ∀ b < 2, 2*(i%128)+b < 256 ∧ 128*(i/128)+(2*(i%128)+b)/2 = i) := by
  dsimp
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  intro i hi
  exact ⟨by omega, fun b hb => ⟨by omega, by omega⟩⟩

/--
id: F5589
from: [I0751, F5581]
keywords: [mixed terminal, two sites, parity, component store]

The lanes covering consecutive sites at the first curvature can
each process two components at both sites. They touch disjoint
slots and their stores recover the original logical site.
-/
theorem writes (i j k : ℕ) (hj : j < 2) (hk : k < 2) :
    let s := 4*(i-i%2+j)+i%2+2*k
    s/4 = 2*(i/2)+j ∧ s%2 = i%2 ∧ s%4/2 = k ∧ s/8=i/2 := by
  dsimp
  omega

end
end Akita.GateLanes
