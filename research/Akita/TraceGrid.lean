import Akita.TraceLayout
import Akita.Inner

/-! I0750. Sufficient statistics for two ordered messages on an
unweighted product. The first component can be a narrow integer. -/
namespace Akita.TraceGrid
open Finset TraceLayout LowProjection
noncomputable section
variable {F I : Type*} [Field F]

def p (a : F × F) := a.1*a.2
def curv (a b : F × F) := p (b-a)
def interp (r x y z : F) := x+(y-x)*r+z*r*(r-1)

/--
id: F5574
from: [I0750, F0410]
keywords: [second message, product sumcheck, mixed difference, bilinear interpolation]

The second curvature is the interpolation on the two vertical
differences. This applies even if the first coin is an endpoint.
-/
theorem next (r : F) (a b c d : F × F) :
    wire (line r a b) (line r c d) =
      (interp r (p a) (p b) (curv a b),
       interp r (curv a c) (curv b d) (p (d-c-b+a))) := by
  apply Prod.ext
  · exact samples a.1 b.1 a.2 b.2 r
  · simp only [wire, line, mix, curv, interp, p, Prod.fst_sub, Prod.snd_sub,
      Prod.fst_add, Prod.snd_add]
    ring

/--
id: F5575
from: [I0750, F5574]
keywords: [eight statistics, two messages, mixed difference, ordered challenge]

Three corner products and five difference products suffice. Only
the last two outputs below use r. They need no further table read.
-/
theorem messages (s : Finset I) (r : F) (a b c d : I → F × F) :
    (∑ i ∈ s, (wire (a i) (b i) + wire (c i) (d i))) =
      ((∑ i ∈ s, p (a i)) + ∑ i ∈ s, p (c i),
       (∑ i ∈ s, curv (a i) (b i)) + ∑ i ∈ s, curv (c i) (d i)) ∧
    (∑ i ∈ s, wire (line r (a i) (b i)) (line r (c i) (d i))) =
      (interp r (∑ i ∈ s, p (a i)) (∑ i ∈ s, p (b i)) (∑ i ∈ s, curv (a i) (b i)),
       interp r (∑ i ∈ s, curv (a i) (c i)) (∑ i ∈ s, curv (b i) (d i))
         (∑ i ∈ s, p (d i - c i - b i + a i))) := by
  constructor
  · apply Prod.ext <;> simp [Prod.fst_sum, Prod.snd_sum, wire, p, curv, sum_add_distrib]
  · simp_rw [next]
    apply Prod.ext <;> simp [Prod.fst_sum, Prod.snd_sum, interp, sum_add_distrib,
      sum_sub_distrib, ← sum_mul]

/--
id: F5576
from: [I0750]
keywords: [two ordered draws, mixed term, signed expansion, tensor product]

The signed component can use just three scalar multiples with
the product of the coins formed once per request.
-/
theorem expanded (r s a b c d : F) :
    mix s (mix r a b) (mix r c d) =
      a + r*(b-a) + s*(c-a) + r*s*(d-c-b+a) := by
  unfold mix
  ring

/--
id: F5577
from: [I0750]
keywords: [linear independence, bilinear statistics, known total, nine coordinates]

No nonzero fixed linear relation among the eight statistics and
the supplied Boolean total holds on every possible quartet. This
does not require the number of elements in the field to exceed two.
-/
theorem independent (v w x y z l m n t : F)
    (h : ∀ a b c d : F × F, v*p a + w*p b + x*p c +
      y*curv a b + z*curv c d + l*curv a c + m*curv b d +
      n*p (d-c-b+a) + t*(p a + p b + p c + p d) = 0) :
    v=0 ∧ w=0 ∧ x=0 ∧ y=0 ∧ z=0 ∧ l=0 ∧ m=0 ∧ n=0 ∧ t=0 := by
  unfold curv p at h
  have hn : n = 0 := by simpa using h (1,0) 0 0 (0,1)
  subst n
  have hy : y = 0 := by simpa using h (1,0) (0,1) 0 0
  have hz : z = 0 := by simpa using h 0 0 (1,0) (0,1)
  have hl : l = 0 := by simpa using h (1,0) 0 (0,1) 0
  have hm : m = 0 := by simpa using h 0 (1,0) 0 (0,1)
  subst y z l m
  have ht : t = 0 := by simpa using h 0 0 0 (1,1)
  subst t
  exact ⟨by simpa using h (1,1) 0 0 0, by simpa using h 0 (1,1) 0 0,
    by simpa using h 0 0 (1,1) 0, rfl, rfl, rfl, rfl, rfl, rfl⟩

/--
id: F5578
from: [I0750]
keywords: [signed word, mixed difference, promotion, quartet]

A product of two differences is never formed in a signed short.
The mixed source operand fits in a signed 18-bit register.
-/
theorem mixedBound {a b c d : ℤ}
    (ha : -32768 ≤ a ∧ a < 32768) (hb : -32768 ≤ b ∧ b < 32768)
    (hc : -32768 ≤ c ∧ c < 32768) (hd : -32768 ≤ d ∧ d < 32768) :
    -131070 ≤ d-c-b+a ∧ d-c-b+a ≤ 131070 := by omega

/--
id: F5579
from: [I0750, F0578, F5578]
keywords: [signed accumulator, limb sum, word bound, 32-bit limb]

A partial sum for a single limb in any order fits a signed 64-bit
accumulator. This bound also covers unpaired corners and edges.
-/
theorem short (s : Finset I) (n : s.card ≤ 32) (a w : I → ℤ)
    (ha : ∀ i ∈ s, |a i| ≤ Inner.b-1) (hw : ∀ i ∈ s, |w i| ≤ 131070) :
    |Inner.dot s a w| < 2^54 := by
  unfold Inner.dot
  calc
    _ ≤ ∑ i ∈ s, |a i * w i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (Inner.b-1)*131070 := by
      refine sum_le_sum fun i hi => ?_
      rw [abs_mul]
      exact mul_le_mul (ha i hi) (hw i hi) (abs_nonneg _) (by unfold Inner.b; decide)
    _ < _ := by
      rw [sum_const, nsmul_eq_mul]
      unfold Inner.b
      omega

/--
id: F5580
from: [I0750, F0577, F5579]
keywords: [signed dot, delayed reduction, limb reconstruction, scalar multiplier]

For either extension component, cast the two short sums separately
and reconstruct the field inner product once.
-/
theorem rebuild (s : Finset I) (n : s.card ≤ 32) (a w : I → ℤ)
    (ha : ∀ i ∈ s, 0 ≤ a i ∧ a i < 2^64) (hw : ∀ i ∈ s, |w i| ≤ 131070) :
    let u := Inner.dot s (fun i => a i % Inner.b) w
    let v := Inner.dot s (fun i => a i / Inner.b) w
    |u| < 2^54 ∧ |v| < 2^54 ∧
    (u : F) + (Inner.b : F) * (v : F) = (Inner.dot s a w : F) := by
  have e := fun i h => Inner.interval (a i) (ha i h).1 (ha i h).2
  refine ⟨short s n _ _ (fun i h => (e i h).2.1) hw,
    short s n _ _ (fun i h => (e i h).2.2) hw, ?_⟩
  rw [← Int.cast_mul, ← Int.cast_add]
  apply congrArg (Int.cast : ℤ → F)
  unfold Inner.dot
  rw [mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i h => ?_
  rw [← mul_assoc, ← add_mul, ← (e i h).1]

/--
id: F5581
from: [I0750, F3982]
keywords: [neighbor lane, address, warp, field fold, interleaved components]

Two adjacent threads write a group of four adjacent pairs. Each
reads the same component of its two logical inputs. All four pairs
have separate output slots, recoverable by quotient and parity.
-/
theorem addresses (i k : ℕ) (hk : k < 4) :
    let t := 8*(i/2)+i%2+2*k
    t/8 = i/2 ∧ t%2 = i%2 ∧ t%8/2 = k ∧
    2*t-i%2 = 2*(2*(4*(i/2)+k))+i%2 ∧
    2*t-i%2+2 = 2*(2*(4*(i/2)+k)+1)+i%2 := by
  dsimp
  omega

/--
id: F5582
from: [I0750, F5581]
keywords: [paired lane, endpoint product, curvature, reversed operands]

Each lane sends the two quantities needed by its neighbor.
The component exchange in the second pair of products is harmless.
-/
theorem partners (a b c d : F × F) :
    (a.1*a.2 + c.2*c.1, (b.1-a.1)*(b.2-a.2)+(d.2-c.2)*(d.1-c.1)) =
      wire a b + wire c d := by
  apply Prod.ext <;> simp [wire,mul_comm]

/--
id: F5583
from: [I0750, F3985, F5581]
keywords: [neighbor write, quartet, first half, warp]

After the two folds the even lane stores both first components
and the odd lane both second components. This writes only the two
first-half pairs that the lanes jointly loaded.
-/
theorem coalesced (i : ℕ) :
    let j := 2*i
    let t := j-i%2
    t=4*(i/2)+i%2 ∧ t+2=2*(2*(i/2)+1)+i%2 ∧
      2*(i/2)/32=i/32 ∧ (2*(i/2)+1)/32=i/32 := by
  dsimp
  omega

end
end Akita.TraceGrid
