import Akita.WeightedRound
import Akita.EnergyWindow

/-! I0164. Two bottom rounds of a product tree over z minus 16-bit words.
The pair order is 00, 10, 01, 11. The first coordinate binds first. -/
namespace Akita.ProductLeaves

open Finset LowProjection TreeEndpoints WeightedRound
variable {F I : Type*} [Field F]

def prod (z : F) (a : F × F) := (z-a.1)*(z-a.2)
def bend (a b : F × F) := (b.1-a.1)*(b.2-a.2)
def mixed (a b c d : F × F) :=
  ((d.1-c.1)-(b.1-a.1))*((d.2-c.2)-(b.2-a.2))
def delta (z : F) (a b : F × F) :=
  (b.1*b.2-a.1*a.2) - z*((b.1+b.2)-(a.1+a.2))

/--
id: F0829
from: [I0164, F0726]
keywords: [common shift, product difference, two moments]

Two integer sums determine a complete difference of shifted products.
-/
theorem cancel (s : Finset I) (w : I → F) (a b : I → F × F) (z : F) :
    (∑ i ∈ s, w i * (prod z (b i) - prod z (a i))) =
    (∑ i ∈ s, w i * ((b i).1*(b i).2-(a i).1*(a i).2)) -
      z * ∑ i ∈ s, w i * (((b i).1+(b i).2)-((a i).1+(a i).2)) := by
  rw [mul_sum, ← sum_sub_distrib]
  refine sum_congr rfl fun _ _ => ?_
  unfold prod
  ring

/--
id: F0830
from: [I0164, F0722, F0726]
keywords: [range tree, quadratic interpolation, shift invariant]

A product of two small differences gives the curvature even after adding a common pole.
-/
theorem shifted (z r : F) (a b : F × F) :
    prod z (line r a b) = quad r (prod z a) (prod z b) (bend a b) := by
  simp only [prod, line, mix, quad, bend]
  ring

/--
id: F0831
from: [I0164, F0733, F0734, F0830]
keywords: [weighted sumcheck, endpoint reuse, curvature]

With both parent endpoints known, only the two small curvatures are needed to update the first claim.
-/
theorem start (z x y r : F) (a b c d : F × F) :
    let u := mix y (prod z a) (prod z c)
    let v := mix y (prod z b) (prod z d)
    update x ((1-x)*u+x*v) (v-u) (mix y (bend a b) (bend c d)) r =
      mix y (prod z (line r a b)) (prod z (line r c d)) := by
  dsimp only
  rw [carry, shifted, shifted]
  unfold mix quad
  ring

/--
id: F0832
from: [I0164, F0829, F0830]
keywords: [sumcheck, second round, endpoint difference]

At the next coordinate the endpoint difference is a quadratic with the difference of the two curvatures as its leading term.
-/
theorem slope (z r : F) (a b c d : F × F) :
    prod z (line r c d) - prod z (line r a b) =
    quad r (delta z a c) (delta z b d) (bend c d - bend a b) := by
  rw [shifted, shifted]
  unfold prod delta quad
  ring

/--
id: F0833
from: [I0164, F0726]
keywords: [mixed differences, leading coefficient, product grid]

The new leading term needs the two column curvatures and the product of mixed differences.
-/
theorem leading (r : F) (a b c d : F × F) :
    bend (line r a b) (line r c d) = quad r (bend a c) (bend b d) (mixed a b c d) := by
  simp only [bend, line, mix, quad, mixed]
  ring

/--
id: F0834
from: [I0164, F0720, F0832, F0833]
keywords: [round batching, eq polynomial, range product, signed moments]

Both second-round messages are computed from the same weighted moments without rereading a bound table.
-/
theorem messages (s : Finset I) (w : I → F) (a b c d : I → F × F) (z r : F) :
    (∑ i ∈ s, w i * (prod z (line r (c i) (d i)) - prod z (line r (a i) (b i)))) =
      quad r (∑ i ∈ s, w i * delta z (a i) (c i)) (∑ i ∈ s, w i * delta z (b i) (d i))
        ((∑ i ∈ s, w i * bend (c i) (d i)) - ∑ i ∈ s, w i * bend (a i) (b i)) ∧
    (∑ i ∈ s, w i * bend (line r (a i) (b i)) (line r (c i) (d i))) =
      quad r (∑ i ∈ s, w i * bend (a i) (c i)) (∑ i ∈ s, w i * bend (b i) (d i))
        (∑ i ∈ s, w i * mixed (a i) (b i) (c i) (d i)) := by
  constructor
  · simp_rw [slope]
    rw [accumulate]
    simp_rw [mul_sub, sum_sub_distrib]
  · simp_rw [leading]
    rw [accumulate]

/--
id: F0835
from: [I0164, F0830, F0831, F0832, F0833]
keywords: [weighted round, Boolean challenges, grand product, completeness]

The two original weighted updates land at the product of the restored factors for every challenge, including zero and one.
-/
theorem finish (z x y r t : F) (a b c d : F × F) :
    let u := mix y (prod z a) (prod z c)
    let v := mix y (prod z b) (prod z d)
    let p := update x ((1-x)*u+x*v) (v-u) (mix y (bend a b) (bend c d)) r
    update y p (quad r (delta z a c) (delta z b d) (bend c d - bend a b))
      (quad r (bend a c) (bend b d) (mixed a b c d)) t =
    prod z (line t (line r a b) (line r c d)) := by
  have h := start z x y r a b c d
  dsimp only at h ⊢
  rw [h, ← slope, ← leading, shifted z t]
  unfold mix update quad
  ring

/--
id: F0836
from: [I0164, F0406]
keywords: [multilinear extension, split-eq, 16-bit weights, common shift]

The shifted factor can be restored by one weighted four-word read and a single subtraction.
-/
theorem restore (z r t a b c d : F) :
    mix t (mix r (z-a) (z-b)) (mix r (z-c) (z-d)) =
      z - ((1-r)*(1-t)*a + r*(1-t)*b + (1-r)*t*c + r*t*d) := by
  unfold mix
  ring

/--
id: F0837
from: [I0164, F0727, F0829]
keywords: [signed bounds, short integers, sum of words]

The linear and quadratic pieces needed by one shifted difference fit in signed 64-bit arithmetic.
-/
theorem small (a b c d : ℤ) (ha : 0 ≤ a ∧ a < 65536) (hb : 0 ≤ b ∧ b < 65536)
    (hc : 0 ≤ c ∧ c < 65536) (hd : 0 ≤ d ∧ d < 65536) :
    |a+b-(c+d)| ≤ 131070 ∧ |a*b-c*d| ≤ 4294836225 ∧ |(a-c)*(b-d)| < 2^34 := by
  have bound : ∀ u v : ℤ, 0 ≤ u ∧ u < 65536 → 0 ≤ v ∧ v < 65536 → 0 ≤ u*v ∧ u*v ≤ 4294836225 := by
    intro u v hu hv
    exact ⟨mul_nonneg hu.1 hv.1, mul_le_mul (show u ≤ 65535 by omega) (show v ≤ 65535 by omega) hv.1 (by decide)⟩
  have := bound a b ha hb
  have := bound c d hc hd
  have := TreeEndpoints.word a b c d ha hb hc hd
  rw [abs_le, abs_le]
  omega

/--
id: F0838
from: [I0164, F0833, F0837]
keywords: [mixed differences, signed product, integer bound]

The mixed term may exceed a 32-bit word but always stays below 2 to the 34th power.
-/
theorem mixedBound (a b : ℤ) (ha : |a| ≤ 131070) (hb : |b| ≤ 131070) :
    |a*b| < 2^34 := by
  rw [abs_mul]
  exact lt_of_le_of_lt (mul_le_mul ha hb (abs_nonneg _) (by decide)) (by decide)

/--
id: F0839
from: [I0164, F0723, F0817, F0838]
keywords: [split-eq, delayed reduction, signed accumulator]

Each signed coordinate of a split equality sum fits the existing wide reduction.
-/
theorem chunk (s : Finset I) (w a : I → ℤ) (n : s.card ≤ 256)
    (hw : ∀ i ∈ s, |w i| < 2^64) (ha : ∀ i ∈ s, |a i| < 2^34) :
    |∑ i ∈ s, w i * a i| < 2^127 :=
  EnergyWindow.lane s w a (by omega) hw fun i hi => lt_trans (ha i hi) (by decide)

/--
id: F0840
from: [I0164, F0763, F0820]
keywords: [range tree, logical memory traffic, Qwen3-0.6B, product leaves]

At full height the first stored bottom fold disappears across all scalar range trees. The parent tree is separate.
-/
theorem counts :
    let n : ℕ := 57*4*1024*1024 + 28*(200*128*1024 + 8*1024*1024) + 4*2*256*1024
    n = 1210056704 ∧ n/8*9 = 1361313792 ∧ n/2*16 = 9680453632 ∧ n/4*16 = 4840226816 := by decide

end Akita.ProductLeaves
