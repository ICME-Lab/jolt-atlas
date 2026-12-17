import Akita.TraceLayout

/-! Separate time and channel factors only across aligned groups. -/
namespace Akita.TraceForms

/--
id: F4000
from: [I0598]
keywords: [range projection, time coefficient, channel sharing, dyadic block]

A channel equality at granularity 128 survives grouping any whole
number of adjacent 128-word bands together, starting at zero.
-/
theorem coarsen {i j : ℕ} (h : i / 128 = j / 128) (k : ℕ) :
    i / (128*k) = j / (128*k) := by
  rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul, h]

/--
id: F4001
from: [I0598, F4000]
keywords: [direction, range word, head projection, alignment]

The four direction words and each even-start projection pair see
only one channel vector inside their own group.
-/
theorem aligned (s b k : ℕ) (j : ℕ) (small : j < 4) :
    (4*s+j) / (128*k) = 4*s / (128*k) ∧
    (228+2*b+1) / (128*k) = (228+2*b) / (128*k) := by
  constructor <;> apply coarsen <;> omega

/--
id: F4002
from: [I0598]
keywords: [rotary embedding, remainder, five words, exception, 128-word band]

Exactly two of the 84 head groups cross an original band. The
second word changes band relative to the last only in group 37.
-/
theorem exceptions (g : ℕ) (small : g < 84) :
    let w := 452+5*g
    (w / 128 ≠ (w+3) / 128 ↔ g = 37 ∨ g = 63) ∧
    ((w+1) / 128 ≠ (w+3) / 128 ↔ g = 37) ∧
    (w+1)/128 = (w+2)/128 ∧ (w+3)/128 = (w+4)/128 := by
  interval_cases g <;> decide

/--
id: F4003
from: [I0598, F4000, F4002]
keywords: [rotary embedding, alignment, two paired remainders, group size]

Both inner pairs can always be joined. Checking the two surviving
band numbers suffices to recover every crossing at coarser widths.
-/
theorem headPairs (g k : ℕ) (small : g < 84) :
    let w := 452+5*g
    (w+1)/(128*k) = (w+2)/(128*k) ∧ (w+3)/(128*k) = (w+4)/(128*k) ∧
    (w/(128*k) ≠ (w+3)/(128*k) → g = 37 ∨ g = 63) ∧
    ((w+1)/(128*k) ≠ (w+3)/(128*k) → g = 37) := by
  have h := exceptions g small
  exact ⟨coarsen h.2.2.1 k, coarsen h.2.2.2 k,
    fun d => h.1.mp (fun e => d (coarsen e k)),
    fun d => h.2.1.mp (fun e => d (coarsen e k))⟩

variable {F : Type*} [CommRing F]

/--
id: F4004
from: [I0598]
keywords: [direction boundary, trace reduction, common coefficient, bilinear form]

The direction, high and low coefficients use two common row factors
and a single channel for all four range weights. The final fixed
read and earlier adjusted row term may be arbitrary.
-/
theorem direction (a b c d x y u v e f m t h l z j p : F) :
    (a*x + (u*y)*h + (m*t)*e + ((m*t)*f)*v + j + p,
     b*x + c*x + (u*y + ((m*t)*f)*z)*l,
     d*x + (u*y + ((m*t)*f)*z)) =
    (a*x + (u*h)*y + (m*(e+f*v))*t + j + p,
     (b+c)*x + (u*y + (m*f*z)*t)*l,
     d*x + (u*y + (m*f*z)*t)) := by
  simp only [Prod.mk.injEq]
  exact ⟨by ring, by ring, by ring⟩

/--
id: F4005
from: [I0598]
keywords: [rotary map, projection, common coefficient, transpose, channel pair]

Both rotated weights share a channel map. The signed sine multiplier
can use either sign and the opposite channel can differ.
-/
theorem rotary (a b d x y z u v gain l r m e c : F) :
    a*x - b*x*d + m*e*c +
      ((l*y*u+l*z*v)*gain + (r*y*u+r*z*v)*gain) =
    (a-b*d)*x + (m*e)*c + ((l+r)*(y*u+z*v))*gain := by
  ring

/--
id: F4006
from: [I0598]
keywords: [rotated head, stride, low word, sparse correction, rank]

Using the last pair's channel for the whole form requires only a
channel difference correction on each mismatched term.
-/
theorem shifted (a b c l r u v x y z tail : F) :
    (a*x - (l*z+r*z)*u + tail, b*y+c*y - (l*z+r*z)*v) =
    ((a-(l+r)*u)*z + a*(x-z) + tail, (b+c-(l+r)*v)*z + (b+c)*(y-z)) := by
  simp only [Prod.mk.injEq]
  exact ⟨by ring, by ring⟩

/--
id: F4007
from: [I0598]
keywords: [two value heads, common multiplier, time projection]

A shared multiplier on the sum of the two value reads can be
included once per time row in each of the two read coefficients.
-/
theorem paired (a b x y w : F) :
    (a*x+b*y)*w = (a*w)*x+(b*w)*y := by ring

end Akita.TraceForms
