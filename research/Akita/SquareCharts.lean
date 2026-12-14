import Akita.SmallGrid
import Akita.WordFold

/-! Small lookup domains survive a challenge, but the polynomial must
be evaluated after interpolation. The square identities do not depend on
the size of an input's domain. -/
namespace Akita.SquareCharts

/--
id: F0486
from: [I0126]
keywords: [range polynomial, centered square, quadratic extension]

Two base products suffice for a square in the quadratic algebra with u squared equal to two.
-/
theorem extensionSquare {R : Type*} [CommRing R] (a b : R) :
    ((a+b)*(a+2*b)-3*(a*b), 2*(a*b)) = (a*a+2*(b*b), a*b+b*a) := by
  congr 1 <;> ring

/--
id: F0487
from: [I0126, F0486]
keywords: [range polynomial, centered square, shift constants]

The constants for shifts by half and a quarter are canonical representatives in the selected base field.
-/
theorem centers :
    let p : ℕ := 18446744073709551557
    2 * 9223372036854775779 = p+1 ∧ 4 * 13835058055282163668 = 3*p+1 ∧
      13835058055282163668 + 5 < p := by decide

section Roots
variable {F : Type*} [Field F]

/--
id: F0488
from: [I0126, F0487]
keywords: [range polynomial, centered square, binary alphabet]

One centered square suffices for a two-value alphabet.
-/
theorem binary (x : F) (h : (2:F) ≠ 0) :
    (x-1/2)^2-1/4 = x*(x-1) := by
  have : (4:F) ≠ 0 := by convert pow_ne_zero 2 h using 1; ring
  field_simp
  ring

/--
id: F0489
from: [I0126, F0487]
keywords: [range polynomial, centered square, four-value alphabet]

Two centered squares suffice for the four-value upper digit and limb alphabets.
-/
theorem quaternary (x : F) (h : (2:F) ≠ 0) :
    ((x-3/2)^2-5/4)^2-1 = x*(x-1)*(x-2)*(x-3) := by
  have : (4:F) ≠ 0 := by convert pow_ne_zero 2 h using 1; ring
  field_simp
  ring

/--
id: F0490
from: [I0126, F0487]
keywords: [range polynomial, centered square, five-way gate]

The five-way chart key test uses two centered squares and one remaining product.
-/
theorem quintary (x : F) (h : (2:F) ≠ 0) :
    (x-2)*(((x-2)^2-5/2)^2-9/4) = x*(x-1)*(x-2)*(x-3)*(x-4) := by
  have : (4:F) ≠ 0 := by convert pow_ne_zero 2 h using 1; ring
  field_simp
  ring

/--
id: F0491
from: [I0126, F0487]
keywords: [range polynomial, centered square, octal alphabet]

The eight-root signed test is three squares followed by a small linear correction.
-/
theorem octal (x : F) (h : (2:F) ≠ 0) :
    let t := (x+1/2)^2
    ((t-21/4)^2-21)^2-64*t = (x+4)*(x+3)*(x+2)*(x+1)*x*(x-1)*(x-2)*(x-3) := by
  have : (4:F) ≠ 0 := by convert pow_ne_zero 2 h using 1; ring
  dsimp only
  field_simp
  ring

/--
id: F0492
from: [I0126, F0491]
keywords: [range polynomial, centered square, product chain]

The former three-product chain represents the same eight roots at arbitrary extension points.
-/
theorem oldChain (x : F) :
    let s := x*(x+1)
    let q := s*(s-12)
    q*(q+4*s+12) = (x+4)*(x+3)*(x+2)*(x+1)*x*(x-1)*(x-2)*(x-3) := by
  dsimp only
  ring
end Roots

def pack (m a b c d : ℕ) : ℕ := a+m*(b+m*(c+m*d))
def unpack (m v : ℕ) : ℕ × ℕ × ℕ × ℕ :=
  (v%m, v/m%m, v/m/m%m, v/m/m/m)

/--
id: F0493
from: [I0126]
keywords: [gate lookup table, interpolation, four-digit address]

Four digits give a collision-free table address for each of the three required alphabets.
-/
theorem addresses (m a b c d : ℕ)
    (h : m = 4 ∨ m = 8 ∨ m = 10) (ha : a<m) (hb : b<m) (hc : c<m) (hd : d<m) :
    pack m a b c d < m^4 ∧ unpack m (pack m a b c d) = (a,b,c,d) := by
  rcases h with rfl|rfl|rfl <;> simp [unpack,pack] <;> omega

/--
id: F0494
from: [I0126, F0493]
keywords: [gate lookup table, interpolation, branch bit]

A five-way key and one branch bit form one reversible decimal digit.
-/
theorem chartDigit (k j : ℕ) (hk : k < 5) (hj : j < 2) :
    k+5*j < 10 ∧ (k+5*j)%5=k ∧ (k+5*j)/5=j := by omega

variable {F : Type*} [Field F] {X : Type*}
def mix (r x y : F) := x+(y-x)*r
def four (r z a b c d : F) := mix z (mix r a b) (mix r c d)

/--
id: F0495
from: [I0126, F0202]
keywords: [gate lookup table, interpolation, centering offset]

The offset of four is restored once after the two interpolations, for arbitrary challenges.
-/
theorem centered (r z a b c d : F) :
    four r z (a-4) (b-4) (c-4) (d-4)+4 = four r z a b c d := by
  unfold four mix
  ring

def lookup (m v : ℕ) (r z : F) (f : ℕ → F) : F :=
  let (a,b,c,d) := unpack m v
  four r z (f a) (f b) (f c) (f d)

/--
id: F0496
from: [I0126, F0493, F0494, F0495]
keywords: [gate lookup table, interpolation, nonlinear chart]

A table of full chart evaluations per ordered word agrees with applying any chart to the two folded columns.
-/
theorem nonlinear (r z : F) (f : F → F → X) (a b c d : ℕ)
    (ha : a<10) (hb : b<10) (hc : c<10) (hd : d<10) :
    let w := pack 10 a b c d
    f (lookup 10 w r z (fun i => ↑(i%5))) (lookup 10 w r z (fun i => ↑(i/5))) =
      f (four r z ↑(a%5) ↑(b%5) ↑(c%5) ↑(d%5))
        (four r z ↑(a/5) ↑(b/5) ↑(c/5) ↑(d/5)) := by
  dsimp only [lookup]
  rw [(addresses 10 a b c d (by decide) ha hb hc hd).2]

/--
id: F0497
from: [I0126, F0496]
keywords: [gate lookup table, interpolation, endpoint counterexample]

Interpolating a nonlinear chart on raw endpoints can change the evaluation.
-/
theorem unsafeInterpolation :
    let u := four (2:ℚ) 0 0 1 0 0
    u*(u-1) ≠ four (2:ℚ) 0 (0*(0-1)) (1*(1-1)) 0 0 := by
  norm_num [four,mix]

/--
id: F0498
from: [I0126, F0496]
keywords: [gate lookup table, interpolation, shared storage]

Fourth-power table sizes permit sharing across all 38 panels. Extending the chart table one round further is expensive.
-/
theorem bytes :
    9 * ((8:ℕ)^4+4^4+5*10^4) * 16 = 7826688 ∧
    9 * (5*(10:ℕ)^8) * 16 = 72000000000 ∧
    38 * 9 * (256:ℕ) * 256 = 22413312 := by decide

end Akita.SquareCharts
