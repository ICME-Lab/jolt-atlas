import Akita.Alphabet

/-! Position-specific read tables at arbitrary prefix depth.
This concerns the input reduction before the Akita batch opening. -/

namespace Akita.Residency
open WordFold Finset

variable {A I K : Type*} [Field A] [Fintype I]

/--
id: F0240
from: [I0096, F0238]
keywords: [digit table, materialization, 24-bit packing]

Each 24-bit block holds two little-endian octal words.
-/
theorem pack (x y : ℕ) (hx : x < 4096) (hy : y < 4096) :
    let u := x%256
    let v := x/256 + 16*(y%16)
    let w := y/16
    u < 256 ∧ v < 256 ∧ w < 256 ∧ u + 256*(v%16) = x ∧ v/16+16*w = y := by
  dsimp
  omega

/--
id: F0241
from: [I0096, F0238]
keywords: [digit table, materialization, challenge extension]

A round with an arbitrary new challenge doubles the table of
position contributions. Only one new product is needed for each old
entry, independently of how many input blocks will read it.
-/
theorem extend (r : A) (table : I → K → A) (l h : I → K) :
    mix r (∑ i, table i (l i)) (∑ i, table i (h i)) =
      (∑ i, (table i (l i) - r * table i (l i))) +
      (∑ i, r * table i (h i)) := by
  rw [sum_sub_distrib,← mul_sum,← mul_sum]
  unfold mix
  ring

/--
id: F0242
from: [I0096, F0241]
keywords: [digit table, materialization, endpoint reconstruction]

Equality of each reconstructed endpoint suffices for the message
at every interpolation point, including nonlinear range terms.
-/
theorem read (r : A) (f : I → A → A) (x y u v : I → A)
    (l : ∀ i, u i = x i) (h : ∀ i, v i = y i) :
    (∑ i, f i (mix r (u i) (v i))) = ∑ i, f i (mix r (x i) (y i)) := by
  simp only [l,h]

/--
id: F0243
from: [I0096, F0234]
keywords: [digit table, materialization, gate translation]

An affine translation to the gate alphabet needs one addition at
the reconstructed endpoint even when all earlier rounds were signed.
-/
theorem translate (r x y c : A) :
    mix r x y + c = mix r (x+c) (y+c) := by
  unfold mix
  ring

/--
id: F0244
from: [I0096, F0239]
keywords: [digit table, materialization, memory traffic]

Compare consecutive materialization depths by counting one write
and two reads of V bytes versus one extra scan. Other costs must
match. The scan may include unserved lookups.
-/
theorem later (other source misses v : ℕ) :
    other + source + misses < other + v + v + v ↔ source + misses < 3*v := by omega

/--
id: F0245
from: [I0096, F0244]
keywords: [digit table, materialization, break-even threshold]

The threshold is expressed per original cell. Scale byte counts
by eight. Each extra scan reads three source bits and 32 lookup bits
per cell. m/d is the fraction of lookup traffic being charged.
-/
theorem threshold (u n d m : ℕ) (hn : 0 < n) :
    (3*d+32*m)*(n*u) < 3*(128*d*n) ↔ (3*d+32*m)*u < 384*d := by
  have t : (3*d+32*m)*(n*u) = ((3*d+32*m)*u)*n := by ring
  have k : 3*(128*d*n) = (384*d)*n := by ring
  rw [t,k,Nat.mul_lt_mul_right hn]

/--
id: F0246
from: [I0096, F0239, F0245]
keywords: [digit table, materialization, element capacity]

Model thresholds, and actual element capacities before and after
delaying the expansion, including the table needed at depth six.
-/
theorem counts :
    let n : ℕ := 4*2^24 + 171*2^18
    n = 111935488 ∧ 3*2^7 = 384 ∧
    35*2^3 < 384 ∧ 384 < 35*2^4 ∧
    7*2^24*3/8 = 42*2^20 ∧
    16*(n/2^7) = 13991936 ∧
    16*4096*2^(6-2) = 2^20 ∧
    16*(n/2^10) = 1748992 := by decide

end Akita.Residency
