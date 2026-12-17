import Akita.GateCover
import Akita.RoundTie

/-! I0642. A repeated dictionary of signed Gate inputs, assuming the
registered label table has the stated zero and affine exteriors.
The algebra does not assert that the chosen slot counts always suffice. -/
namespace Akita.Exterior
open Finset

def word (x : ℤ) : Prop := 0 ≤ x ∧ x < 65536
def pair (l h : ℤ) := l+65536*h
def coarse (l h : ℤ) := 513+pair l h
def fine (l h y : ℤ) := 8*coarse l h-4+y
def key (l h y e : ℤ) := 1024*fine l h y+e-512
def digit (y e : ℤ) := 1024*y+e-512
def valid (l h y e : ℤ) : Prop :=
    word l ∧ word h ∧ word y ∧ word e ∧ word (1023-e) ∧
      word (digit y e) ∧ word (8191-digit y e)

/--
id: F4400
from: [I0642, E04607]
keywords: [signed tail, zero plateau, Gate key, distance words]

A negative slot has a fixed zero label even with both maximum words.
-/
theorem negative (l h : ℤ) (a : word l) (b : word h) :
    -(2^33) ≤ -2224129-pair l h ∧ -2224129-pair l h < -2224128 := by
  unfold word at *
  unfold pair
  omega

/--
id: F4401
from: [I0642, F4400]
keywords: [negative address, honest decomposition, unsigned limb]

Every possible true input below the public interval has a negative slot.
-/
theorem left (x : ℤ) (a : -(2^30) ≤ x) (b : x < -2224128) :
    let u := -2224129-x
    word (u%65536) ∧ word (u/65536) ∧ -2224129-pair (u%65536) (u/65536)=x := by
  dsimp only [word,pair]
  omega

/--
id: F4402
from: [I0642, E04607]
keywords: [fixed point, Gate, SiLU, two rounded labels, complementary range]

Both positive labels and the signed bound follow from seven short words.
The address may exceed the original model bound with an unused slot.
-/
theorem positive (l h y e : ℤ) (v : valid l h y e) :
    4198400 ≤ key l h y e ∧ key l h y e < 2^46 ∧
    (key l h y e+4096)/8192=coarse l h ∧ (key l h y e+512)/1024=fine l h y ∧
    y ≤ 8 ∧ key l h y e=8192*coarse l h-4096+digit y e := by
  simp only [key,fine,coarse,pair,valid,word,digit] at *
  omega

/--
id: F4403
from: [I0642, F4402]
keywords: [rounded quotient, tail completeness, positive input, simultaneous rounding]

Both quotient boundaries and all ties are covered. The first legal
address has zero displacement, zero short quotient and residual 512.
-/
theorem right (x : ℤ) (a : 4198400 ≤ x) (b : x ≤ 2^30) :
    let v := (x+4096)/8192
    let w := (x+512)/1024
    let u := v-513
    let y := w-8*v+4
    let e := x+512-1024*w
    valid (u%65536) (u/65536) y e ∧ key (u%65536) (u/65536) y e=x := by
  dsimp only [valid,word,key,fine,coarse,pair,digit]
  omega

/--
id: F4404
from: [I0642, F4402]
keywords: [residual bounds, endpoint necessity, counterexample]

Without the lower test on the coarse residual an extra address with
the same transmitted pair need not be on the claimed rounded branch.
-/
theorem missing :
    let x := key 0 0 0 0
    word (8191-digit 0 0) ∧ ¬ word (digit 0 0) ∧
      (x+4096)/8192 ≠ coarse 0 0 ∧ (x+512)/1024 = fine 0 0 0 := by
  dsimp only [word]
  decide

/--
id: F4405
from: [I0642, F0058, F4402]
keywords: [integer lift, complemented words, Gate, signed discrepancy]

The final three word tests may be read as field expressions on ordinary
words. Each equality lifts independently under the registered modulus.
-/
theorem lift (l h y e a b c : ℤ) (ul : word l) (uh : word h) (uy : word y)
    (ue : word e) (ua : word a) (ub : word b) (uc : word c)
    (ha : (a : ZMod RoundTie.P)=((1023-e : ℤ) : ZMod RoundTie.P))
    (hb : (b : ZMod RoundTie.P)=((digit y e : ℤ) : ZMod RoundTie.P))
    (hc : (c : ZMod RoundTie.P)=((8191-digit y e : ℤ) : ZMod RoundTie.P)) :
    valid l h y e := by
  unfold word at *
  unfold digit at hb hc
  have p := Parity.no_wrap (M:=2^27) (p:=RoundTie.P)
    (a:=a) (b:=1023-e) (by rw [abs_le];omega) (by rw [abs_le];omega) (by decide) ha
  have q := Parity.no_wrap (M:=2^27) (p:=RoundTie.P)
    (a:=b) (b:=1024*y+e-512) (by rw [abs_le];omega) (by rw [abs_le];omega) (by decide) hb
  have r := Parity.no_wrap (M:=2^27) (p:=RoundTie.P)
    (a:=c) (b:=8191-(1024*y+e-512)) (by rw [abs_le];omega) (by rw [abs_le];omega) (by decide) hc
  unfold valid word digit
  omega

/--
id: F4406
from: [I0642, F0058, F4400, F4402]
keywords: [signed key, no wrap, label function, extension embedding]

All true and extended Gate integers embed injectively in the base field.
Apply a deterministic label function after identifying the integer.
-/
theorem injective {A : Type} (f : ℤ → A) (x y : ℤ)
    (a : -(2^33) ≤ x ∧ x < 2^46) (b : -(2^33) ≤ y ∧ y < 2^46)
    (h : (x : ZMod RoundTie.P)=(y : ZMod RoundTie.P)) : x=y ∧ f x=f y := by
  have e := Parity.no_wrap (M:=2^46) (a:=x) (b:=y) (p:=RoundTie.P)
    (by rw [abs_le];omega) (by rw [abs_le];omega) (by decide) h
  exact ⟨e,congrArg f e⟩

/--
id: F4407
from: [I0642, F4400, F4402]
keywords: [registered Gate, nonlinear interval, affine tail, plateau]

Only the two exterior assumptions about the registered function are
needed to obtain the prescribed pair at every admitted private slot.
-/
theorem labels (f : ℤ → ℤ × ℤ)
    (leftSide : ∀ x, x < -2224128 → f x=(0,0))
    (rightSide : ∀ x, 4198400 ≤ x → f x=((x+4096)/8192,(x+512)/1024))
    (l h y e : ℤ) (v : valid l h y e) :
    f (-2224129-pair l h)=(0,0) ∧ f (key l h y e)=(coarse l h,fine l h y) := by
  obtain ⟨a,_,b,c,_⟩ := positive l h y e v
  exact ⟨leftSide _ (negative l h v.1 v.2.1).2, by rw [rightSide _ a,b,c]⟩

/--
id: F4408
from: [I0642, F0949, F4292]
keywords: [repeated keys, fiber weight, sparse dictionary, weighted sum]

Two weighted lists with the same fiber sums give the same linear read.
Neither occurrence nor dictionary requires distinct entries.
-/
theorem grouped {I J F : Type} [Field F] [DecidableEq F] (s : Finset I) (t : Finset J)
    (x w : I → F) (y u : J → F) (d : Finset F)
    (cx : ∀ i ∈ s, x i ∈ d) (cy : ∀ i ∈ t, y i ∈ d)
    (h : ∀ k ∈ d, LateResidues.bins s x w k = LateResidues.bins t y u k) (f : F → F) :
    (∑ i ∈ s, w i*f (x i)) = ∑ i ∈ t, u i*f (y i) := by
  rw [LateResidues.regroup s x w d cx, LateResidues.regroup t y u d cy]
  exact sum_congr rfl fun k hk => by rw [h k hk]

/--
id: F4409
from: [I0642, F4293]
keywords: [support degree, 26 blocks, two poles, multiplicity]

Using every slot in the larger domain still gives a bound below 2^29.
-/
theorem degree (n d : ℕ) (ht : n ≤ 1024) (hd : d ≤ 26*2^18) :
    84*1024*n + 448*(n*(n+1)/2) + d < 2^29 := by
  have h : n * (n+1) ≤ 1024 * 1025 := Nat.mul_le_mul ht (by omega)
  omega

/--
id: F4410
from: [I0642, F4399, E04607]
keywords: [aligned block, residue words, spare plane, signed trace]

The public interval fills the first 25 blocks exactly with the mass
alphabet. The optional block needs at most one extra packed range plane
and one new source plane at full height. The remaining heights in this
set allow four planes of extra signed sources.
-/
theorem capacity (n : ℕ) (h : n=256 ∨ n=512 ∨ n=1024) :
    let m := 1024*n
    let p := if n=1024 then 960 else 1024
    let s := 470+65536*128/m
    131072+2224128+4198400=25*2^18 ∧ 245760+16384=2^18 ∧
    26*8*2^18 ≤ 2^26 ∧ s+4 ≤ 512 ∧
    959*m+2*245760+7*16384 ≤ p*m ∧ 2*245760+4*16384 ≤ (512-s)*m ∧
    (n=1024 → 2*245760+4*16384 ≤ m) := by
  rcases h with rfl|rfl|rfl <;> decide

end Akita.Exterior
