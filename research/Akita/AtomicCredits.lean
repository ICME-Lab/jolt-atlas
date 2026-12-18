import Akita.WordHistogram
import Akita.Inner

/-! I0757. Model each atomic stream in its own linearization order.
The read is after completion of *all* words, including delayed credits.
All bounds allow concentrating the entire request at one destination. -/
namespace Akita.AtomicCredits
open Finset
variable {ι F : Type*} [Field F]

private abbrev R : ℕ := 18446744073709551616
private abbrev M : ℕ := 4294967296

structure State where
  word : ℕ
  cross : ℕ
  wraps : ℕ

def exact (p : State) (x y : ℕ) : Prop :=
  p.word < R ∧ p.word % M + M * p.cross = x ∧
    p.word / M + M * p.wraps = y + p.cross

def step (p : State) (u : ℕ × ℕ) : State :=
  let d := u.1 + M*u.2
  let w := (p.word+d) % R
  ⟨w, p.cross + (if (p.word % M + u.1) % M < p.word % M then 1 else 0),
   p.wraps + (if w < p.word then 1 else 0)⟩

/--
id: F5616
from: [I0757, F3993, F3994]
keywords: [atomic return, wrap flag, uint64, cross carry, weighted histogram]

The old word identifies the two overflow credits, including a
simultaneous wrap. Either input digit can be a full unsigned half.
-/
theorem advance (p : State) (x y a b : ℕ) (v : exact p x y)
    (ha : a < M) (hb : b < M) :
    exact (step p (a,b)) (x+a) (y+b) := by
  unfold exact at *
  simp only [step]
  simp only [M, R] at *
  split_ifs <;> omega

/--
id: F5617
from: [I0757, F5616, F3995]
keywords: [atomic order, packed updates, delayed credits, list fold]

The counted overflows of one stream recover its marginal sums
regardless of the order in which updates reached that word.
-/
theorem stream (us : List (ℕ × ℕ)) (p : State) (x y : ℕ) (v : exact p x y)
    (valid : ∀ u ∈ us, u.1 < M ∧ u.2 < M) :
    exact (us.foldl step p) (x + (us.map Prod.fst).sum) (y + (us.map Prod.snd).sum) := by
  induction us generalizing p x y with
  | nil => simpa using v
  | cons u us ih =>
    rw [List.forall_mem_cons] at valid
    simpa only [List.foldl_cons, List.map_cons, List.sum_cons, add_assoc] using
      ih _ _ _ (advance p x y u.1 u.2 v valid.1.1 valid.1.2) valid.2

/--
id: F5618
from: [I0757, F5617]
keywords: [whole word, unsigned sum, carry count, hot bin]

Discard the low-half flags for whole-word additions. The global
wrap count and residue suffice. This is also the low-48 stream.
-/
theorem whole (p : State) (x y : ℕ) (v : exact p x y) :
    p.word + R*p.wraps = x + M*y := by
  unfold exact at v
  simp only [M, R] at *
  omega

/--
id: F5619
from: [I0757, F5618, F3918]
keywords: [atomic credits, upper bound, packed carry counts, worst-case fan-in]

For at most 2^30 sites, a 32-bit field is enough per full component.
A 16-bit field suffices per low-48 stream. These limits also hold
for a prefix of returned credits because all increments are nonnegative.
-/
theorem lowBound (n lo credits total : ℕ) (hn : n ≤ 1073741824)
    (e : lo + R*credits = total) (h : total ≤ n*(R-1)) :
    credits < M ∧ (total ≤ n*281474976710655 → credits < 65536) := by
  simp only [M, R] at *
  omega

/--
id: F5620
from: [I0757, F5617, F3996]
keywords: [packed high limbs, uint16, unsigned subtraction, hot bin]

The two remaining 16-bit fields suffice even including cross carries.
The subtraction during unpacking cannot underflow.
-/
theorem unpack (p : State) (x y n : ℕ) (v : exact p x y)
    (hn : n ≤ 1073741824) (hx : x ≤ n*65535) (hy : y ≤ n*65535) :
    p.cross < 65536 ∧ p.wraps < 65536 ∧
    p.word % M + M*p.cross = x ∧
    p.cross ≤ p.word / M + M*p.wraps ∧ p.word / M + M*p.wraps < R ∧
    p.word / M + M*p.wraps - p.cross = y := by
  unfold exact at v
  simp only [M, R] at *
  omega

/--
id: F5621
from: [I0757, F5619, F5620]
keywords: [packed credits, four counters, base representation, exact decoding]

Four 16-bit counts share a single atomic accumulator without
interference. This covers all prefixes bounded by the completed counts.
-/
theorem four (a b c d : ℕ) (ha : a < 65536) (hb : b < 65536)
    (hc : c < 65536) (hd : d < 65536) :
    let q := a + 65536*b + M*c + 281474976710656*d
    q < R ∧ q % 65536 = a ∧ q / 65536 % 65536 = b ∧
      q / M % 65536 = c ∧ q / 281474976710656 = d := by
  dsimp
  simp only [M, R] at *
  omega

/--
id: F5622
from: [I0757, F5618, F5619, F5620]
keywords: [uint128, 48-bit limb, delayed reduction, binary shift]

Recover a complete wide sum from separate atomic streams. Only
the totals occur, so their linearization orders can be independent.
-/
theorem rebuild (lo credits lowTotal hi : ℕ) (e : lo + R*credits = lowTotal)
    (bound : lo < R) (limit : credits < 65536) (high : hi ≤ 1073741824*65535) :
    let word := (lo + 281474976710656*(hi % 65536)) % R
    let top := hi / 65536 + credits + if word < lo then 1 else 0
    word + R*top = lowTotal + 281474976710656*hi ∧ top < R := by
  dsimp
  simp only [R] at *
  split_ifs <;> omega

/--
id: F5623
from: [I0757, F5579, F5580]
keywords: [centered limb, 32-bit dot, signed weights, bias correction, delayed reduction]

A lane sees at most eighty ordinary signed 16-bit weights. All
centered partial dots, the shared bias and the restored dot fit in
signed 64 bits. Apply the bound separately to each unsigned half.
-/
theorem centered (s : Finset ι) (cap : s.card ≤ 80) (x w : ι → ℤ)
    (hx : ∀ i ∈ s, 0 ≤ x i ∧ x i < 4294967296)
    (hw : ∀ i ∈ s, |w i| ≤ 32768) :
    let a := Inner.dot s (fun i => x i - 2147483648) w
    let b := 2147483648 * ∑ i ∈ s, w i
    |a| < 2^53 ∧ |b| < 2^53 ∧ |a+b| < 2^54 ∧ a + b = Inner.dot s x w := by
  have small (f : ι → ℤ) (h : ∀ i ∈ s, |f i| ≤ 2147483648) :
      |Inner.dot s f w| < 2^53 := by
    unfold Inner.dot
    calc
      _ ≤ ∑ i ∈ s, |f i * w i| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i ∈ s, (2147483648:ℤ)*32768 := by
        refine sum_le_sum fun i hi => ?_
        rw [abs_mul]
        exact mul_le_mul (h i hi) (hw i hi) (abs_nonneg _) (by decide)
      _ < _ := by rw [sum_const, nsmul_eq_mul]; omega
  have a := small (fun i => x i - 2147483648) (fun i hi => by
    apply abs_le.mpr
    dsimp
    have := hx i hi
    omega)
  have b := small (fun _ => 2147483648) (fun _ _ => by simp)
  simp only [Inner.dot, ← mul_sum] at b
  dsimp
  refine ⟨a, b, lt_of_le_of_lt (abs_add_le _ _) (by omega), ?_⟩
  unfold Inner.dot
  rw [mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F5624
from: [I0757, F5617, F5621]
keywords: [atomic order, four counters, delayed credits, reassociation]

A permutation of the combined credits preserves every retrieved
digit. The cap also bounds every prefix of the reordered stream.
-/
theorem arrive (u v : List ι) (p : u.Perm v) (a b c d : ι → ℕ)
    (ha : (u.map a).sum < 65536) (hb : (u.map b).sum < 65536)
    (hc : (u.map c).sum < 65536) (hd : (u.map d).sum < 65536) :
    let encode := fun i => a i + 65536*b i + M*c i + 281474976710656*d i
    (v.map encode).sum = (u.map a).sum + 65536*(u.map b).sum +
      M*(u.map c).sum + 281474976710656*(u.map d).sum ∧
    ∀ l r, v = l ++ r → (l.map encode).sum < R := by
  intro encode
  have e (s : List ι) : (s.map encode).sum = (s.map a).sum + 65536*(s.map b).sum +
      M*(s.map c).sum + 281474976710656*(s.map d).sum := by
    induction s with
    | nil => simp
    | cons i s ih =>
      simp only [List.map_cons, List.sum_cons, ih]
      unfold encode
      ring
  have h := (p.map encode).sum_eq.symm.trans (e u)
  refine ⟨h, ?_⟩
  intro l r z
  have t := (four _ _ _ _ ha hb hc hd).1
  rw [z, List.map_append, List.sum_append] at h
  omega

end Akita.AtomicCredits
