import Akita.GuardBudget
import Akita.MultipleRoots
import Mathlib.Algebra.Polynomial.Degree.IsMonicOfDegree

/-! I0208. Fix the committed bit panels, their integer masses and each
individual product before comparing the exposed subtrees. -/
namespace Akita.WindowRoots
open Finset Polynomial Suffix ShiftWork
variable {F I J : Type*} [Field F] {d n : ℕ}

/--
id: F1419
from: [I0208]
keywords: [monic polynomial, multiplicity, exact degree]

The shifted product built from integer counts is monic of degree exactly the sum of those counts.
-/
theorem histogram (s : Finset I) (u : I → F) (m : I → ℕ) :
    IsMonicOfDegree (∏ i ∈ s, (X - C (u i)) ^ m i) (∑ i ∈ s, m i) := by
  have hm : ∀ i ∈ s, ((X - C (u i)) ^ m i).Monic :=
    fun i _ => (monic_X_sub_C (u i)).pow _
  constructor
  · rw [natDegree_prod_of_monic _ _ hm]
    simp [natDegree_pow]
  · exact monic_prod_of_monic _ _ hm

/--
id: F1420
from: [I0208, F1419]
keywords: [monic polynomial, scalar keys, product tree]

The true key list also gives a monic polynomial of its full length.
-/
theorem source (t : Finset J) (a : J → F) :
    IsMonicOfDegree (∏ j ∈ t, (X - C (a j))) t.card := by
  simpa using histogram t a (fun _ => 1)

/--
id: F1421
from: [I0208]
keywords: [leading coefficient, monic difference, degree]

The difference of equal positive degree monic products has degree at most one less.
-/
theorem edge (p q : F[X]) (hp : IsMonicOfDegree p n) (hq : IsMonicOfDegree q n)
    (pos : 0 < n) (size : n ≤ d+1) : (p-q).natDegree ≤ d :=
  Nat.le_of_lt_succ (lt_of_lt_of_le (hp.natDegree_sub_lt pos.ne' hq) size)

/--
id: F1422
from: [I0208, F0889, F1419, F1420, F1421]
keywords: [invalid range key, equal mass, degree savings]

An out-of-range key gives a nonzero discrepancy of the reduced degree when the histogram has the exact key mass.
-/
theorem discrepancy (s : Finset I) (t : Finset J) (u : I → F) (m : I → ℕ)
    (a : J → F) (mass : ∑ i ∈ s, m i = t.card) (size : t.card ≤ d+1)
    (j : J) (hj : j ∈ t) (bad : ∀ i ∈ s, a j ≠ u i) :
    let p := ∏ l ∈ t, (X - C (a l))
    let q := ∏ i ∈ s, (X - C (u i)) ^ m i
    p ≠ q ∧ (p-q).natDegree ≤ d := by
  have hm := histogram s u m
  rw [mass] at hm
  exact ⟨Multiplicities.outside s t u m a j hj bad,
    edge _ _ (source t a) hm (card_pos.mpr ⟨j,hj⟩) size⟩

/--
id: F1423
from: [I0208, F0884]
keywords: [dummy power, zero padding, product comparison]

Cancel the stage padding and the public count restoration at a nonzero shift before comparing the monic polynomials.
-/
theorem unpad (p q : F[X]) (z : F) (e f : ℕ) (nz : z ≠ 0)
    (pass : (p.eval z * z^e) * z^f = q.eval z * z^(e+f)) :
    (p-q).eval z = 0 := by
  rw [mul_assoc, ← pow_add] at pass
  rw [eval_sub, sub_eq_zero]
  exact (Multiplicities.cancel _ _ _ (e+f) nz).mp pass

variable [Fintype F] [DecidableEq F]
variable {A B : Type*} [Fintype A] [DecidableEq A] [Fintype B] [DecidableEq B]

/--
id: F1424
from: [I0208, F1032, F1333, F1421, F1423]
keywords: [shared shift, conditional error, uniform marginal, grinding]

All required fixed products with checked masses can share a guarded vector with uniform marginals. One false comparison costs at most the largest degree minus one.
-/
theorem shared (s : Finset (A × B)) (p q : I → F[X]) (n e f : I → ℕ)
    (r : I → A → F) (uniform : ∀ i, ComparisonRisk.flat (r i))
    (hp : ∀ i, IsMonicOfDegree (p i) (n i))
    (hq : ∀ i, IsMonicOfDegree (q i) (n i))
    (shape : ∀ i, 0 < n i ∧ n i ≤ d+1)
    (wrong : ∃ i, p i ≠ q i)
    (nz : ∀ t ∈ s, ∀ i, r i t.1 ≠ 0)
    (pass : ∀ t ∈ s, ∀ i,
      ((p i).eval (r i t.1) * r i t.1 ^ e i) * r i t.1 ^ f i =
      (q i).eval (r i t.1) * r i t.1 ^ (e i+f i))
    (b w : ℕ) (price : priced (Q F) d b w) :
    bound (2^b) 1 (allowed s w) := by
  obtain ⟨i,hi⟩ := wrong
  apply protect s _ (Fintype.card_pos (α := F)) price
  apply ComparisonRisk.early s (r i) (p i-q i) 0 d (uniform i)
    (edge _ _ (hp i) (hq i) (shape i).1 (shape i).2) (by simp) (sub_ne_zero.mpr hi)
  intro t ht
  rw [eval_zero]
  exact unpad _ _ _ _ _ (nz t ht i) (pass t ht i)

/--
id: F1425
from: [I0208]
keywords: [high coordinates, dyadic layout, product window]

A cell at an in-window offset is in bounds and recovers both coordinates by division and remainder.
-/
theorem localAddress (c j w m : ℕ) (hm : 0 < m)
    (hj : j < w) (hc : c < m) :
    (c + m * j) / m = j ∧ (c + m * j) % m = c ∧ c + m * j < m*w := by
  refine ⟨by rw [Nat.add_mul_div_left _ _ hm, Nat.div_eq_of_lt hc, zero_add],
          by rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hc], ?_⟩
  calc
    c + m * j < m + m * j := Nat.add_lt_add_right hc _
    _ = m*(j+1) := by ring
    _ ≤ m*w := Nat.mul_le_mul_left _ hj

/--
id: F1426
from: [I0208]
keywords: [histogram block, window index, alignment]

An exposed address recovers its original block, window and local position without interleaving the stored words.
-/
theorem blockAddress (i w h size width : ℕ) (hi : i < size) (hs : 0 < size)
    (hw : w < width) :
    let j := (i + size*(w+width*h)) / size
    j / width = h ∧ j % width = w ∧ (i + size*(w+width*h)) % size = i := by
  dsimp only
  rw [Nat.add_mul_div_left _ _ hs,Nat.div_eq_of_lt hi,zero_add,
      Nat.add_mul_mod_self_left,Nat.add_mul_mod_self_left,Nat.mod_eq_of_lt hi]
  have hw' : 0 < width := Nat.zero_lt_of_lt hw
  rw [Nat.add_mul_div_left _ _ hw',Nat.div_eq_of_lt hw,zero_add,
      Nat.mod_eq_of_lt hw]
  exact ⟨rfl,rfl,rfl⟩

/--
id: F1427
from: [I0208, F0919]
keywords: [power of two, product tree, tile alignment]

When an aligned call length divides the window span, every word in the call shares the same exposed index.
-/
theorem sameWindow (start len size j i : ℕ)
    (aligned : len ∣ start) (div : len ∣ size)
    (lo : j * size ≤ start) (hi : start < (j+1) * size)
    (inside : i < len) : (start+i) / size = j := by
  have h := PackedForest.fits len start ((j+1)*size) aligned (dvd_mul_of_dvd_right div _) hi
  exact Nat.div_eq_of_lt_le (lo.trans (Nat.le_add_right _ _))
    (lt_of_lt_of_le (Nat.add_lt_add_left inside _) h)

/--
id: F1428
from: [I0208]
keywords: [attention, Q10, padded stage, window size]

The real scalar and stage occupancies leave room for the separate normalization product while keeping the original count of upper cells.
-/
theorem layouts :
    (64+64+64+32+4+2+1 = 231) ∧ (4*231*2^20 = 968884224) ∧
    (103+12 < 128) ∧ (39+12 < 64) ∧
    (57=32+25) ∧ (57=16+16+16+9) ∧
    (4*2^28/32=2^25) ∧ (4*2*2^27/32=2^25) ∧ (4*4*2^26/32=2^25) := by decide

def order : ℕ := (2^64-59)^2

/--
id: F1429
from: [I0208]
keywords: [quadratic field order, work bits, exact degree]

At local target 120 the two window sizes require 19 and 18 work bits respectively. Dropping the leading coefficient saving would need one more bit in each case.
-/
theorem step :
    priced order (2^27-1) 120 19 ∧ ¬priced order (2^27-1) 120 18 ∧
    ¬priced order (2^27) 120 19 ∧
    priced order (2^26-1) 120 18 ∧ ¬priced order (2^26-1) 120 17 ∧
    ¬priced order (2^26) 120 18 := by unfold priced; decide

/--
id: F1430
from: [I0208]
keywords: [mean trials, comparison work, conditional threshold]

The early maxima at the respective two-price mean trial counts fit the stated thresholds if the second check fits the same peak.
-/
theorem honest :
    ((2^27-1) * (2^19+2^18) * 2^100 ≤ order * 2^19) ∧
    ((2^26-1) * (2^18+2^18) * 2^101 ≤ order * 2^18) ∧
    ((2^26-1) * (2^18+2^18) * 2^102 > order * 2^18) := by decide

/--
id: F1431
from: [I0208]
keywords: [counter panels, word volume, short witness]

Splitting the five 32-bit counters two and four ways adds 20 and 60 MiB of raw signed-short planes respectively.
-/
theorem counters :
    (10-5)*32*65536*2 = 20*2^20 ∧
    (20-5)*32*65536*2 = 60*2^20 ∧
    (8+2)*32*65536 = 20971520 ∧
    (16+4)*32*65536 = 41943040 := by decide

end Akita.WindowRoots
