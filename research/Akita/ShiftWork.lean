import Akita.ComparisonRisk
import Akita.SlackWeights
import Akita.Attempts

/-! I0202. Price an individual fresh query. The proof of work and
the field answer must refer to the same prefix and nonce. -/
namespace Akita.ShiftWork
open Finset Suffix Polynomial
variable {A F : Type*} [Fintype A] {q d b w : ℕ}

def priced (q d b w : ℕ) := d * 2^b ≤ q * 2^w
def allowed (s : Finset A) (w : ℕ) : Finset (A × Fin (2^w)) := s ×ˢ {0}

omit [Fintype A] in
/--
id: F1332
from: [I0202]
keywords: [grinding, work word, accepted outcomes]

Exactly one guard value passes for every field response, even when zero work bits are required.
-/
theorem slice (s : Finset A) (w : ℕ) : (allowed s w).card = s.card := by
  simp [allowed]

/--
id: F1333
from: [I0202, F1332]
keywords: [Fiat-Shamir, grinding, local soundness]

For a fixed query with independent uniform work and field parts, accepting only the zero guard converts the stated loss into a per-query upper bound of two to the negative target power.
-/
theorem protect (s : Finset A) (bad : bound q d s) (hq : 0 < q)
    (h : priced q d b w) : bound (2^b) 1 (allowed s w) := by
  rw [bound,slice,Fintype.card_prod,Fintype.card_fin,one_mul]
  apply Nat.le_of_mul_le_mul_left _ hq
  calc
    _ = s.card * q * 2^b := by ring
    _ ≤ d * Fintype.card A * 2^b := Nat.mul_le_mul_right _ bad
    _ = d * 2^b * Fintype.card A := by ring
    _ ≤ q * 2^w * Fintype.card A := Nat.mul_le_mul_right _ h
    _ = _ := by ring

/--
id: F1334
from: [I0202]
keywords: [parallel repetition, independent challenges]

Two independent samples against the same fixed bad set square the upper bound on its probability.
-/
theorem independent (s : Finset A) (bad : bound q d s) :
    bound (q*q) (d*d) (s ×ˢ s) := by
  rw [bound,card_product,Fintype.card_prod]
  calc
    _ = (s.card*q)*(s.card*q) := by ring
    _ ≤ (d*Fintype.card A)*(d*Fintype.card A) := Nat.mul_le_mul bad bad
    _ = _ := by ring

omit [Fintype A] in
/--
id: F1335
from: [I0202]
keywords: [challenge reuse, repetition]

Retesting an identical predicate at the same point leaves its entire passing set unchanged.
-/
theorem sameCoin (s : Finset A) (p : A → Prop) (h : ∀ a ∈ s, p a)
    [DecidablePred p] : s.filter (fun a => p a ∧ p a) = s := by
  exact filter_true_of_mem fun a ha => ⟨h a ha,h a ha⟩

/--
id: F1336
from: [I0202]
keywords: [grinding, prefix binding, counterexample]

An unconstrained separate word gives every earlier exceptional response its entire fiber of extensions.
-/
theorem detached [DecidableEq A] (s : Finset A) (w : ℕ) :
    (univ.filter (fun x : A × Fin (2^w) => x.1 ∈ s)).card = s.card * 2^w := by
  classical
  have e : univ.filter (fun x : A × Fin (2^w) => x.1 ∈ s) = s ×ˢ univ := by
    ext x
    simp
  rw [e,card_product,card_univ,Fintype.card_fin]

/--
id: F1337
from: [I0202, F0311]
keywords: [adaptive retries, ideal queries, Fiat-Shamir]

For a common answer space, an adaptive tree with m fresh queries and total charge m at denominator two to the target power has the corresponding linear bound.
-/
theorem adapt [DecidableEq A] {m : ℕ}
    (tree : Attempts.Trials A (2^b) m m) :
    (∑ x : Fin m → A, Attempts.hit tree x) * 2^b ≤ m * Fintype.card A^m :=
  Attempts.adaptive tree

/--
id: F1338
from: [I0202]
keywords: [grinding, exact threshold, prime deficit]

An exact lower and strict upper power bracket for the unpriced ratio determines the minimal difficulty at every target.
-/
theorem threshold {e : ℕ} (lo : d * 2^e ≤ q) (hi : q < d * 2^(e+1)) :
    priced q d b w ↔ b ≤ e+w := by
  unfold priced
  constructor
  · intro ok
    by_contra! tooSmall
    have v : e+1+w ≤ b := by omega
    have h := Nat.mul_le_mul_left d (Nat.pow_le_pow_right (by decide : 0 < 2) v)
    rw [pow_add,← mul_assoc] at h
    exact (Nat.mul_lt_mul_of_pos_right hi (by positivity : 0 < 2^w)).not_ge (h.trans ok)
  · intro v
    calc
      _ ≤ d*2^(e+w) := Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide : 0 < 2) v)
      _ = d*2^e*2^w := by rw [pow_add,mul_assoc]
      _ ≤ _ := Nat.mul_le_mul_right _ lo

def order := (2^64-59)^2
def attention := 254803968
def residual := 239075328
def slots := 2^24
def lookup := 234946560

/--
id: F1339
from: [I0202, F1338]
keywords: [Prime64Offset59, quadratic extension, soundness, histogram]

The three stated large losses start at 100 bits, the quarter slots at 103, and losses of 28, two and one at 123, 126 and 127 respectively.
-/
theorem rates (b w : ℕ) :
    (priced order attention b w ↔ b ≤ 100+w) ∧
    (priced order residual b w ↔ b ≤ 100+w) ∧
    (priced order slots b w ↔ b ≤ 103+w) ∧
    (priced order lookup b w ↔ b ≤ 100+w) ∧
    (priced order 28 b w ↔ b ≤ 123+w) ∧
    (priced order 2 b w ↔ b ≤ 126+w) ∧
    (priced order 1 b w ↔ b ≤ 127+w) := by
  repeat' first | exact threshold (by decide) (by decide) | constructor

/--
id: F1340
from: [I0202, F1339]
keywords: [price schedule, lookup, common guard]

A common target difficulty on the four given local costs needs exactly the excess over 100 bits.
-/
theorem grouped (b w : ℕ) :
    ((priced order attention b w ∧ priced order residual b w ∧ priced order slots b w) ∧
     priced order lookup b w) ↔ b ≤ 100+w := by
  obtain ⟨ha,hr,hs,hl,_⟩ := rates b w
  rw [ha,hr,hs,hl]
  omega

/--
id: F1341
from: [I0202]
keywords: [CUDA, expected work, nonce encoding, repetition]

The 120-bit candidate volumes, nonce width, sponge capacity use and ideal repeated degree bound have these exact integer comparisons.
-/
theorem counts :
    3*2^20 + 2^17 = 3276800 ∧ 2*2^20 = 2097152 ∧
    (20 + 7 + 6)/7 = 4 ∧ 8+(16*6+16) = 120 ∧ 120 ≤ 136 ∧
    (order^2 ≥ attention^2 * 2^200) ∧ order^2 < attention^2*2^201 := by decide

variable [Field F] [Fintype F] [DecidableEq F]

/--
id: F1342
from: [I0202, F1031, F1032, F1333]
keywords: [shared randomness, polynomial identity, grinding]

When each comparison polynomial is fixed and all must pass, a single guarded vector pays only for the largest degree even with many comparisons.
-/
theorem fixedVector {m : ℕ} (s : Finset (((Fin m → F) × Unit) × Unit))
    (lhs rhs : Fin m → F[X]) (wrong : ∃ j, lhs j ≠ rhs j)
    (dl : ∀ j, (lhs j).natDegree ≤ d) (dr : ∀ j, (rhs j).natDegree ≤ d)
    (pass : ∀ x ∈ s, ∀ j, (lhs j).eval (x.1.1 j) = (rhs j).eval (x.1.1 j))
    (h : priced (Q F) d b w) : bound (2^b) 1 (allowed s w) := by
  obtain ⟨j,hj⟩ := wrong
  apply protect s _ (Fintype.card_pos (α := F)) h
  exact ComparisonRisk.early s _ _ _ _ (ComparisonRisk.coordinate j)
    (dl j) (dr j) hj (fun t ht => pass t ht j)

open SlackWeights in
/--
id: F1343
from: [I0202, F1026, F1053, F1333]
keywords: [LogUp, precommitted table, grinding]

After binding the table and conditioned on a visible live error or all live keys in range, one guarded offset and pole pair suffices for the stated rational test.
-/
theorem secondQuery {I : Type*} {p : ℕ} [CharP F p]
    (s t : Finset I) (u v : I → F) (domain : Finset F) (c e : F → F)
    (small : t.card < p) (zero : 0 ∈ domain)
    (live : (∀ i ∈ s, u i ∈ domain) ∨ (∃ i ∈ s, u i ∉ domain ∧ LateResidues.bins s u v (u i) ≠ 0))
    (accept : Finset (F × F)) (off : ∀ y ∈ accept, y.1 ∉ world s t u domain)
    (ok : ∀ y ∈ accept, test s t u v domain c y.1 y.2)
    (bad : ∀ y ∈ accept, wrong s t u v domain c e)
    (le : (world s t u domain).card ≤ d)
    (h : priced (Q F) d b w) : bound (2^b) 1 (allowed accept w) :=
  protect accept (ComparisonRisk.grow _ (late s t u v domain c e small zero live accept off ok bad) le)
    (Fintype.card_pos (α := F)) h

end Akita.ShiftWork
