import Akita.DeviceBins

/-! Unsigned counts grouped by 16-bit key. The order below is the
linearization order of atomic additions to a single shared word.
Credits count the overflows signaled by those operations. They are
observed only after every update, including each credit, completes. -/
namespace Akita.WordHistogram

@[ext] structure Pair where
  word : ℕ
  low : ℕ
  high : ℕ

def exactCounts (p : Pair) (l h : ℕ) : Prop :=
  p.word < 4294967296 ∧ p.word % 65536 + 65536 * p.low = l ∧
  p.word / 65536 + 65536 * p.high = h + p.low

def advance (p : Pair) (l h : ℕ) : Pair :=
  let s := p.word + (l + 65536 * h)
  ⟨s % 4294967296, p.low + (p.word % 65536 + l) / 65536,
    p.high + s / 4294967296⟩

/--
id: F3993
from: [I0597]
keywords: [uint32, low carry, overflow test, warp aggregation]

At most 32 votes are shared by both limbs. Both wrap counts are
bits, detectable using the old atomic value and the new residue.
-/
theorem flags (p : Pair) (l h : ℕ) (w : p.word < 4294967296)
    (size : l + h ≤ 32) :
    (advance p l h).low = p.low + (if 65536 ≤ p.word % 65536 + l then 1 else 0) ∧
    (advance p l h).high = p.high + (if (advance p l h).word < p.word then 1 else 0) ∧
    l + 65536 * h < 4294967296 := by
  unfold advance
  dsimp
  split_ifs <;> omega

/--
id: F3994
from: [I0597]
keywords: [atomic addition, packed histogram, carry correction]

A carry out of the low limb is an extra high-limb vote. This relation
is preserved even when the same update wraps the entire word.
-/
theorem step (p : Pair) (a b l h : ℕ) (v : exactCounts p a b) :
    exactCounts (advance p l h) (a + l) (b + h) := by
  unfold exactCounts at *
  simp only [advance]
  omega

/--
id: F3995
from: [I0597, F3994]
keywords: [histogram, arbitrary schedule, shared memory, barrier]

After any sequence of paired updates, both marginal counts can be read
once all overflow credits have arrived.
-/
theorem run (updates : List (ℕ × ℕ)) (p : Pair) (a b : ℕ) (v : exactCounts p a b) :
    exactCounts (updates.foldl (fun q u => advance q u.1 u.2) p)
      (a + (updates.map Prod.fst).sum) (b + (updates.map Prod.snd).sum) := by
  induction updates generalizing p a b with
  | nil => simpa using v
  | cons u us ih =>
    simpa only [List.foldl_cons, List.map_cons, List.sum_cons, add_assoc] using
      ih _ _ _ (step p a b u.1 u.2 v)

/--
id: F3996
from: [I0597]
keywords: [counter bounds, shared memory, unsigned subtraction, packed bins]

With at most 2^22 items in one block neither overflow counter can
exceed 64. Decoding is exact without unsigned underflow.
-/
theorem decode (p : Pair) (l h : ℕ) (v : exactCounts p l h) (size : l+h ≤ 4194304) :
    p.low + p.high ≤ 64 ∧
    p.low ≤ p.word / 65536 + 65536 * p.high ∧
    p.word / 65536 + 65536 * p.high ≤ 4194304 ∧
    p.word % 65536 + 65536 * p.low = l ∧
    p.word / 65536 + 65536 * p.high - p.low = h := by
  unfold exactCounts at *
  omega

/--
id: F3997
from: [I0597]
keywords: [low carry, double overflow, packed frequencies, counterexample]

A low vote alone can require both credits. Testing for a high vote
before recording a whole-word overflow would lose the upper count.
-/
theorem simultaneous :
    let p : Pair := ⟨4294967295, 0, 0⟩
    exactCounts p 65535 65535 ∧ (advance p 1 0).word = 0 ∧
    (advance p 1 0).low = 1 ∧ (advance p 1 0).high = 1 ∧
    exactCounts (advance p 1 0) 65536 65535 := by
  norm_num [exactCounts, advance]

/--
id: F3998
from: [I0597]
keywords: [grid stride, disjoint partition, histogram, CUDA block]

A source offset has exactly one owner in a 256 by 1024 grid.
The high quotient and thread index allow at most 2^22 items per block.
-/
theorem stripe (i : ℕ) (small : i < 1073741824) :
    i / 1024 % 256 < 256 ∧ i % 1024 < 1024 ∧ i / 262144 < 4096 ∧
    ∀ b t j : ℕ, b < 256 → t < 1024 →
      (i = 262144 * j + 1024 * b + t ↔
        i / 1024 % 256 = b ∧ i % 1024 = t ∧ i / 262144 = j) := by
  refine ⟨by omega, by omega, by omega, ?_⟩
  intro b t j _ _
  omega

/--
id: F3999
from: [I0597]
keywords: [split histogram, high bit, 16-bit alphabet, disjoint ownership]

Splitting the alphabet by its high bit and pairing adjacent keys are
two bijective addressings of the same 65536 counters.
-/
theorem address (k : ℕ) (small : k < 65536) :
    k / 32768 < 2 ∧ k / 2 < 32768 ∧
    (∀ b r : ℕ, r < 32768 → (k = 32768*b + r ↔ k/32768 = b ∧ k%32768 = r)) ∧
    (∀ b r : ℕ, r < 2 → (k = 2*b + r ↔ k/2 = b ∧ k%2 = r)) := by
  refine ⟨by omega, by omega, ?_, ?_⟩ <;> intro b r _ <;> omega

end Akita.WordHistogram
