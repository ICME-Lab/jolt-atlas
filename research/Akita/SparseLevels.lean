import Akita.WeightedRound

/-! I0224. Recompute consecutive subtrees with their original bracketing.
The overwriting schedule regards each consecutive pair of endpoints as one slot. -/

namespace Akita.SparseLevels
open Finset TreeEndpoints WeightedRound LowProjection

variable {A F : Type*} [Field F]

def dense (op : A → A → A) (row : ℕ → A) : ℕ → ℕ → A
  | 0 => row
  | k+1 => fun i => op (dense op row k (2*i)) (dense op row k (2*i+1))

def subtree (op : A → A → A) (row : ℕ → A) : ℕ → ℕ → A
  | 0 => row
  | k+1 => fun j => op (subtree op row k j) (subtree op row k (j+2^k))

/--
id: F1540
from: [I0224]
keywords: [checkpointing, binary tree, consecutive interval, recomputation]

A balanced subtree beginning at the aligned lower address gives precisely the
entry of the missing row. No commutativity or associative law is required.
-/
theorem aligned (op : A → A → A) (row : ℕ → A) (k i : ℕ) :
    subtree op row k (2^k*i) = dense op row k i := by
  induction k generalizing i with
  | zero => simp [subtree, dense]
  | succ k ih =>
    simp only [subtree, dense]
    rw [← ih (2*i), ← ih (2*i+1)]
    rw [show 2^(k+1)*i = 2^k*(2*i) by ring,
        show 2^k*(2*i)+2^k = 2^k*(2*i+1) by ring]

/--
id: F1541
from: [I0224, F1540]
keywords: [virtual quartet, product row, address arithmetic]

An eight- or sixteen-entry tile yields the ordered quartet on the lower or
higher missing row. The formula extends to every nonnegative skip distance.
-/
theorem tile (op : A → A → A) (row : ℕ → A) (k i j : ℕ) :
    subtree op row k (4*2^k*i+j*2^k) = dense op row k (4*i+j) := by
  rw [show 4*2^k*i+j*2^k = 2^k*(4*i+j) by ring, aligned]

def virtual (op : A → A → A) (row : ℕ → A) (k j i : ℕ) :=
  subtree op row k (4*2^k*i+j*2^k)

def lane (op : A → A → A) (row : ℕ → A) (k j i : ℕ) :=
  dense op row k (4*i+j)

/--
id: F1542
from: [I0224, F1541]
keywords: [streaming sumcheck, column recovery, value equality]

Every column reconstructed on either pass is the corresponding dense column.
-/
theorem column (op : A → A → A) (row : ℕ → A) (k j : ℕ) :
    virtual op row k j = lane op row k j := funext fun i => tile op row k i j

/--
id: F1543
from: [I0224, F0734, F1542]
keywords: [product sumcheck, checkpoint, first curvature, sparse row]

The weighted scalar round can use the old endpoints with only a curvature
pass and a later reconstruction for its two folded outputs.
-/
theorem scalarReplay (s : Finset ℕ) (w row : ℕ → F) (k : ℕ) (p q x t : F)
    (hp : p = ∑ i ∈ s, w i * (lane (· * ·) row k 0 i * lane (· * ·) row k 1 i))
    (hq : q = ∑ i ∈ s, w i * (lane (· * ·) row k 2 i * lane (· * ·) row k 3 i)) :
    let v := virtual (· * ·) row k
    update x ((1-x)*p+x*q) (q-p)
      (∑ i ∈ s, w i * ((v 2 i-v 0 i)*(v 3 i-v 1 i))) t =
    ∑ i ∈ s, w i * (mix t (v 0 i) (v 2 i) * mix t (v 1 i) (v 3 i)) := by
  dsimp only
  simp only [column]
  exact scalarRound s w _ _ _ _ p q x t hp hq

/--
id: F1544
from: [I0224, F0735, F1542]
keywords: [fraction sumcheck, raw denominator, projected curvature, LogUp-GKR]

Recomputation also works on raw numerator and denominator pairs. The first
pass uses the fresh projection only after the correctly bracketed joins.
-/
theorem fractionReplay (s : Finset ℕ) (w : ℕ → F) (row : ℕ → F × F) (k : ℕ)
    (p q : F × F) (r x t : F)
    (hp : p = endpoint s w (lane join row k 0) (lane join row k 1))
    (hq : q = endpoint s w (lane join row k 2) (lane join row k 3)) :
    let v := virtual join row k
    update x ((1-x)*proj r p+x*proj r q) (proj r q-proj r p)
      (∑ i ∈ s, w i * proj r (join (v 2 i-v 0 i) (v 3 i-v 1 i))) t =
    ∑ i ∈ s, w i * proj r (join (line t (v 0 i) (v 2 i)) (line t (v 1 i) (v 3 i))) := by
  dsimp only
  simp only [column]
  exact fractionRound s w _ _ _ _ p q hp hq r x t

/--
id: F1545
from: [I0224]
keywords: [noncommuting interpolation, multiplication, counterexample]

Folding below the parent merge can be incorrect at every non-Boolean point.
-/
theorem wrongOrder (t : F) (h : t ≠ 0) (h' : t ≠ 1) :
    mix t (0*0) (1*1) ≠ mix t 0 1 * mix t 0 1 := by
  simp only [mix, mul_one, mul_zero, sub_zero, zero_add]
  exact fun e => h' (mul_left_cancel₀ h (show t*t = t*1 by rw [← e, mul_one]))

def foldAt (op : A → A → A) (a : ℕ → A) (i : ℕ) := op (a (2*i)) (a (2*i+1))

def writeBand (op : A → A → A) (a : ℕ → A) (p : ℕ) (i : ℕ) :=
  if p ≤ i ∧ i < 2*p then foldAt op a i else a i

/--
id: F1546
from: [I0224]
keywords: [in-place compaction, disjoint ranges, data dependence]

Each work item in a doubling band reads the untouched interval beyond every
destination and ends before the next band's sources.
-/
theorem disjointReads (p i j : ℕ) (hi : p ≤ i ∧ i < 2*p) (hj : j < 2*p) :
    j < 2*i ∧ 2*i+1 < 4*p := by omega

/--
id: F1547
from: [I0224, F1546]
keywords: [prefix invariant, in-place fold, parallel overwrite]

Extending the computed prefix from p slots to twice that many slots preserves
the original tail and agrees pointwise with a separate output array.
-/
theorem doublePrefix (op : A → A → A) (base a : ℕ → A) (p : ℕ)
    (h : ∀ j, a j = if j < p then foldAt op base j else base j) (i : ℕ) :
    writeBand op a p i = if i < 2*p then foldAt op base i else base i := by
  unfold writeBand
  by_cases b : p ≤ i ∧ i < 2*p
  · rw [if_pos b, if_pos b.2]
    have hu := disjointReads p i i b b.2
    unfold foldAt
    rw [h (2*i), h (2*i+1), if_neg (by omega), if_neg (by omega)]
  · rw [if_neg b, h i]
    by_cases e : i < p
    · rw [if_pos e, if_pos (by omega)]
    · rw [if_neg e, if_neg (by omega)]

def inPlace (op : A → A → A) (base : ℕ → A) : ℕ → ℕ → A
  | 0 => fun i => if i < 1 then foldAt op base i else base i
  | k+1 => writeBand op (inPlace op base k) (2^k)

/--
id: F1548
from: [I0224, F1547]
keywords: [in-place fold, parallel compaction, dyadic row]

Snapshotting the first output and then doubling produces the exact fold on
any power-of-two prefix. The input needs two slots per output slot.
-/
theorem overwrite (op : A → A → A) (base : ℕ → A) (k i : ℕ) :
    inPlace op base k i = if i < 2^k then foldAt op base i else base i := by
  induction k generalizing i with
  | zero => rfl
  | succ k ih =>
    rw [inPlace, doublePrefix op base _ _ ih i, pow_succ, Nat.mul_comm (2^k) 2]

def retained : ℕ → ℕ
  | 0 => 1
  | k+1 => retained k + 2^(k+1)

/--
id: F1549
from: [I0224]
keywords: [tree footprint, retained levels, geometric sum]

Count every level from the supplied octets to the root, including both.
-/
theorem upper (k : ℕ) : retained k + 1 = 2 * 2^k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [retained, pow_succ]
    omega

/--
id: F1550
from: [I0224, F1549]
keywords: [tree memory bound, first fold, skipped levels]

With eight times m entries in the bottom row, the whole upper tree or either
first interpolation fits in a further two times m slots when used separately.
-/
theorem storage (k : ℕ) :
    let m := 2^k
    let n := 8*m
    max (n + retained k) (max (n + m) (n + 2*m)) = 5*n/4 := by
  dsimp only
  have h := upper k
  omega

end Akita.SparseLevels
