import Akita.Quotient
import Mathlib.Data.Fin.Rev

/-! I0149. A mirrored lower triangle and the adjoint of a selected-key
read. The index of a winning key is fixed for each row. These identities
need no assumption that different rows select different keys. -/

namespace Akita.Readback
open Finset

abbrev Pos (m : ℕ) := Fin (2*m)
abbrev Live (m : ℕ) := {p : Pos m × Pos m // p.2 ≤ p.1}
abbrev Slot (m : ℕ) := (Fin m × Pos m) ⊕ Fin m

variable {m : ℕ}

def firstRow (r : Fin m) : Pos m := ⟨r.val, by omega⟩

def decode : Slot m → Live m
  | .inl (r,s) =>
    if h : s ≤ firstRow r then ⟨(firstRow r,s), h⟩
    else ⟨((firstRow r).rev,s.rev), Fin.rev_le_rev.mpr (le_of_not_ge h)⟩
  | .inr r => ⟨((firstRow r).rev,(firstRow r).rev), le_rfl⟩

def encode (p : Live m) : Slot m :=
  let i := p.val.1
  let j := p.val.2
  if h : i.val < m then .inl (⟨i.val,h⟩,j)
  else
    let r : Fin m := ⟨i.rev.val, by rw [Fin.val_rev]; omega⟩
    if j = i then .inr r else .inl (r,j.rev)

/--
id: F0687
from: [I0149]
keywords: [causal attention, mirror pairing, triangular packing, left inverse]

Every slot of the rectangle and its diagonal tail is recovered after decoding.
-/
theorem encodeDecode (x : Slot m) : encode (decode x) = x := by
  rcases x with ⟨r,s⟩|r
  · by_cases h : s ≤ firstRow r
    · have small : (firstRow r).val < m := r.isLt
      simp only [decode,dif_pos h,encode,dif_pos small]
      rfl
    · have big : ¬ (firstRow r).rev.val < m := by
        simp only [Fin.val_rev,firstRow]
        omega
      have ne : s.rev ≠ (firstRow r).rev := fun e => h (le_of_eq (Fin.rev_inj.mp e))
      simp only [decode,dif_neg h,encode,dif_neg big,if_neg ne,Fin.rev_rev]
      rfl
  · have big : ¬ (firstRow r).rev.val < m := by
      simp only [Fin.val_rev,firstRow]
      omega
    simp only [encode,decode,dif_neg big,ite_true,Fin.rev_rev]
    rfl

/--
id: F0688
from: [I0149]
keywords: [causal attention, triangular packing, diagonal, right inverse]

Every causal query and key pair survives encoding and decoding, including both halves of the diagonal.
-/
theorem decodeEncode (p : Live m) : decode (encode p) = p := by
  rcases p with ⟨⟨i,j⟩,h⟩
  change j ≤ i at h
  by_cases a : i.val < m
  · have hi : firstRow (⟨i.val,a⟩ : Fin m) = i := rfl
    simp [encode, a, decode, hi, h]
  · have b : i.rev.val < m := by rw [Fin.val_rev]; omega
    have hi : firstRow (⟨i.rev.val,b⟩ : Fin m) = i.rev := rfl
    by_cases e : j = i
    · subst j
      simp [-Fin.val_rev,encode,a,decode,hi]
    · have hn : ¬ j.rev ≤ i.rev := by
        rw [Fin.rev_le_rev]
        exact not_le.mpr (lt_of_le_of_ne h e)
      simp [-Fin.val_rev,encode,a,e,decode,hi,hn]

def layout (m : ℕ) : Slot m ≃ Live m :=
  ⟨decode, encode, encodeDecode, decodeEncode⟩

section Coefficients
variable {R : Type*} [CommRing R]

def coeff {n : ℕ} (l h d b : Fin n → R) (i j : Fin n) :=
  (if j ≤ i then l i * b j else 0) +
  (if j < i then h i * b j.rev else 0) +
  (if j = i then d i else 0)

def low (a : Pos m → R) (i : Pos m) := if i.val < m then a i else 0
def high (a : Pos m → R) (i : Pos m) := if i.val < m then 0 else a i.rev

def packed (a b d : Pos m → R) : Slot m → R
  | .inl (r,s) => a (firstRow r) * b s
  | .inr r => d (firstRow r)

/--
id: F0689
from: [I0149]
keywords: [causal attention, mirror pairing, separable coefficients]

A rectangle slot has a product weight, and a tail slot has its own diagonal weight.
-/
theorem atSlot (a b d : Pos m → R) (x : Slot m) :
    coeff (low a) (high a) (high d) b (decode x).val.1 (decode x).val.2 = packed a b d x := by
  rcases x with ⟨r,s⟩|r
  · have big : ¬ (firstRow r).rev.val < m := by
      simp only [Fin.val_rev, firstRow]
      omega
    by_cases e : s ≤ firstRow r
    · have small : (firstRow r).val < m := r.isLt
      simp [decode,e,coeff,low,high,small,packed]
    · have t := lt_of_not_ge e
      have ne := ne_of_gt t
      simp [-Fin.val_rev,decode,e,coeff,low,high,big,t,ne,packed]
  · have big : ¬ (firstRow r).rev.val < m := by
      simp only [Fin.val_rev,firstRow]
      omega
    simp [-Fin.val_rev,decode,coeff,low,high,big,packed]

/--
id: F0690
from: [I0149, F0687, F0688, F0689]
keywords: [causal attention, weighted sum, triangular mask, reindexing]

A read of the rectangle and tail equals a read of the full square with zero weight on future keys.
-/
theorem allSlots (a b d : Pos m → R) (g : Pos m → Pos m → R) :
    (∑ x : Slot m, packed a b d x * g (decode x).val.1 (decode x).val.2) =
    ∑ i, ∑ j, coeff (low a) (high a) (high d) b i j * g i j := by
  let f (p : Pos m × Pos m) := coeff (low a) (high a) (high d) b p.1 p.2 * g p.1 p.2
  calc
    _ = ∑ p : Live m, f p.val := by
      rw [← (layout m).sum_comp (fun p => f p.val)]
      refine sum_congr rfl fun x _ => ?_
      rw [← atSlot a b d x]
      rfl
    _ = ∑ p : Pos m × Pos m, f p := by
      rw [← sum_subtype (univ.filter fun p : Pos m × Pos m => p.2 ≤ p.1)
        (by intro x; simp : ∀ x, x ∈ univ.filter (fun p : Pos m × Pos m => p.2 ≤ p.1) ↔ x.2 ≤ x.1) f]
      rw [sum_filter]
      refine sum_congr rfl fun p _ => ?_
      split
      · rfl
      · next he =>
          have ht := lt_of_not_ge he
          simp [f,coeff,he,not_lt.mpr ht.le,ne_of_gt ht]
    _ = _ := Fintype.sum_prod_type f

variable {n : ℕ}

def mass (l h d b : Fin n → R) (i : Fin n) :=
  l i * (∑ j, if j ≤ i then b j else 0) +
  h i * (∑ j, if j < i then b j.rev else 0) + d i

def pull (l h d b u : Fin n → R) (j : Fin n) :=
  b j * (∑ i, if j ≤ i then u i * l i else 0) +
  b j.rev * (∑ i, if j < i then u i * h i else 0) + u j * d j

/--
id: F0691
from: [I0149]
keywords: [causal attention, prefix sums, row mass]

Two key prefixes and the diagonal suffice to sum each row of the coefficient matrix.
-/
theorem rowMass (l h d b : Fin n → R) (i : Fin n) :
    ∑ j, coeff l h d b i j = mass l h d b i := by
  simp [coeff,mass,sum_add_distrib,mul_sum,mul_ite]

/--
id: F0692
from: [I0149]
keywords: [causal attention, suffix sums, adjoint read]

The transpose action uses an inclusive suffix, an exclusive suffix and a diagonal contribution.
-/
theorem suffixRead (l h d b u : Fin n → R) (j : Fin n) :
    ∑ i, u i * coeff l h d b i j = pull l h d b u j := by
  simp only [coeff,pull,mul_add,mul_ite,mul_zero,sum_add_distrib,mul_sum]
  congr 1
  · congr 1 <;> refine sum_congr rfl fun i _ => ?_ <;> split <;> ring
  · simp

variable {D : Type*} [Fintype D]

def dot (v w : D → R) := ∑ c, v c * w c

def centered (l h d b : Fin n → R) (p : Fin n → Fin n) (k : Fin n → D → R)
    (i : Fin n) (c : D) :=
  mass l h d b i * k (p i) c - ∑ j, coeff l h d b i j * k j c

def scatter (a : Fin n → R) (p : Fin n → Fin n) (j : Fin n) :=
  ∑ i, if p i = j then a i else 0

/--
id: F0693
from: [I0149]
keywords: [maximum gather, scatter add, repeated indices]

Moving a read through a selection adds all weights that select the same key.
-/
theorem gather (p : Fin n → Fin n) (a w : Fin n → R) :
    ∑ i, a i * w (p i) = ∑ j, scatter a p j * w j := by
  simp only [scatter,sum_mul,ite_mul,zero_mul]
  rw [sum_comm]
  simp

/--
id: F0694
from: [I0149, F0692]
keywords: [causal attention, suffix sums, value projection, adjoint read]

A weighted projection of values can be read from the original table with one weight per key and one per channel.
-/
theorem valueRead (l h d b u : Fin n → R) (v : D → R) (k : Fin n → D → R) :
    (∑ i, ∑ j, u i * coeff l h d b i j * dot v (k j)) =
    ∑ j, pull l h d b u j * dot v (k j) := by
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [← sum_mul,suffixRead]

/--
id: F0695
from: [I0149, F0693, F0694]
keywords: [causal attention, selected key, scatter add, grouped-query attention]

Read the centered key table using one scatter of weighted row masses minus the suffix read. Distinct winning positions are unnecessary.
-/
theorem keyRead (l h d b u : Fin n → R) (v : D → R) (p : Fin n → Fin n)
    (k : Fin n → D → R) :
    (∑ i, ∑ c, u i * v c * centered l h d b p k i c) =
    ∑ j, (scatter (fun i => u i * mass l h d b i) p j - pull l h d b u j) * dot v (k j) := by
  simp only [centered,mul_sub,sum_sub_distrib,sub_mul]
  rw [← gather p _ (fun j => dot v (k j)), ← valueRead]
  congr 1
  · refine sum_congr rfl fun i _ => ?_
    simp only [dot,mul_sum]
    exact sum_congr rfl fun c _ => by ring
  · refine sum_congr rfl fun i _ => ?_
    simp only [dot,mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun j _ => ?_
    exact sum_congr rfl fun c _ => by ring

end Coefficients

/--
id: F0696
from: [I0149, F0651, F0690, F0691]
keywords: [causal attention, score gap, selected key, quadratic sumcheck]

A packed read of differences against a selected score equals a contraction of queries with centered keys. The selection need not maximize the score for this algebraic identity.
-/
theorem gapRead {F D : Type*} [Field F] [Fintype D] (a b d : Pos m → F)
    (p : Pos m → Pos m) (q k : Pos m → D → F) :
    (∑ x : Slot m, packed a b d x *
      (dot (q (decode x).val.1) (k (p (decode x).val.1)) -
       dot (q (decode x).val.1) (k (decode x).val.2))) =
    ∑ i, ∑ c, q i c * centered (low a) (high a) (high d) b p k i c := by
  rw [allSlots a b d (fun i j => dot (q i) (k (p i)) - dot (q i) (k j))]
  have eq := Quotient.gap (coeff (low a) (high a) (high d) b)
    (fun _ => (1:F)) (fun _ => (1:F)) q k (fun i => dot (q i) (k (p i)))
  simp only [mul_one,one_mul,rowMass] at eq
  unfold dot at *
  rw [eq]
  refine sum_congr rfl fun i _ => ?_
  simp only [centered,mul_sub,sum_sub_distrib,sum_mul]
  congr 1
  exact sum_congr rfl fun c _ => by ring

/--
id: F0697
from: [I0149, F0687, F0688]
keywords: [causal attention, Qwen3-0.6B, triangular packing, slot count, tile padding]

For 448 heads at 1024 positions, count the slots and the raw bytes saved for one 16-bit array against square and 64-wide blocked layouts. This omits commitment padding and all extra witnesses.
-/
theorem cells :
    448 * (512*1024 + 512) = 235110400 ∧
    2 * (448 * 1024^2 - 235110400 : ℕ) = 469303296 ∧
    2 * (448 * (1024^2/2+1024*64) - 235110400 : ℕ) = 58261504 := by norm_num

end Akita.Readback
