import Akita.MultipleRoots

/-! I0178. Omit the pair level of a shifted product tree. Each chunk
of eight words belongs to a single block. Different chunks may have
unrelated shifts and the preceding endpoints must already be fixed. -/
namespace Akita.Checkpoint
open Finset ProductLeaves WeightedRound LowProjection
variable {F I : Type*} [Field F]

def pair (z : F) (a : F × F) := z*z - z*(a.1+a.2) + a.1*a.2

def restoreOne (z r : F) (a c : F × F) :=
  pair z a + r * delta z a c

/--
id: F1017
from: [I0178]
keywords: [shifted product, checkpoint, pair product]

The upward pass can multiply the two pairs of short words directly, with no stored pair layer.
-/
theorem upward (z : F) (a b : F × F) :
    pair z a * pair z b = prod z a * prod z b := by
  unfold pair prod
  ring

/--
id: F1018
from: [I0178]
keywords: [common shift, short integers, product difference]

The squared shift cancels within one block even when the linear terms do not.
-/
theorem cancel (z : F) (a c : F × F) :
    delta z a c = prod z c - prod z a := by
  unfold delta prod
  ring

/--
id: F1019
from: [I0178, F1018]
keywords: [checkpoint, affine fold, product difference]

One pair and its increment suffice to reconstruct an arbitrary folded pair product.
-/
theorem folded (z r : F) (a c : F × F) :
    restoreOne z r a c = mix r (prod z a) (prod z c) := by
  rw [restoreOne,cancel,mix]
  unfold pair prod
  ring

/--
id: F1020
from: [I0178, F0734, F1017, F1018, F1019]
keywords: [GKR, first weighted round, checkpoint, suffix coefficients]

For arbitrary block shifts, the curvature computed from short chunks resumes the original weighted relation at every challenge. The endpoint claims must use these same shifts and suffix weights.
-/
theorem resume (s : Finset I) (z w : I → F) (a b c d : I → F × F) (p q x r : F)
    (ha : p = ∑ i ∈ s, w i * (pair (z i) (a i) * pair (z i) (b i)))
    (hb : q = ∑ i ∈ s, w i * (pair (z i) (c i) * pair (z i) (d i))) :
    update x ((1-x)*p+x*q) (q-p)
      (∑ i ∈ s, w i * (delta (z i) (a i) (c i) * delta (z i) (b i) (d i))) r =
    ∑ i ∈ s, w i * (restoreOne (z i) r (a i) (c i) * restoreOne (z i) r (b i) (d i)) := by
  simp only [upward] at ha hb
  simp only [folded,cancel]
  exact scalarRound s w (fun i => prod (z i) (a i)) (fun i => prod (z i) (b i))
    (fun i => prod (z i) (c i)) (fun i => prod (z i) (d i)) p q x r ha hb

/--
id: F1021
from: [I0178]
keywords: [counterexample, shift boundary, product difference]

Crossing a block with a different shift can break the difference formula even on zero words.
-/
theorem boundary :
    let a : ℚ × ℚ := (0,0)
    delta 1 a a ≠ prod 2 a - prod 1 a := by
  norm_num [delta,prod]

/--
id: F1022
from: [I0178]
keywords: [block alignment, word address, shift selector]

If blocks have a multiple of eight words, every element of an aligned eight-word chunk has the same block address.
-/
theorem chunk (size j k : ℕ) (lo : k < 8) :
    (8*j+k)/(8*size) = j/size := by
  rw [← Nat.div_div_eq_div_mul]
  have e : (8*j+k)/8 = j := by omega
  rw [e]

def slots (n : ℕ) := ∑ j ∈ range n, 2^(j+1)

/--
id: F1023
from: [I0178]
keywords: [tree storage, internal nodes, geometric sum]

The non-root internal levels of a binary product tree with 2^(n+1) leaves use this many extension elements.
-/
theorem layers (n : ℕ) : slots n + 2 = 2^(n+1) := by
  induction n with
  | zero => decide
  | succ n ih =>
    rw [slots,sum_range_succ,← slots,add_right_comm,ih,pow_succ _ (n+1)]
    omega

/--
id: F1024
from: [I0178, F1023]
keywords: [time-space tradeoff, checkpoint, working set, peak payload]

With 16-byte extension elements and two-byte words, doubling the tree depth capacity by one bit while omitting the pair layer adds just one old word table at construction. The first fold fits after the upper levels have been released. This accounts for payload only.
-/
theorem payload (n : ℕ) :
    (2*2^(n+3)+16*slots (n+2)) + 2*2^(n+3) = 2*2^(n+4)+16*slots (n+2) ∧
    2^(n+2) ≤ slots (n+2) ∧
    2*2^(n+4)+16*slots (n+2) + 16*2^(n+3) = 2*2^(n+4)+16*slots (n+3) := by
  have a := layers (n+2)
  have b := layers (n+3)
  have c : 2 ≤ 2^(n+2) := Nat.le_self_pow (by omega) 2
  rw [pow_succ _ (n+3)] at b
  rw [pow_succ _ (n+3)]
  rw [pow_succ _ (n+2)] at a
  rw [pow_succ _ (n+2)] at b ⊢
  omega

/--
id: F1025
from: [I0178]
keywords: [Qwen3-0.6B, product forest, wire bytes, memory traffic]

The seven depth-27 calls preserve the large leaf count and save 70,096 arithmetic bytes. Two extra word passes read 3.5 GiB in total. The skipped pair table represents one GiB per invocation.
-/
theorem size :
    let before := 12 * PackedForest.fields 1 26 + 2 * MultipleRoots.joined 1 26
    let after := 6 * MultipleRoots.joined 1 27 + MultipleRoots.joined 2 27
    12*2^26 + 4*2^25 = 7*2^27 ∧
    (before-after)*16 = 70096 ∧
    (7*2^27*2*2 : ℕ) = 3758096384 ∧
    16*2^26 = 1073741824 ∧ (2*2^26 : ℕ) = 134217728 := by
  decide

end Akita.Checkpoint
