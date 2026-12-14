import Akita.PackedResponse
import Akita.ChannelSlots
import Akita.PackedForest

/-! I0188. Exchange q high time blocks with q low channel indices.
The slot address stays public. The lane is an aligned pair of axes. -/
namespace Akita.SlotAxes
open Finset QuotientReads
variable {F : Type*} [Field F]

def index (q L d a e b : ℕ) := ((d*q+a)*q+e)*L+b

/--
id: F1164
from: [I0188, F0381]
keywords: [mixed radix, tensor permutation, inverse address]

An aligned physical slot and lane recover the original channel and time digits in the stated order.
-/
theorem inverse (q L d a e b : ℕ) (ha : a < q) (he : e < q) (hb : b < L) :
    let p := index q L d a e b
    (p%L, p/L%q, p/L/q%q, p/L/q/q) = (b,e,a,d) :=
  PackedResponse.packed q L q d a e b he hb ha

/--
id: F1165
from: [I0188]
keywords: [tensor permutation, capacity, tiled layout]

All addresses of the permuted rectangle stay in its original full capacity.
-/
theorem extent (q L D d a e b : ℕ)
    (hd : d < D) (ha : a < q) (he : e < q) (hb : b < L) :
    index q L d a e b < (D*q)*(q*L) := by
  have next (j n r i : ℕ) (hj : j < n) (hi : i < r) :
      j*r+i < n*r := by
    have h := Nat.mul_le_mul_right r (show j+1 ≤ n from hj)
    rw [Nat.succ_mul] at h
    omega
  rw [← Nat.mul_assoc]
  exact next _ _ _ _ (next _ _ _ _ (next _ _ _ _ hd ha) he) hb

/--
id: F1166
from: [I0188, F1164]
keywords: [tensor permutation, time axis, channel axis]

Rejoining the recovered digits returns the unpermuted time and channel indices.
-/
theorem address (q L d a e b : ℕ) (ha : a < q) (he : e < q) (hb : b < L) :
    let p := index q L d a e b
    let t := p/L/q%q * L + p%L
    let c := p/L/q/q * q + p/L%q
    (t,c) = (a*L+b,d*q+e) := by
  have h := inverse q L d a e b ha he hb
  simp only [Prod.mk.injEq] at h
  dsimp only
  rw [h.1,h.2.1,h.2.2.1,h.2.2.2]

/--
id: F1167
from: [I0188]
keywords: [finite sum, tiled layout, aligned block]

A long sum partitions into consecutive equal-sized blocks, including either zero dimension.
-/
theorem blocks (m n : ℕ) (f : ℕ → F) :
    (∑ i ∈ range (m*n), f i) = ∑ j ∈ range m, ∑ i ∈ range n, f (j*n+i) := by
  induction m with
  | zero => simp
  | succ m ih => rw [Nat.succ_mul, sum_range_add, ih, sum_range_succ]

/--
id: F1168
from: [I0188, F1167]
keywords: [channel projection, time projection, tiled layout]

Moving the outer time digit to the public slot preserves the entire weighted sum in channel and position order.
-/
theorem transpose (D q L : ℕ) (h : ℕ → ℕ → F) (A B : ℕ → F) :
    (∑ c ∈ range (D*q), ∑ t ∈ range (q*L), A c * B t * h c t) =
    ∑ d ∈ range D, ∑ a ∈ range q, ∑ e ∈ range q, ∑ b ∈ range L,
      A (d*q+e) * B (a*L+b) * h (d*q+e) (a*L+b) := by
  rw [blocks]
  refine sum_congr rfl fun d _ => ?_
  simp_rw [blocks q L]
  exact sum_comm

/--
id: F1169
from: [I0188, F0913, F0920]
keywords: [multilinear evaluation, separable coefficients, tensor permutation]

At the terminal lane point the tiled coefficient separates into one channel read and one time read with disjoint coordinates.
-/
theorem split (u v : List F) (A B : ℕ → F) :
    (∑ e ∈ range (2^v.length), ∑ b ∈ range (2^u.length),
      weight (u ++ v) (2^u.length*e+b) * (A e * B b)) =
      (∑ e ∈ range (2^v.length), weight v e * A e) *
      (∑ b ∈ range (2^u.length), weight u b * B b) := by
  rw [← ChannelSlots.separable]
  refine sum_congr rfl fun e _ => sum_congr rfl fun b hb => ?_
  rw [PackedForest.factorWeight _ _ _ _ (mem_range.mp hb),mul_comm (weight u b)]


end Akita.SlotAxes
