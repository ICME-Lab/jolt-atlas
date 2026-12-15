import Akita.DeviceLevel
import Akita.ShiftWork

/-! I0203. Algebra of a cyclic column reduction and a strided
least-hit scan. The concurrent bounds below are assumptions on a
completed search, independent of the rate at which updates propagate. -/
namespace Akita.DuplexWork
variable {M S : Type*} [AddCommMonoid M] {n b step limit : ℕ}

def two (v : Fin 5 → M) (i : Fin 5) := v i + v (i + 1)

/--
id: F1344
from: [I0203]
keywords: [Keccak, warp shuffle, column parity, cyclic sum]

Two translated pairs and a fifth word give the full five-word column sum in any additive commutative monoid.
-/
theorem parity (v : Fin 5 → M) (i : Fin 5) :
    two v i + two v (i + 2) + v (i + 4) = ∑ j, v j := by
  rw [← Equiv.sum_comp (Equiv.addLeft i) v]
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Equiv.coe_addLeft, add_zero, two]
  change v i + v (i+1) + (v (i+2) + v (i+2+1)) + v (i+4) =
    v i + (v (i+1) + (v (i+2) + (v (i+3) + v (i+4))))
  rw [add_assoc i, show (2:Fin 5) + 1 = 3 by decide]
  simp only [add_assoc]

/--
id: F1345
from: [I0203]
keywords: [Keccak, iteration, state transition]

Pointwise equal round updates remain equal under any fixed number of iterations.
-/
theorem rounds (slow fast : S → S) (agree : ∀ s, fast s = slow s) (s : S) (k : ℕ) :
    fast^[k] s = slow^[k] s := by
  rw [funext agree]

/--
id: F1346
from: [I0203]
keywords: [CUDA, grid stride, nonce coverage]

For a positive stride every natural nonce has exactly one owner and iteration.
-/
theorem owner (h : 0 < step) (x : ℕ) :
    ∃! p : ℕ × ℕ, p.1 < step ∧ p.1 + step * p.2 = x := by
  refine ⟨(x%step,x/step), ⟨Nat.mod_lt _ h,Nat.mod_add_div ..⟩, ?_⟩
  rintro ⟨i,k⟩ ⟨hi,rfl⟩
  simp only [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hi,
    Nat.add_mul_div_left _ _ h, Nat.div_eq_of_lt hi, zero_add]

def first (hit : ℕ → Prop) (limit best : ℕ) :=
  best ≤ limit ∧ (best < limit → hit best) ∧ ∀ x < limit, hit x → best ≤ x

def checked (hit : ℕ → Prop) (step limit best i : ℕ) :=
  ∃ k, (∀ j < k, i + step*j < limit → ¬ hit (i + step*j)) ∧
    (limit ≤ i + step*k ∨ ∃ old, best ≤ old ∧ old ≤ i + step*k)

/--
id: F1347
from: [I0203, F1346]
keywords: [atomic minimum, pruning, stale read]

A search with checked prefixes and possibly stale upper bounds at each stop cannot miss a hit below the final bound.
-/
theorem noEarlier {hit : ℕ → Prop} (hs : 0 < step)
    (done : ∀ i < step, checked hit step limit b i) (x : ℕ)
    (hx : x < limit) (good : hit x) : b ≤ x := by
  obtain ⟨⟨i,j⟩,⟨hi,rfl⟩,_⟩ := owner hs x
  obtain ⟨k,early,stop⟩ := done i hi
  rcases lt_or_ge j k with hj|hj
  · exact False.elim (early j hj hx good)
  have le := Nat.add_le_add_left (Nat.mul_le_mul_left step hj) i
  rcases stop with past | ⟨old,bound,prune⟩
  · exact False.elim ((not_le.mpr hx) (past.trans le))
  · exact bound.trans (prune.trans le)

/--
id: F1348
from: [I0203, F1347]
keywords: [least nonce, proof of work, strided search]

If each lane finishes as specified and the final bound is a hit or the sentinel, it is the canonical minimum.
-/
theorem minimum {hit : ℕ → Prop} (hs : 0 < step)
    (done : ∀ i < step, checked hit step limit b i)
    (range : b ≤ limit) (valid : b < limit → hit b) :
    first hit limit b := ⟨range,valid,noEarlier hs done⟩

/--
id: F1349
from: [I0203]
keywords: [grinding, finite cap, failure]

The minimum is the exclusive upper limit exactly when every candidate fails.
-/
theorem exhausted {hit : ℕ → Prop} (h : first hit limit b) :
    b = limit ↔ ∀ x < limit, ¬ hit x := by
  constructor
  · intro eq x lt hitx
    exact (not_le.mpr lt) (eq ▸ h.2.2 x lt hitx)
  · intro no
    exact h.1.eq_or_lt.resolve_right fun lt => no b lt (h.2.1 lt)

/--
id: F1350
from: [I0203]
keywords: [deterministic search, least valid nonce]

Two minima for the same hit predicate and cap are equal.
-/
theorem same {hit : ℕ → Prop}
    (h : first hit limit b) (g : first hit limit n) : b = n := by
  apply le_antisymm
  · rcases g.1.eq_or_lt with e|lt
    · exact e.symm ▸ h.1
    · exact h.2.2 n lt (g.2.1 lt)
  · rcases h.1.eq_or_lt with e|lt
    · exact e.symm ▸ g.1
    · exact g.2.2 b lt (h.2.1 lt)

/--
id: F1351
from: [I0203, F1350]
keywords: [Spongefish, work word, proof compatibility]

Two completed least-hit searches have the same deterministic nonce encoding and continuation.
-/
theorem compatible {hit : ℕ → Prop} (wire : ℕ → S)
    (h : first hit limit b) (g : first hit limit n) :
    wire b = wire n := congrArg wire (same h g)

/--
id: F1352
from: [I0203]
keywords: [nonce limit, integer overflow, GPU stride]

For a price at most 28 and stride at most 2²⁴, even the last active increment is safely below 2⁶⁴.
-/
theorem increments (w x s : ℕ) (price : w ≤ 28) (active : x < 2^(w+7))
    (stride : s ≤ 2^24) : x+s < 2^64 := by
  have cap : 2^(w+7) ≤ (2:ℕ)^35 := Nat.pow_le_pow_right (by decide) (by omega)
  omega

end Akita.DuplexWork
