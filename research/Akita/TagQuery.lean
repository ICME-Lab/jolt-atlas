import Akita.TagDifference

/-! I0717. Lift incomparable products to centered field masks. -/
namespace Akita.TagQuery
open Finset TagDifference EdgePair MaskSource
open RoundTie (P)
noncomputable section
variable {B I U : Type} [DecidableEq B]

def tags (t : Site I → Finset B) (d : ℕ) :=
  0 < d ∧ (∀ p, (t p).card=d) ∧ ∀ p q, p≠q → ¬t p ⊆ t q
def response (t : Site I → Finset B) : Bits (U → Seed B) U I :=
  fun f u p => onBit (t p) (f u)

omit [DecidableEq B] in
/--
id: F5404
from: [I0717, E05141, E05144]
keywords: [distinct tags, uniform antichain, binomial coefficient, bit count]

Every site can use its own d-subset once the binomial count
covers the array.
-/
theorem plan [Fintype I] [Fintype B] (d : ℕ) (pos : 0<d)
    (fit : Fintype.card (Site I)≤(Fintype.card B).choose d) :
    ∃ t : Site I → Finset B, tags t d := by
  let T := (univ : Finset B).powersetCard d
  have enough : Fintype.card (Site I)≤Fintype.card ↥T := by
    simpa only [T,Fintype.card_coe,card_powersetCard,card_univ] using fit
  obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le enough
  have len (p) := (mem_powersetCard.mp (e p).2).2
  refine ⟨fun p => (e p).1,pos,len,?_⟩
  intro p q ne sub
  apply ne
  apply e.injective
  exact Subtype.ext (eq_of_subset_of_card_le sub (le_of_eq ((len q).trans (len p).symm)))

/--
id: F5405
from: [I0717, F5400, E05145]
keywords: [offset cancellation, finite sums, linearity, alternating differences]

The shifted read expands position by position in any commutative ring.
-/
theorem linear {R T : Type} [CommRing R] [Fintype T] (t : Finset B) (ne : t.Nonempty)
    (g : T → Finset B → R) (o : R) :
    diff t (fun w => (∑ p, g p w)-o)=∑ p, diff t (g p) := by
  obtain ⟨a,ha⟩ := ne
  have e := cancel t (fun _ => o) a ha (fun _ => rfl)
  unfold diff at *
  simp only [mul_sub,mul_sum,sum_sub_distrib,e,sub_zero]
  rw [sum_comm]

def cell (r : I → Sheet) (s : Site I → ℤ) (p : Site I) (z : Bool) :=
  (↑(half*(s p*spin z)) : ZMod P)*out (r p.1) p.2

/--
id: F5406
from: [I0714, I0717, F5385, F5390, E05145]
keywords: [field half, Boolean jump, signed unit, base field]

A one-bit jump has a unit multiplier whenever the input sign does.
-/
theorem jump (r : I → Sheet) (s : Site I → ℤ) (p : Site I) :
    cell r s p true-cell r s p false=(s p : ZMod P)*out (r p.1) p.2 := by
  simp only [cell,show spin true=1 by decide,show spin false= -1 by decide,
    Int.cast_mul,Int.cast_neg,Int.cast_one]
  linear_combination (s p : ZMod P)*out (r p.1) p.2 * (MaskSource.signs false).2

variable [Fintype I]
def query (r : I → Sheet) (s : Site I → ℤ) (t : Site I → Finset B)
    (o : ZMod P) (x : Seed B) := (∑ p, cell r s p (onBit (t p) x))-o

omit [DecidableEq B] in
/--
id: F5407
from: [I0716, I0717, F5375, F5390, E05145]
keywords: [product bits, exact read, independent slot, fixed offset]

Each slot is exactly one such query evaluated on its own seed.
-/
theorem same (r : I → Sheet) (s : Site I → ℤ) (t : Site I → Finset B)
    (o : U → ZMod P) (f : U → Seed B) (u : U) :
    query r s t (o u) (f u)=exactRead r (MaskSource.signed s (response t) f) u-o u := by
  rw [query,Fintype.sum_prod_type]
  rfl

/--
id: F5408
from: [I0717, F5401, F5403, F5405, F5406, E05141, E05145]
keywords: [antichain, signed extraction, shifted read, exact reconstruction]

The alternating combination of all subset flips isolates the
target with a sign determined by the initial bits and the site sign.
-/
theorem isolate [DecidableEq I] (r : I → Sheet) (s : Site I → ℤ) (t : Site I → Finset B)
    (d : ℕ) (ht : tags t d) (o : ZMod P) (x : Seed B) (p : Site I) :
    diff (t p) (fun w => query r s t o (TagDifference.flip w x)) =
      (↑(weight (holes (t p) x)*s p) : ZMod P)*out (r p.1) p.2 := by
  have ne : (t p).Nonempty := card_pos.mp (by rw [ht.2.1]; exact ht.1)
  unfold query
  rw [linear (t p) ne (fun q w => cell r s q (onBit (t q) (TagDifference.flip w x))) o,
    sum_eq_single_of_mem p (mem_univ _)]
  · rw [hit (t p) x ne (cell r s p),jump,Int.cast_mul,mul_assoc]
  · intro q _ h
    exact off _ _ x (ht.2.2 p q h.symm) (cell r s q)

end
end Akita.TagQuery
