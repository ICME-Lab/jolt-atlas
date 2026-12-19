import Akita.Q4Forecast

/-! I0818. Use a lumped upper allowance on the verifier's
visits. The author's indexed addresses still pay a full
unit apiece on the paths that reach their full keys. -/
namespace Akita.Q4VerifierCredit
open Q4Folds Q4Guarded Q4Ledger Q4System Q4Forward Q4Visits Finset
open scoped Classical
noncomputable section
set_option maxRecDepth 4096
set_option exponentiation.threshold 256

/--
id: F6865
from: [I0818, F6595, F6596, F6693, E05805]
keywords: [model family, unfiltered support, indexed address, exact debit]

Use only the first unfiltered 128-dimensional model group.
Even with every one of its 512 addresses fresh it needs at
most 171 field units in the verifier allowance.
-/
theorem group :
    Q4Carriers.m.blocks=512 ∧ Q4Carriers.m.challenge=128 ∧
    raw 128 31 0=large ∧ 3*denom≤large ∧
    (512:ℝ)*denom/large≤171 := by
  refine ⟨by decide,by decide,populations.2.1,by decide,?_⟩
  rw [div_le_iff₀ (by unfold large;positivity)]
  exact_mod_cast (by decide : 512*denom≤171*large)

def amount := 9240

/--
id: F6866
from: [I0818, F6426, F6596, F6598, F6852, F6865]
keywords: [verification slack, 77 masks, original packet, maximum price]

Replace three by 231 at the column and replace 512 by 171
in the indexed part. Every other upper charge is unchanged.
-/
theorem fit {n : ℕ} (t : n≤77) :
    completion .head-3+3*n+2+(Q4Folds.cap-512+171)≤amount ∧
    amount≤completion .head+2+Q4Folds.cap ∧ amount≤231*41 := by
  rw [(debit .head).1,shape.2.2.2.2.2.1]
  unfold amount
  omega

variable {X : Type} (u m : Finset X) (fee : X → ℕ) (e : m ⊆ u)
  (a : ∀ i ∈ u, fee i≤232) (b : ∀ i ∈ m, fee i≤1)

def price : Option X → ℕ
  | none => amount
  | some i => fee i

def ticket (X : Type) : X ↪ Option X := ⟨some,fun _ _ h => Option.some.inj h⟩
def ledger (e : m ⊆ u) (a : ∀ i ∈ u, fee i≤232) (b : ∀ i ∈ m, fee i≤1) :
    Charges .head (price fee) where
  sent := u.map (ticket X)
  cheap := m.map (ticket X)
  expand := {none}
  replay := {none}
  earlier := map_subset_map.mpr e
  max := by
    intro i h
    obtain ⟨j,k,rfl⟩ := mem_map.mp h
    exact a _ k
  low := by
    intro i h
    obtain ⟨j,k,rfl⟩ := mem_map.mp h
    exact b _ k
  shared := by exact Subset.rfl
  debit := by
    rw [sum_singleton]
    exact (fit (n:=77) le_rfl).2.1

/--
id: F6867
from: [I0818, F6607, F6772, F6773, F6866]
keywords: [lump sum, expansion, shared verification, original address budget]

The set of author addresses is unchanged up to injection.
An additional disjoint ticket pays the whole verifier on
long runs, even when some fees overlap with the author.
-/
theorem bill :
    charge (history (ledger u m fee e a b))=
      (∑ i ∈ u, fee i)+(if m.card<41 then 0 else amount) ∧
    charge (history (ledger u m fee e a b))≤232*u.card := by
  refine ⟨?_,?_⟩
  · letI : DecidableEq (Option X) := fun a b => Classical.propDecidable (a=b)
    have h : (none : Option X) ∉ u.map (ticket X) := by simp [ticket]
    unfold charge history final ledger
    simp only [card_map,union_idempotent]
    split
    · rw [union_empty,add_zero,sum_map]
      rfl
    rw [union_comm,singleton_union,sum_insert h,sum_map,add_comm]
    rfl
  have t := affordable (ledger u m fee e a b)
  simpa only [ledger,card_map] using t

end
end Akita.Q4VerifierCredit
