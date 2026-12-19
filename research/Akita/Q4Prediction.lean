import Akita.Q4Exposure

/-! I0814. Bound the loss of an arbitrary finite adaptive
digest history after fixing the coins of the other independent
oracles. A returned value can also mark a new preimage. -/
namespace Akita.Q4Prediction
open Finset
open scoped Classical
noncomputable section

inductive Steps (X : Type) (M : ℕ) : ℕ → ℕ → Type
  | done {d f : ℕ} : Steps X M d f
  | mark {d f : ℕ} (x : X) (next : Steps X M d f) : Steps X M d (f+1)
  | fresh {d f n : ℕ} (size : M≤n) (pos : 0<n)
      (v : Fin n ↪ X) (next : Fin n → Steps X M d f) : Steps X M (d+1) f

variable {X : Type} {d f M n : ℕ}
def units : {d f : ℕ} → Steps X M d f → Finset X → ℝ
  | _,_,.done,_ => 0
  | _,_,.mark x t,s => units t (insert x s)
  | _,_,.fresh (n:=n) _ _ v t,s =>
    (∑ i, if v i ∈ s then (M:ℝ) else units (t i) (insert (v i) s))/n

def fee (u d f : ℕ) := d*(u+f)+d.choose 2

/--
id: F6764
from: [I0814, F6760, F6761]
keywords: [fresh oracle, selected preimage, repeated output, future risk]

Each reservation moves at most one unit into the occupied
set. Every fresh draw also marks its output for later draws.
-/
theorem update (s : Finset X) (x : X) :
    fee (insert x s).card d f≤fee s.card d (f+1) ∧
    s.card+fee (insert x s).card d f≤fee s.card (d+1) f := by
  have u : fee (insert x s).card d f≤fee (s.card+1) d f :=
    Nat.add_le_add_right (Nat.mul_le_mul_left _ (Nat.add_le_add_right
      (card_insert_le _ _) _)) _
  refine ⟨u.trans_eq ?_,((Nat.add_le_add_left u _).trans (Nat.le_add_right _ f)).trans_eq ?_⟩
  · unfold fee
    ring
  unfold fee
  rw [Nat.choose_succ_succ,Nat.choose_one_right]
  ring

/--
id: F6765
from: [I0814, F6764]
keywords: [conditional probability, nonuniform support sizes, occupied labels]

The output distribution is uniform on an arbitrary injected
set with at least M elements. Charge in units of 1/M.
-/
theorem draw (s : Finset X) (size : M≤n) (pos : 0<n)
    (v : Fin n ↪ X) (z : Fin n → ℝ) (k : ℕ)
    (h : ∀ i, z i≤k) :
    (∑ i, if v i ∈ s then (M:ℝ) else z i)/n ≤ (s.card:ℝ)+k := by
  let a := univ.filter (fun i => v i ∈ s)
  have m : a.card≤s.card := card_le_card_of_injOn v
    (fun i hi => (mem_filter.mp hi).2) v.injective.injOn
  rw [div_le_iff₀ (by positivity)]
  have t : (∑ i, if v i ∈ s then (M:ℝ) else z i) ≤
      ∑ i, ((if v i ∈ s then (M:ℝ) else 0)+(k:ℝ)) := by
    refine sum_le_sum (fun i _ => ?_)
    split
    · exact le_add_of_nonneg_right (by positivity)
    rw [zero_add]
    exact h i
  apply t.trans
  rw [sum_add_distrib,← sum_filter,sum_const,sum_const,nsmul_eq_mul,nsmul_eq_mul,
    card_univ,Fintype.card_fin,add_mul,mul_comm (k:ℝ)]
  exact add_le_add (by exact_mod_cast (Nat.mul_le_mul m size)) le_rfl

/--
id: F6766
from: [I0814, F6763, F6764, F6765]
keywords: [adaptive digest history, first prediction hit, birthday probability]

One reservation per unresolved challenge suffices. The
number of digest positions read on a query is absent.
-/
theorem risk (t : Steps X M d f) (s : Finset X) :
    units t s≤(fee s.card d f:ℝ) := by
  induction t generalizing s with
  | done => rw [units];positivity
  | @mark d f x t ih =>
    rw [units]
    exact (ih (insert x s)).trans (by exact_mod_cast (update (d:=d) (f:=f) s x).1)
  | @fresh d f n size pos v t ih =>
    rw [units]
    have a (i) : units (t i) (insert (v i) s)≤(fee (s.card+1) d f:ℝ) := by
      apply (ih i _).trans
      exact_mod_cast (show fee (insert (v i) s).card d f≤fee (s.card+1) d f from
        Nat.add_le_add_right (Nat.mul_le_mul_left _ (Nat.add_le_add_right
          (card_insert_le _ _) _)) _)
    apply (draw s size pos v _ _ a).trans
    exact_mod_cast (show s.card+fee (s.card+1) d f≤fee s.card (d+1) f by
      unfold fee
      rw [Nat.choose_succ_succ,Nat.choose_one_right]
      exact (Nat.le_add_right _ f).trans_eq (by ring))

/--
id: F6767
from: [I0814, F6766]
keywords: [typed digest, arbitrary nesting, terminal receipt, uniform initial table]

The bound for an empty table permits the same budget for both
query types even when one logical call does both operations.
-/
theorem total (t : Steps X M n n) :
    units t ∅≤((n*n+n.choose 2:ℕ):ℝ) :=
  (risk t ∅).trans_eq (by simp only [fee,card_empty,zero_add])

end
end Akita.Q4Prediction
