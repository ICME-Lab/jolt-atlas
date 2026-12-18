import Akita.FirstFault

/-! I0785. Finite backward implications along an interactive verifier.
Allow any suffix in the successful event. Freshness here is proved
by exchanging one block, not by conditioning on success. -/
namespace Akita.Q4Tape
open Finset Suffix
open scoped Classical
noncomputable section

structure Draw (Ω A : Type*) where
  get : Ω → A
  put : Ω → A → Ω
  read : ∀ w a, get (put w a)=a
  undo : ∀ w a, put (put w a) (get w)=w

variable {Ω A B : Type*} {q d k n : ℕ}
def Fixed (x : Draw Ω A) (f : Ω → B) := ∀ w a, f (x.put w a)=f w

def flip (x : Draw Ω A) : Ω × A ≃ Ω × A where
  toFun w := (x.put w.1 w.2,x.get w.1)
  invFun w := (x.put w.1 w.2,x.get w.1)
  left_inv _ := Prod.ext (x.undo _ _) (x.read _ _)
  right_inv _ := Prod.ext (x.undo _ _) (x.read _ _)

def block (e : Ω ≃ B × A) : Draw Ω A where
  get w := (e w).2
  put w a := e.symm ((e w).1,a)
  read w a := by simp
  undo w a := by simp

variable [Fintype Ω]

def fails (p r : Ω → Prop) := univ.filter fun w => p w ∧ ¬r w

def Cost (q d : ℕ) (p r : Ω → Prop) : Prop := bound q d (fails p r)

variable {p r s t : Ω → Prop}

/--
id: F5891
from: [I0785, E05537, F4011]
keywords: [finite tape, resampling, exchange, conditional loss, interactive challenge]

If for every fixed exterior only d/q of the choices of a block
allow p without r, the same loss bounds the full tape. The suffix
is arbitrary inside each implication.
-/
theorem exchange [Fintype A] [Nonempty A] (x : Draw Ω A)
    (each : ∀ w (u : Finset A), (∀ a ∈ u, p (x.put w a) ∧ ¬r (x.put w a)) → bound q d u) :
    Cost q d p r := by
  let bad := fails p r
  let ss := fun w => univ.filter fun a => x.put w a ∈ bad
  have localCost (w : Ω) : (ss w).card*q≤d*Fintype.card A := by
    apply each w
    exact fun a h => (mem_filter.mp (mem_filter.mp h).2).2
  have tally : (∑ w, (ss w).card)=bad.card * Fintype.card A := by
    have pair : ((univ : Finset Ω).sigma ss).card = (bad ×ˢ (univ : Finset A)).card := by
      refine card_bij (fun z _ => flip x (z.1,z.2)) ?_ ?_ ?_
      · intro z h
        exact mem_product.mpr ⟨(mem_filter.mp (mem_sigma.mp h).2).2,mem_univ _⟩
      · intro i _ j _ h
        have e := (flip x).injective h
        cases i; cases j
        simp_all only [Prod.mk.injEq]
      · intro z hz
        refine ⟨⟨x.put z.1 z.2,x.get z.1⟩,mem_sigma.mpr ⟨mem_univ _,mem_filter.mpr ⟨mem_univ _,?_⟩⟩,?_⟩
        · simp only [x.undo]
          exact (mem_product.mp hz).1
        · exact (flip x).apply_symm_apply z
    simpa only [card_sigma,card_product,card_univ] using pair
  have h := sum_le_sum (s:=univ) fun w _ => localCost w
  rw [← sum_mul,tally,sum_const,card_univ,smul_eq_mul] at h
  unfold Cost bound
  apply le_of_mul_le_mul_right _ (Fintype.card_pos (α:=A))
  change bad.card*q*Fintype.card A≤_
  convert h using 1 <;> ring

/--
id: F5892
from: [I0785, F5891]
keywords: [trial, fresh scalar, challenge, local root count]

A scalar root count on each exchanged tape gives a local price.
-/
theorem scalar [Fintype A] [Nonempty A] (x : Draw Ω A)
    (each : ∀ w (u : Finset A), (∀ a ∈ u, p (x.put w a) ∧ ¬r (x.put w a)) →
      u.card ≤ d) : Cost (Fintype.card A) d p r := by
  apply exchange x
  exact fun w u f => Nat.mul_le_mul_right _ (each w u f)

/--
id: F5893
from: [I0785, E05537]
keywords: [zero cost, deterministic implication, pointwise check]

An unconditional implication costs zero.
-/
theorem sure (h : ∀ w, p w → r w) : Cost q 0 p r := by
  have empty : fails p r=∅ := by
    apply eq_empty_of_forall_notMem
    intro w hw
    have a := (mem_filter.mp hw).2
    exact a.2 (h _ a.1)
  simp [Cost,bound,empty]

/--
id: F5894
from: [I0785, E05537]
keywords: [monotonicity, backward implication, adaptive suffix, residual]

Domination only needs inclusion of the failure sets. Earlier
obligations and later acceptance may be carried unchanged.
-/
theorem Cost.map (h : Cost q d p r)
    (sub : ∀ w, s w → ¬t w → p w ∧ ¬r w) : Cost q d s t := by
  have inc : fails s t ⊆ fails p r := by
    intro w hw
    obtain ⟨a,b,c⟩ := mem_filter.mp hw
    exact mem_filter.mpr ⟨a,sub _ b c⟩
  exact (Nat.mul_le_mul_right _ (card_le_card inc)).trans h

/--
id: F5895
from: [I0785, F5894]
keywords: [composition, additive charge, finite tape, union bound]

The reasons for loss at two stages can be dependent.
-/
theorem Cost.chain (h : Cost q d p r) (g : Cost q k r s) : Cost q (d+k) p s := by
  have inc : fails p s ⊆ fails p r ∪ fails r s := by
    intro w hw
    obtain ⟨a,b,c⟩ := mem_filter.mp hw
    by_cases m : r w
    · exact mem_union_right _ (mem_filter.mpr ⟨a,m,c⟩)
    · exact mem_union_left _ (mem_filter.mpr ⟨a,b,m⟩)
  have count := (card_le_card inc).trans (card_union_le _ _)
  refine (Nat.mul_le_mul_right _ count).trans ?_
  rw [add_mul,add_mul]
  exact Nat.add_le_add h g

/--
id: F5896
from: [I0785, F5894, F5895]
keywords: [common test, simultaneous implications, shared verifier]

Both conclusions may be needed to interpret the same check.
-/
theorem Cost.both (h : Cost q d p r) (g : Cost q k p s) :
    Cost q (d+k) p (fun w => r w ∧ s w) := by
  refine (show Cost q d p (fun w => p w ∧ r w) from h.map
    (fun _ a b => ⟨a,fun e => b ⟨a,e⟩⟩)).chain ?_
  exact g.map fun _ a b => ⟨a.1,fun e => b ⟨a.2,e⟩⟩

/--
id: F5897
from: [I0785, F5895]
keywords: [iterated implication, sumcheck, accumulated price]

Propagate the final equality through any fixed number of rounds,
including rounds with an empty set of passing continuations.
-/
theorem walk (d : ℕ → ℕ) (v : ℕ → Ω → Prop)
    (step : ∀ i<n, Cost q (d i) (v (i+1)) (v i)) :
    Cost q (∑ i ∈ range n, d i) (v n) (v 0) := by
  induction n with
  | zero => simpa using sure (q:=q) (p:=v 0) (r:=v 0) (fun _ h => h)
  | succ n ih =>
    rw [sum_range_succ,add_comm]
    exact (step n (by omega)).chain (ih fun i hi => step i (by omega))

end
end Akita.Q4Tape
