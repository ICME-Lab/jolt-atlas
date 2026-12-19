import Akita.Q4Untouched

/-! I0809. Access to the independent low bits can be adaptive.
Fix all other coins. The output determines a finite key set to
be checked, with zero or more of its members already visited. -/
namespace Akita.Q4Play
open Q4Untouched Suffix Finset
open scoped Classical
noncomputable section
variable {A Z : Type}

inductive Run (A : Type) where
  | done (guards : Finset A)
  | ask (address : A) (next : Fin 4 → Run A)

abbrev Table (A : Type) := A → Fin 4
def trace : Run A → Table A → Finset A × Finset A
  | .done g, _ => (∅,g)
  | .ask a f, x =>
    let t := trace (f (x a)) x
    (insert a t.1,t.2)

/--
id: F6602
from: [I0809, F6600, E05745]
keywords: [decision tree, adaptive query, repeated query, output guards]

Changing arbitrary answers outside the visited set preserves
the whole visited set and the guard set of the returned packet.
-/
theorem replay (p : Run A) (x y : Table A)
    (h : ∀ a ∈ (trace p x).1, x a=y a) : trace p x=trace p y := by
  induction p with
  | done => rfl
  | ask a f ih =>
    simp only [trace] at h ⊢
    have e := h a (mem_insert_self ..)
    rw [← e,ih (x a) (fun b hb => h _ (mem_insert_of_mem hb))]

def pick (s : Finset A) : Option (Keys A 351) :=
  if h : Nonempty (Fin 351 ↪ ↥s) then
    some (h.some.trans (Function.Embedding.subtype (· ∈ s))) else none

variable (p : Z → Run A)
def seen (x : Tape A Z) := (trace (p x.1) x.2).1
def eligible (x : Tape A Z) := (trace (p x.1) x.2).2
def later (x : Tape A Z) := pick (eligible p x \ seen p x)

/--
id: F6603
from: [I0809, F6602]
keywords: [first two bits, packet-selected keys, unchanged selection]

A fixed choice of untouched guards needs no information about
the bits that the verifier will check at these addresses.
-/
theorem fixed : Fixed (seen p) (later p) := by
  rintro ⟨z,x⟩ ⟨w,y⟩ e h
  change z=w at e
  subst w
  simp only [later,eligible,seen,replay (p z) x y h]

/--
id: F6604
from: [I0809, F6598, F6603]
keywords: [391 mandatory guards, 40 cheap queries, set difference]

The guard count alone supplies all the untouched passes
required on the discarded successful paths.
-/
theorem passes (x : Tape A Z) (n : 391≤(eligible p x).card)
    (m : (seen p x).card<41) (g : ∀ a ∈ eligible p x, x.2 a=0) :
    Paid (seen p) (later p) x := by
  let s := eligible p x \ seen p x
  have c : Fintype.card (Fin 351)≤Fintype.card ↥s := by
    rw [Fintype.card_fin,Fintype.card_coe]
    exact le_trans (show 351≤(eligible p x).card-(seen p x).card by omega)
      (le_card_sdiff _ _)
  have h : Nonempty (Fin 351 ↪ ↥s) := Function.Embedding.nonempty_of_card_le c
  unfold Paid later pick
  rw [dif_pos h]
  refine ⟨_,rfl,fun i => ?_⟩
  have z := mem_sdiff.mp (h.some i).property
  exact ⟨z.2,g _ z.1⟩

set_option exponentiation.threshold 2048 in
/--
id: F6605
from: [I0809, F6598, F6601, F6603, F6604]
keywords: [702 residual bits, arbitrary adaptive prover, rare short success]

The distribution here is a finite product. Other independent
randomness may instead be fixed and averaged afterwards.
-/
theorem short [Fintype A] [Fintype Z] (s : Finset (Tape A Z))
    (h : ∀ x ∈ s, 391≤(eligible p x).card ∧ (seen p x).card<41 ∧
      ∀ a ∈ eligible p x, x.2 a=0) : bound (2^702) 1 s := by
  rw [← (Q4Folds.total .revised).2.2.2]
  apply count _ _ (fixed p)
  intro x hx
  obtain ⟨n,m,g⟩ := h x hx
  exact passes p x n m g

end
end Akita.Q4Play
