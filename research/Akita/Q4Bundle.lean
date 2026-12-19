import Akita.Q4Compressed

/-! I0815. A call can return all streams belonging to one
fold level and nonce. The work word is an independent
auxiliary value. Each attempted key counts on first use. -/
namespace Akita.Q4Bundle
open Q4Guarded Q4Tape Finset Suffix
open scoped Classical
noncomputable section

abbrev Level := Fin 8
def bits : Level → ℕ := ![11,8,7,5,3,4,4,3]
def width : Level → ℕ := ![1152,298,68,30,13,16,11,7]

/--
id: F6781
from: [I0815, F6596, O0419, E05786]
keywords: [fold guard, live blocks, vector price, full nonce]

These levels use at most 13/8 indexed units per first
word in expectation. The width is the count of live blocks.
-/
theorem sizes : List.ofFn width=Q4Folds.blocks ∧
    ∀ i, bits i≤64 ∧ width i≤1152 ∧ 8*width i≤13*2^bits i := by
  refine ⟨by decide,?_⟩
  intro i
  fin_cases i <;> decide

inductive Trace (K : Type)
  | done
  | read (k : K) (next : Work → Trace K)

variable {K R Ω : Type}
def asked : Trace K → (K → Work) → Finset K
  | .done,_ => ∅
  | .read k g,x => insert k (asked (g (x k)) x)

/--
id: F6782
from: [I0815, F6602, F6781]
keywords: [first exposure, changing a guard, adaptive reads, complete vector]

The *fact of a first probe* at a key is unchanged when
changing that word. Later queries can depend on the result.
-/
theorem predictable (t : Trace K) (x y : K → Work) (k : K)
    (e : ∀ j, j≠k → x j=y j) : k ∈ asked t x ↔ k ∈ asked t y := by
  induction t with
  | done => exact Iff.rfl
  | read i a ih =>
    by_cases h : i=k
    · subst k
      exact iff_of_true (mem_insert_self ..) (mem_insert_self ..)
    rw [asked,asked,e _ h,mem_insert,mem_insert,ih]

variable (z : Ω ≃ R × (K → Work)) (t : R → Trace K)
def probe (x : Ω) := asked (t (z x).1) (z x).2

def draw (k : K) : Draw Ω Work where
  get x := (z x).2 k
  put x u := z.symm ((z x).1,Function.update (z x).2 k u)
  read x u := by simp
  undo x u := by simp [Function.update_idem,Function.update_eq_self]

/--
id: F6783
from: [I0815, F5891, F6782]
keywords: [work word, fixed membership, first probe, product tape]

All other responses, including private replacements on
failed words, can be fixed before exposing the work table.
-/
theorem stable (k : K) : Fixed (draw z k) (fun x => k ∈ probe z t x) := by
  intro x u
  simp only [probe,draw,Equiv.apply_symm_apply]
  exact propext (predictable _ _ _ _ fun _ e => Function.update_of_ne e ..)

end
end Akita.Q4Bundle
