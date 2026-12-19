import Akita.Q4Answer

/-! I0808. A segment of Definition 10.16 of Akita.
Each response law is uniform on the complete answer space.
The message following a response is unrestricted. -/
namespace Akita.Q4Segment
open Q4Answer Q4Question Q4Field Suffix
open scoped Q4Field
noncomputable section

structure Format where
  Start : Type
  n : ℕ
  first : 0<n
  Answer : Fin n → Type
  finite : ∀ i, Fintype (Answer i)
  Message : Fin n → Type
  fee : Fin n → ℕ
  cap : ∀ i, fee i≤232

attribute [instance] Format.finite
variable (s : Format)
abbrev Event (i : Fin s.n) := s.Answer i × s.Message i
structure Path where
  start : s.Start
  log : ∀ i, Event s i
abbrev Input (j : ℕ) := s.Start × ((i : Fin s.n) → i.val<j → Event s i)

variable {s} {W : Type}
def take (v : Path s) (j : ℕ) : Input s j := (v.start,fun i _ => v.log i)
structure Policy (s : Format) (W : Type) where
  goal : s.Start → W → Prop
  rule : (i : Fin s.n) → Input s i.val → W → Test (s.Answer i) (s.fee i)

variable (p : Policy s W) (v : Path s) (w : W)
def stage (i : Fin s.n) := p.rule i (take v i.val) w
def D (j : ℕ) := ¬p.goal v.start w ∧ ∀ i : Fin s.n, i.val<j →
  ¬(stage p v w i).bad (v.log i).1
def book : Book := fun q x => ∃ i, (stage p v w i).notes (v.log i).1 q x

/--
id: F6568
from: [I0808, F6565, F6566]
keywords: [complete reply, adaptive prefix, stage fee, fixed candidate]

The local price holds for every input even if no successful
continuation or opening ever exists.
-/
theorem price (i : Fin s.n) (x : Input s i.val) (a : Finset (s.Answer i))
    (bad : ∀ r ∈ a, (p.rule i x w).bad r) :
    bound (Q E) (s.fee i) a ∧ s.fee i≤232 :=
  ⟨(p.rule i x w).price a bad,s.cap i⟩

/--
id: F6569
from: [I0808, F6568]
keywords: [prefix determination, no future transcript, segment defect]

The defect is a function of the input of this stage.
The unused suffix in the argument type cannot affect it.
-/
theorem determined {u : Path s} {j : ℕ} (h : take v j=take u j) :
    D p v w j → D p u w j := by
  have same : v.start=u.start := congrArg Prod.fst h
  have eq (i : Fin s.n) (hi : i.val<j) : v.log i=u.log i :=
    congrArg (fun t : Input s j => t.2 i hi) h
  rintro ⟨d,f⟩
  refine ⟨same ▸ d,fun i hi => ?_⟩
  have old : take v i.val=take u i.val :=
    Prod.ext same (funext fun t => funext fun ht => eq t (lt_trans ht hi))
  have a := f i hi
  rw [stage,old,eq i hi] at a
  exact a

/--
id: F6570
from: [I0808, F6569]
keywords: [checkpoint input, fixed statement, start of defect]

A failed test depending only on the start and the candidate
sets the defect at the checkpoint.
-/
theorem beginAt (h : ¬p.goal v.start w) : D p v w 0 :=
  ⟨h,fun _ f => (Nat.not_lt_zero _ f).elim⟩

/--
id: F6571
from: [I0808, F6568, F6569, F6570]
keywords: [Definition 10.16, persistence, all next messages, no conditioning]

Outside the one local bad set, every next input preserves
the defect. No distribution is assumed for the next message.
-/
theorem persist (u : Path s) (i : Fin s.n)
    (eq : take v i.val=take u i.val) (d : D p v w i.val)
    (h : ¬(stage p v w i).bad (u.log i).1) : D p u w (i.val+1) := by
  obtain ⟨a,c⟩ := determined p v w eq d
  refine ⟨a,fun j hj => ?_⟩
  rcases (Nat.lt_succ_iff.mp hj).eq_or_lt with e|e
  · have r : j=i := Fin.ext e
    rw [r,stage,← eq]
    exact h
  exact c j e

/--
id: F6572
from: [I0808, F6565, F6571]
keywords: [checkpoint certificate, end of segment, clean path]

A certificate carrying the deterministic clean-path implication
forces the terminal defect bit to vanish.
-/
theorem finish (h : Safe (book p v w) → p.goal v.start w) : ¬D p v w s.n := by
  rintro ⟨bad,t⟩
  apply bad
  apply h
  intro q x r
  obtain ⟨i,hi⟩ := r
  exact (stage p v w i).clean _ (t i i.isLt) q x hi

end
end Akita.Q4Segment
