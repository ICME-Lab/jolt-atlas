import Akita.Q4Evidence

/-! I0813. One final comparison algorithm and the extractor's
own output relation. The kernel may have unbounded support. -/
namespace Akita.Q4Output
open Q4Evidence Q4Application Q4DoubleCut Q4System Q4Request Q4Semantics
open scoped Classical
noncomputable section

structure Law (A : Type) where
  pr : (A → Prop) → ℝ
  none : pr (fun _ => False)=0
  all : pr (fun _ => True)=1
  mono : ∀ a b, (∀ x, a x → b x) → pr a≤pr b
  union : ∀ a b, pr (fun x => a x ∨ b x)≤pr a+pr b

variable {k : ℕ} {r : Request} {m : Network k} {v : Mode}
  (c : Slot v r m) (i : c.p.f.Start)

inductive Out where
  | miss
  | binding (t : c.T)
  | witness (w : (scheme c).first.State) (h : Witness (scheme c) i w)

def failed : Out c i → Prop
  | .miss => True
  | _ => False

def result : Out c i → Option c.T
  | .miss => none
  | .binding t => some t
  | .witness w h =>
    if a : matchesModel c.p (c.p.model.decode w.1) then none
    else some (c.model c.p.modelRoot w.1 c.p.ref.state h.1.1 c.p.ref.valid a)

def exception : Out c i → Prop
  | .witness w _ => v=.head ∧ matchesModel c.p (c.p.model.decode w.1) ∧
      ¬stable c.p (c.p.trace.decode w.2) ∧ ¬correct c.p i
  | _ => False

/--
id: F6735
from: [I0813, F6578, F6585, F6734, E05773]
keywords: [extraction outcome, registered weight, actual comparison, dictionary]

On a false report, every outcome except a miss or a
matching but unstable original witness returns a concrete
witness of the binding relation under this algorithm.
-/
theorem split (bad : ¬correct c.p i) (o : Out c i) :
    failed c i o ∨ (result c i o).isSome=true ∨ exception c i o := by
  cases o with
  | miss => exact .inl trivial
  | binding t => exact .inr (.inl rfl)
  | witness w h =>
    right
    by_cases a : matchesModel c.p (c.p.model.decode w.1)
    · have e : ¬need c.p (c.p.trace.decode w.2) := fun n => bad (h.2 a n)
      obtain ⟨b,d⟩ := Classical.not_imp.mp e
      exact .inr ⟨c.tag.symm.trans b,a,d,bad⟩
    exact .inl (by simp only [result,dif_neg a,Option.isSome_some])

variable (μ : Law (Out c i))
def missing := μ.pr (failed c i)
def found := μ.pr fun o => (result c i o).isSome=true
def unclear := μ.pr (exception c i)

/--
id: F6736
from: [I0813, F6735]
keywords: [knowledge error, extractor kernel, probability of a comparison]

There is no finite bound on the extractor's number of
reruns in this inequality. Its randomness is inside the law.
-/
theorem cover (bad : ¬correct c.p i) :
    1≤missing c i μ+(found c i μ+unclear c i μ) := by
  rw [← μ.all]
  exact (μ.mono _ _ (fun o _ => split c i bad o)).trans
    ((μ.union _ _).trans (add_le_add le_rfl (μ.union _ _)))

/--
id: F6737
from: [I0813, F6692, F6735]
keywords: [revised mode, empty event, no stable label assumption]

This event has zero probability even conditional on a
particular accepted proof and its complete oracle history.
-/
theorem zero (h : v=.revised) : unclear c i μ=0 := by
  have g : exception c i=(fun _ => False) := by
    funext o
    apply propext
    cases o with
    | miss | binding => exact Iff.rfl
    | witness w a =>
      refine iff_false_intro fun u => ?_
      have b := u.1
      rw [h] at b
      contradiction
  rw [unclear,g,μ.none]

/--
id: F6738
from: [I0813, F6736]
keywords: [component probabilities, positive costs, extractor coins]

All three components are nonnegative on arbitrary reports.
-/
theorem positive : 0≤missing c i μ ∧ 0≤found c i μ ∧ 0≤unclear c i μ := by
  have pos (a) : 0≤μ.pr a := μ.none.ge.trans (μ.mono _ _ fun _ f => f.elim)
  exact ⟨pos _,pos _,pos _⟩

end
end Akita.Q4Output
