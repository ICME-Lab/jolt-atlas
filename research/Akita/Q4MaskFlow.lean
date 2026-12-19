import Akita.Q4ScoreRead

/-! I0821. Record the stronger analytical loss as well as the
standard column implication in one book at one response. -/
namespace Akita.Q4MaskFlow
open Q4Field Q4Question Q4Answer Q4Program Q4Histogram Q4Masks
open scoped Q4Field Classical
noncomputable section
variable {n : ℕ} {W : Type} {b : Book} {w : W}

def empty : Forecast 1 := ⟨{Q4Fit.linear 0},by simp,by simp,by decide⟩
def marked (v : Input) (f : Forecast n) : Test E (min (3*n) 232) where
  bad := (Q4Masks.test v f).bad
  notes z q x := (Q4Masks.test v f).notes z q x ∨
    Only (issue (3*n) False (bad v f)) z q x
  price := by
    rw [min_eq_left (Q4Masks.price v f).1]
    exact (Q4Masks.test v f).price
  clean z h := by
    intro q x t
    rcases t with t|t
    · exact (Q4Masks.test v f).clean z h _ _ t
    cases t
    exact fun u => h u.2.1

def run (v : W → Input) (f : W → Forecast n) : Flow W E [draw E (3*n)] :=
  sample (3*n) (fun w => marked (v w) (f w)) .stop

/--
id: F6938
from: [I0821, F6508, F6852, F6853, F6877]
keywords: [same address, forecast, column implication, stronger bad set]

The one column response both supplies the old question and
excludes any forecast loss under a safe book. The two notes
share exactly one loss test and a single fee.
-/
theorem read {v : W → Input} {f : W → Forecast n} {z : E}
    (r : Gives b w (run v f) z) :
    Seen b 3 (Q4Lookup.stable (v w) → Valid (v w)) (Q4Bridge.Boundary (v w)) z ∧
    (Safe b → ¬ (Q4Masks.test (v w) (f w)).bad z) := by
  unfold run sample at r
  obtain ⟨a,_,u,t⟩ := r
  change z=a at t
  subst z
  have h : Seen b (3*n) False (bad (v w) (f w)) a := u _ _ (.inr .here)
  refine ⟨u _ _ (.inl .here),fun s e => ?_⟩
  exact s.read h e (Q4Masks.price (v w) (f w)).1 (fun _ => (Q4Masks.price (v w) (f w)).2)

/--
id: F6939
from: [I0821, F6852, F6938]
keywords: [column fee, fixed forecast size, verifier allowance]

Up to 77 prior cubics remain inside the author fee cap.
-/
theorem debit (h : n≤77) : bill [draw E (3*n)]=3*n := by
  change min (3*n) 232+0=_
  omega

end
end Akita.Q4MaskFlow
