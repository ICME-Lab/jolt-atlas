import Akita.Q4DirectCharge

/-! I0817. Run the histogram retry first and the trace retry
second. The original path in the ordinary output is common
to both tests. -/
namespace Akita.Q4KeepPath
open Q4Reference Q4DirectCharge Q4VisitLaw Q4Guarded Finset
open scoped Classical
noncomputable section

structure Cut (Ω Y : Type) where
  B : Type
  W : Type
  A : Type
  fw : Fintype W
  fa : Fintype A
  split : Split Ω B
  cand : Y → W
  visit : A → Visit Ω B W
  dirty : Ω → Y → Prop

attribute [instance] Cut.fw Cut.fa
variable {Ω Y : Type} [Fintype Y] (p : Law Ω Y) (l h : Cut Ω Y)

def ready := Covered p l.split l.cand l.visit l.dirty
def retry := keep p l.split l.cand
def debit (l : Cut Ω Y) := bill l.visit
def both := retry (retry p l) h
def bad (l h : Cut Ω Y) (x : Ω) (y : Y) := l.dirty x y ∨ h.dirty x y

/--
id: F6841
from: [I0817, F6834, F6839]
keywords: [two independent retries, failure union, original transcript]

A later retry cannot introduce any ordinary certificate that
could not have been returned before it. A charge valid before
that retry still covers the retained paths.
-/
theorem merge (e : ready p h) : ready (retry p l) h ∧
    ∀ x, loss (both p l h) (bad l h) x≤
      loss (retry p l) l.dirty x+loss (both p l h) h.dirty x := by
  refine ⟨fun x y m a => e x y (m.trans_le ((subset _ _ _ _).2 _)) a,?_⟩
  intro x
  unfold loss
  rw [← sum_add_distrib]
  refine sum_le_sum fun y _ => ?_
  have a : (both p l h).ordinary x y≤(retry p l).ordinary x y :=
    (subset _ _ _ x).2 _
  have b := (retry p l).nn x y
  unfold bad
  by_cases j : l.dirty x y <;> by_cases k : h.dirty x y <;> simp [j,k,b,a]

variable [Fintype Ω]

/--
id: F6842
from: [I0817, F6579, F6840, F6841]
keywords: [checkpoint theorem, local price, two segments, surviving bad path]

The first retry charges histogram visits. The second retry
uses the already modified child distribution. Neither needs
a uniform bound over later choices of the histogram.
-/
theorem combined (a : ready p l) (b : ready p h) :
    (∑ x, loss (both p l h) (bad l h) x)*denom≤
      ∑ x, ((debit l x:ℝ)+debit h x) := by
  obtain ⟨c,e⟩ := merge p l h b
  apply (mul_le_mul_of_nonneg_right (sum_le_sum fun x _ => e x)
    (by positivity : (0:ℝ)≤denom)).trans
  rw [sum_add_distrib,add_mul,sum_add_distrib]
  exact add_le_add (direct p _ _ _ _ a) (direct (retry p l) _ _ _ _ c)

/--
id: F6843
from: [I0817, F6834, F6842]
keywords: [original extraction price, suffix miss, direct application, final probability]

Include misses of the earlier suffix algorithm. On projection
to the analysis output, only these and retained bad paths
contribute to missed extraction.
-/
theorem total (a : ready p l) (b : ready p h) (accept suffix : Ω → ℝ)
    (e : (∑ x, (accept x-p.success x))*denom≤∑ x, suffix x) :
    (∑ x, ((accept x-(both p l h).success x)+loss (both p l h) (bad l h) x))*denom≤
      ∑ x, (suffix x+((debit l x:ℝ)+debit h x)) := by
  rw [sum_add_distrib,add_mul,sum_add_distrib]
  exact add_le_add e (combined p l h a b)

end
end Akita.Q4KeepPath
