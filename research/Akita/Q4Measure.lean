import Akita.Q4Overhead

/-! I0812. Transfer the exact address inequality under admission.
No ordinary or indexed key is visited on a rejected trial. -/
namespace Akita.Q4Measure
open Q4Admission Q4Overhead Q4Visits Q4ProjectWork Q4Guarded Finset Suffix
open scoped Classical
noncomputable section
set_option exponentiation.threshold 2048
variable {X Y : Type} [Fintype X] [Fintype Y] (l : X ↪ Y) (h : X → ℕ) (k : Y → ℕ)

/--
id: F6724
from: [I0812, F6607, F6718]
keywords: [padded measure, weighted address, zero charge, admission]

Before dividing by the number of trials, charge is preserved
exactly on admitted tapes. No query-count independence is needed.
-/
theorem sums (ok : ∀ x, k (l x)=h x)
    (none : ∀ y, (¬∃ x, l x=y) → k y=0) : (∑ y, k y)=∑ x, h x := by
  have v : univ.map l ⊆ univ := subset_univ _
  rw [← sum_subset v (by
    intro i _ hi
    apply none
    rintro ⟨x,rfl⟩
    exact hi (mem_map.mpr ⟨x,mem_univ _,rfl⟩)),sum_map]
  exact sum_congr rfl fun x _ => ok x

/--
id: F6725
from: [I0812, F6610, F6723, F6724]
keywords: [comparison transfer, original event, uncapped visits, scalar advantage]

A common multiplicative change in the two sums cancels.
Only the external term sees the relative size of the two spaces.
-/
theorem transfer (ok : ∀ x, k (l x)=h x)
    (none : ∀ y, (¬∃ x, l x=y) → k y=0)
    (s : Finset X) (v : (Fintype.card Y:ℝ)≤factor*Fintype.card X)
    (e : ℝ) (nn : 0≤e)
    (a : ((s.map l).card:ℝ)*denom ≤ ((∑ y, k y : ℕ):ℝ)+e*Fintype.card Y) :
    (s.card:ℝ)*denom ≤ ((∑ x, h x : ℕ):ℝ)+factor*e*Fintype.card X := by
  rw [card_map,sums l h k ok none] at a
  refine a.trans (add_le_add le_rfl ?_)
  rw [mul_comm factor,mul_assoc]
  exact mul_le_mul_of_nonneg_left v nn

variable {w n : ℕ} {Z : Type} [Fintype Z] {A : Type} {v : Q4System.Mode} {fee : A → ℕ}
  (s : Finset (RealTape w n Z)) (g : RealTape w n Z → History v fee) (e : ℝ)

def kept {U : Type} (a b : Finset U) := a \ b

/-- A uniform-prefix extraction inequality in field units.
The events and fee functions can be history dependent. -/
structure Prefix where
  nn : 0≤e
  skipped : Finset (RealTape w n Z)
  small : bound (2^702) 1 skipped
  bills : Trial w n Z → ℕ
  same : ∀ x, bills (link w n Z x)=charge (g x)
  unpaid : ∀ y, ¬accept w n Z y → bills y=0
  extracted : (((kept s skipped).map (link w n Z)).card:ℝ)*denom ≤
    ((∑ y, bills y : ℕ):ℝ)+e*Fintype.card (Trial w n Z)

def project (hw : 128≤w) (hn : n≤Q4SetupPrefix.n)
    (p : Prefix s g e) : Projection s g (factor*e) :=
  ⟨p.skipped,p.small,transfer _ _ p.bills p.same
    (fun y u => p.unpaid y (mt (image w n Z y).mp u))
    _ (cardinal w n hw hn Z) e p.nn p.extracted⟩

variable (hw : 128≤w) (hn : n≤Q4SetupPrefix.n) (p : Prefix s g e)
include hw hn p

/--
id: F6726
from: [I0812, F6611, F6723, F6725]
keywords: [single projection, modular setup words, time-success, no additive bias]

On the real setup distribution the original statistical
slope and short-history term are both unchanged.
-/
theorem single (Q : ℕ) (cap : ∀ x, (g x).asked.card≤Q) :
    costs s (232*(Q:ℝ)+factor*e+tail) :=
  Q4ProjectWork.single (project s g e hw hn p) cap

/--
id: F6727
from: [I0812, F6612, F6723, F6725, F6726]
keywords: [two projections, setup prefix, common distribution, disjoint domains]

Use the original run in both projections. Their average
advantage is multiplied once by the same setup overhead.
-/
theorem pair {B : Type} {other : B → ℕ} (j : RealTape w n Z → History v other)
    (f : ℝ) (b : Prefix s j f) (Q : ℕ)
    (cap : ∀ x, (g x).asked.card+(j x).asked.card≤Q) :
    costs s (116*(Q:ℝ)+factor*((e+f)/2)+tail) := by
  rw [show factor*((e+f)/2)=(factor*e+factor*f)/2 by ring]
  exact Q4ProjectWork.pair (project s g e hw hn p) (project s j f hw hn b) cap

end
end Akita.Q4Measure
