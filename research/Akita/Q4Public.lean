import Akita.Q4Report

/-! I0802. Preserve the conditional boundary on actual accepted
reports. No assumption conditions the probability space on success. -/
namespace Akita.Q4Public
open Q4Field Q4Semantics Q4Request Q4Report Q4Tape Q4Finish Q4Bill Suffix
open Q4State (Candidate trace)
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {k : ℕ} (r : Request) (m : Network k)

abbrev Read (r : Request) (Ω : Type*) := Ω → Option (Report r)
def describes (a : Candidate k) (u : Report r) :=
  a.m=m ∧ a.r=r ∧ u=reply r (trace a).out

/--
id: F6389
from: [I0802, F6049, F6388]
keywords: [fixed model, common policy, supplied response, public report]

A candidate has to describe the very model and statement supplied
to the reader. Its hidden trace need not be publicly reconstructible.
-/
theorem fixed (a : Candidate k) (u : Report r) (b : describes r m a u)
    (e : Q4Joined.Exact a) : result r m u := by
  obtain ⟨p,q,t⟩ := b
  subst u
  apply sound
  have v := e.1
  rw [p,q] at v
  exact v

variable (o : Read r Ω)
def returned (w : Ω) := ∃ u, o w=some u
def verify (w : Ω) := ∃ u, o w=some u ∧ u.generated=true
def correct (w : Ω) := ∀ u, o w=some u → result r m u
def certified (a : Ω → Candidate k) (w : Ω) :=
  ∀ u, o w=some u → describes r m (a w) u

variable [Fintype Ω] {d q : ℕ} {P S : Ω → Prop}

/--
id: F6390
from: [I0802, F5894, F6388]
keywords: [strict verifier, returned report, no conditioning, rejection]

The same budget covers the strict false-positive event with
arbitrary additional restrictions on histories.
-/
theorem strict (h : Cost q d S (correct r m o)) :
    Cost q d (fun w => S w ∧ verify r o w) (fun _ => claim (machine m) r) := by
  apply h.map
  rintro w ⟨s,u,a,v⟩ b
  exact ⟨s,fun t => b ((t _ a).2.mp v)⟩

/--
id: F6391
from: [I0802, F5894, F6389]
keywords: [public result, conditional inference, one candidate, all report fields]

A correct application certificate gives a correct returned report
for the fixed registration and request. No change of measure.
-/
theorem publicCost (a : Ω → Candidate k) (h : Cost q d S (fun w => Q4Joined.Exact (a w)))
    (b : ∀ w, S w → certified r m o a w) : Cost q d S (correct r m o) := by
  exact h.map fun w t u => ⟨t,fun e => u fun v hv => fixed r m _ _ (b w t v hv) e⟩

variable {I : Type} [Fintype I] (s : Lane k Ω I) (f : Ω → File)
def booked (P : Ω → Prop) (w : Ω) :=
  Q4Physical.Input s f P w ∧
  (Q4Signed.Low s.q w → Q4Physical.charge s f w=applied s w) ∧
  Q4Body.early s.b w ∧ certified r m o s.b.r.a w

abbrev oldLoss : ℕ := 3119056966
abbrev newLoss : ℕ := 3119056981

/--
id: F6392
from: [I0778, I0802, F6281, F6388, F6389, F6391]
keywords: [original reader, inspect, strict, conditional application, early dictionary]

The original lane gives the exact public outcome with this ideal
application loss on covered runs. The early condition is inside
booked, as are genuine openings and faithful producer equations.
-/
theorem deployed (layout : Q4Forest.ordered s.b) (setup : Q4End.Ready s P) :
    Cost (Q E) oldLoss (booked r m o s f P) (correct r m o) := by
  have h := Q4Physical.cost s f (S:=booked r m o s f P) layout setup
    (fun _ t => t.1) fun _ t => t.2.1
  apply publicCost _ _ _ s.b.r.a _ (fun _ t => t.2.2.2)
  exact h.map fun _ t n => ⟨t,fun u => n (u t.2.2.1).2⟩

variable (v : Q4LastTag.Changes Ω)
def recoded (P : Ω → Prop) (w : Ω) :=
  Q4Revised.Input s v f P w ∧ Q4Upgrade.merged v s f w ∧ certified r m o s.b.r.a w

/--
id: F6393
from: [I0778, I0802, F6366, F6389, F6391]
keywords: [new domain, public result, no early dictionary condition, conditional application]

For the proposed separate recoding, the extra early condition
is absent. Freshness, placements and openings still enter.
-/
theorem proposed (setup : Q4Revised.Setup s v P) :
    Cost (Q E) newLoss (recoded r m o s f v P) (correct r m o) := by
  have h := Q4Upgrade.cost v s f (S:=recoded r m o s f v P) setup
    fun _ t => ⟨t.1,t.2.1⟩
  apply publicCost _ _ _ s.b.r.a _ (fun _ t => t.2.2)
  exact h.map fun _ t n => ⟨t,fun u => n u.2⟩

omit [Fintype I] in
/--
id: F6394
from: [I0802, F5895, F6390, F6392, F6393]
keywords: [exceptional event, coverage, both APIs, model and request, ideal lane]

An upper bound on all uncovered reports adds once. It can
include common events with any correlation to the transcript.
-/
theorem coverage {a : ℕ} (unc : Cost q a (returned r o) S)
    (covered : Cost q d S (correct r m o)) :
    Cost q (a+d) (returned r o) (correct r m o) ∧
    Cost q (a+d) (verify r o) (fun _ => claim (machine m) r) := by
  have h := unc.chain covered
  refine ⟨h,(strict _ _ _ h).map ?_⟩
  rintro w t n
  obtain ⟨u,b,z⟩ := t
  exact ⟨⟨⟨u,b⟩,⟨u,b,z⟩⟩,n⟩

end
end Akita.Q4Public
