import Akita.Q4Coefficients

/-! I0789. Join the nine trees to the deterministic inference
result at an explicit cut. The input to this reduction still
requires the actual leaf and scalar tests on a fixed early table. -/
namespace Akita.Q4Joined
open Q4Tape Q4Coefficients Q4Nine Q4Field Q4State Q4Raw Q4Even Q4Prefix
  Q4Semantics Q4Histogram Q4Request Suffix
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {k : ℕ}

structure Read (k : ℕ) (Ω : Type*) where
  b : Trial Ω
  a : Ω → Candidate k
  p : Ω → Probe
  s : Ω → E
  q : Draw Ω Test
  oa : Fixed q a
  op : Fixed q p
  os : Fixed q s

def Layout (r : Read k Ω) (w : Ω) :=
  Linked (r.a w).x (r.b.z w) ∧ Auth (r.a w) (r.p w) (r.q.get w) (r.s w) (r.b.a.v w)
def Resolved (r : Read k Ω) (w : Ω) :=
  Q4Words.valid (r.b.z w) ∧ Valid (r.b.a.v w)
def Facts (r : Read k Ω) (w : Ω) :=
  Resolved r w ∧ Mass (r.a w) ∧ projected (r.a w) (r.p w)=r.s w
def Remaining (r : Read k Ω) (w : Ω) :=
  QKV (r.a w) (r.b.z w) ∧ Twist (r.a w) ∧ Rows (r.a w) ∧ Pages (r.a w)
def Exact (a : Candidate k) :=
  (∀ j<a.r.response, (trace a).out j=predict (machine a.m) a.r j) ∧
    (accepts a.r (trace a).out ↔ claim (machine a.m) a.r)

variable (r : Read k Ω) {P : Ω → Prop}

/--
id: F6045
from: [I0789, I0784, F6004, F6018, F6043]
keywords: [stable after ranges, fixed source, same dictionary, conditional lookup]

With the early array already checked the range consequence supplies
functional labels. It cannot be used to justify that array's leaf test.
-/
theorem resolve (w : Ω) (e : Layout r w) (h : result r.b w) : Resolved r w := by
  refine ⟨h.1,h.2 ?_⟩
  unfold Q4Lookup.stable
  rw [e.2.1.1]
  exact (bounded e.1 h.1).2 _

variable [Fintype Ω]

/--
id: F6046
from: [I0789, F6038, F6043, F6044, F5894]
keywords: [fixed offset, scalar, prefix read, per-head mass, bilinear challenge]

The same successful runs must carry the two recovered arrays.
The prefix evaluation was posted before q. No other part of the
later lookup message is required to be fixed before q.
-/
theorem recover (ok : ∀ w, P w → Layout r w ∧ Resolved r w) :
    Cost (Q E) 2 P (Facts r) := by
  have t := Q4Bilinear.recover (P:=P) r.q
    (fun w => projected (r.a w) (r.p w)-r.s w) (fun w => errors (r.a w))
    (fun w a => by dsimp only; rw [r.oa,r.op,r.os])
    (fun w a => by dsimp only; rw [r.oa])
    (fun w h => equation _ _ _ (ok w h).1.2 (ok w h).2.2)
  exact t.map fun w h bad =>
    ⟨h,fun g => bad ⟨(ok w h).2,allMass _ g.2,sub_eq_zero.mp g.1⟩⟩

/--
id: F6047
from: [I0789, F5986, F6004, F6045, F6046]
keywords: [nine walks, virtual prefix, simultaneous range and lookup, one adaptive tape]

From specified terminal checks, including the agreement of the
posted total with the cubic evaluation, obtain the range, support,
label, mass and state facts on the same run.
-/
theorem core (lay : ∀ w, P w → Layout r w)
    (check : ∀ w, P w → tests r.b w) (walks : Walks r.b P) :
    Cost (Q E) 3119055760 P (Facts r) :=
  Q4Path.append (certify _ check walks)
    (recover r (P:=fun w => Layout r w ∧ Resolved r w) (fun _ h => h))
    fun w h e => ⟨lay w h,resolve r w (lay w h) e⟩

omit [Fintype Ω] in
/--
id: F6048
from: [I0789, F5876, F6027, F6047]
keywords: [semantic consequence, modular trace, full response, public policy]

The four remaining families and these facts suffice for every
prediction, with no early exit and with the request's stopping rule.
-/
theorem exactOf (w : Ω) (lay : Layout r w) (f : Facts r w) (h : Remaining r w) :
    Exact (r.a w) :=
  semantic _ _ _ (common lay.1 f.1.1 lay.2.1 f.1.2 f.2.1 h.1 h.2.1 h.2.2.1 h.2.2.2)

/--
id: F6049
from: [I0789, I0778, F5894, F5895, F6047, F6048]
keywords: [inference, explicit interface, adaptive loss, terminal equations, strict verification]

The price of the remaining checks can count only the failures
where the previous conclusions hold. All probabilities use the
original tape. The hypotheses expose the two unfinished boundaries.
-/
theorem inference {d : ℕ} (lay : ∀ w, P w → Layout r w)
    (check : ∀ w, P w → tests r.b w) (walks : Walks r.b P)
    (rest : Cost (Q E) d (fun w => P w ∧ Facts r w) (Remaining r)) :
    Cost (Q E) (3119055760+d) P (fun w => Exact (r.a w)) :=
  Q4Path.append (core r lay check walks) (rest.map
    (s:=fun w => P w ∧ Facts r w) (t:=fun w => Exact (r.a w))
    (fun w f bad => ⟨f,fun h => bad (exactOf r w (lay w f.1) f.2 h)⟩))
    (fun _ h f => ⟨h,f⟩)

end
end Akita.Q4Joined
