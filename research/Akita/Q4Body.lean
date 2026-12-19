import Akita.Q4Late

/-! I0793. Data of one full interaction up to the input of the
matrix check. No late conclusion can define an early candidate. -/
namespace Akita.Q4Body
open Q4Field Q4Tape Q4Joined Q4Even Q4Coefficients Suffix
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {k : ℕ}

structure Lane (k : ℕ) (Ω : Type*) where
  r : Read k Ω
  range : Q4Ranges.Tape Ω
  pr : Q4Implicit.Tape r.a
  v : Q4Vote.Tape r.a
  col : Q4Late.Tape Ω
  m : Q4Moments.Tape r.a

variable (s : Lane k Ω)
def early (w : Ω) :=
  Q4Early.Stable (s.r.a w).m.activation (Q4Raw.ext (s.r.a w).x)
def vote (w : Ω) :=
  Q4Merge.folded s.v.m (Q4Vote.l s.v) (Q4Vote.r s.v) s.v.old w
def residual (w : Ω) :=
  Q4Merge.folded s.m.m.m (Q4Mixed.l s.m.m) (Q4Mixed.h s.m.m) s.m.m.old w

structure Shared (P : Ω → Prop) : Prop where
  pr : Q4Implicit.Packet s.pr
  vote : Q4Vote.Packet s.v
  late : Q4Late.Ready s.r.b s.col P
  heads : Q4Mixed.Packet s.m.m

structure Ready (P : Ω → Prop) : Prop extends Shared s P where
  range : Q4Ranges.Ready s.r.b s.range P

structure Later (w : Ω) : Prop where
  prefixCheck : Q4Implicit.checked s.pr w
  vote : s.v.m.t w=s.v.m.u w*s.v.m.v w
  guards : Q4Late.guards s.r.b w
  heads : s.m.m.m.t w=s.m.m.m.u w*s.m.m.m.v w

structure Wire (w : Ω) : Prop extends Later s w where
  range : Q4Ranges.equations s.r.b w

structure Links (w : Ω) : Prop where
  auth : Q4Joined.Layout s.r w
  qkv : QKV (s.r.a w) (s.r.b.z w)
  rotary : Q4Twist.Agrees (s.r.a w) (s.r.b.z w)
  slots : Q4Prior.Placed (s.r.a w) (s.pr.d w) (s.r.b.z w)
  plan : Q4Bank.checkedPlan (s.pr.d w)
  list : Q4List.Ordered (s.r.a w) (s.v.u w)
  queries : Q4List.Layout (s.r.a w) (s.r.b.z w)
  screen : s.v.old w=Q4Implicit.beforeScreen s.pr w
  point : s.r.p w=Q4Implicit.p s.pr w
  state : s.r.s w=Q4Implicit.posted s.pr w
  late : s.col.old w=vote s w
  beforeHead : Q4Moments.earlier s.m w=Q4Late.residual s.r.b s.col w
  heads : Q4Moments.layout s.m w

structure Layout (w : Ω) : Prop extends Links s w where
  range : s.pr.old w=Q4Ranges.residual s.r.b s.range w

def state (w : Ω) := Mass (s.r.a w) ∧ Q4Prefix.projected (s.r.a w) (s.r.p w)=s.r.s w
def Found (w : Ω) := Q4Histogram.Valid (s.r.b.a.v w) ∧ state s w
def FromLate (w : Ω) := Found s w ∧ vote s w=0

/--
id: F6194
from: [I0793, I0784, F5878, F6043, F6193]
keywords: [fixed candidate, dictionary label, gate slots, earlier premise]

The label premise tested at this step is a property of the
initial trace and model, independent of the late histogram.
-/
theorem stable (w : Ω) (l : Links s w) :
    Q4Lookup.stable (s.r.b.a.v w) ↔ early s w := by
  unfold Q4Lookup.stable
  rw [l.auth.2.1.1]
  rfl

variable [Fintype Ω] {P S : Ω → Prop}

/--
id: F6195
from: [I0793, F6038, F6043, F6044, F6171, E05600]
keywords: [prefix identity, mass, before membership, two axes]

No range conclusion is used to remove the q challenge. The
earlier state report already includes the additive correction.
-/
theorem project (ok : ∀ w, S w → Links s w ∧ Q4Histogram.Valid (s.r.b.a.v w)) :
    Cost (Q E) 2 S (state s) := by
  have t := Q4Bilinear.recover (P:=S) s.r.q
    (fun w => Q4Prefix.projected (s.r.a w) (s.r.p w)-s.r.s w) (fun w => errors (s.r.a w))
    (fun w x => by dsimp only; rw [s.r.oa,s.r.op,s.r.os])
    (fun w x => by dsimp only; rw [s.r.oa])
    (fun w g => equation _ _ _ (ok w g).1.auth.2 (ok w g).2)
  exact t.map fun _ h n => ⟨h,fun f => n ⟨allMass _ f.2,sub_eq_zero.mp f.1⟩⟩

/--
id: F6196
from: [I0793, F6193, F6194, F6195, F5986]
keywords: [late forest, early label, recovered score residual, first endpoint]

Under the explicit initial premise obtain the corrected left
factor and all mass claims before the four range descents.
-/
theorem late (r : Shared s P) (h : ∀ w, S w → P w ∧ Later s w ∧ Links s w ∧
    early s w ∧ Q4Late.residual s.r.b s.col w=0) :
    Cost (Q E) 971572028 S (FromLate s) := by
  let B := fun w => S w ∧ vote s w=0 ∧ Q4Histogram.Valid (s.r.b.a.v w)
  have step : Cost (Q E) 971572026 S B := by
    apply (Q4Late.cost _ _ r.late (S:=S) fun w g =>
      ⟨(h w g).1,(h w g).2.1.guards,(h w g).2.2.2.2⟩).map
    intro w p bad
    obtain ⟨_,_,l,e,_⟩ := h w p
    exact ⟨p,fun u => bad ⟨p,l.late.symm.trans u.1,u.2 ((stable s w l).mpr e)⟩⟩
  apply step.chain (k:=2)
  exact (project s (S:=B) fun w g => ⟨(h w g.1).2.2.1,g.2.2⟩).map
    fun _ g n => ⟨g,fun q => n ⟨⟨g.2.2,q⟩,g.2.1⟩⟩

end
end Akita.Q4Body
