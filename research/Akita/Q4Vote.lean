import Akita.Q4ListProduct

/-! I0790. The whole screen reduction, from its shared scalar
residual through the arbitrary adaptive cross to the page tests. -/
namespace Akita.Q4Vote
open Q4Field Q4State Q4Tape Q4List Q4ListValues Q4ListFault
  Q4ListProduct Q4Even Q4Joined Suffix
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {k : ℕ}

structure Tape (a : Ω → Candidate k) where
  u : Ω → List Item
  x : Draw Ω Seed
  r : Draw Ω (E × E)
  cross : Ω → E
  earlyA : Fixed x a
  earlyU : Fixed x u
  a0 : Fixed r a
  u0 : Fixed r u
  x0 : Fixed r x.get
  prior : ∀ w, ∃ c : E → E, ∀ b z, cross (r.put w (b,z))=c b
  m : Q4Merge.End Ω E 22
  old : Ω → E

variable {a : Ω → Candidate k} (s : Tape a)
def l (w : Ω) := left (a w) (s.r.get w).2
def r (w : Ω) := right (a w) (s.u w) (s.x.get w) (s.r.get w).1 (s.r.get w).2
def g (w : Ω) := goal (a w) (s.u w) (s.x.get w) (s.r.get w).1 (s.r.get w).2 (s.cross w)
def c (w : Ω) := nuisance (a w) (s.u w) (s.x.get w) (s.r.get w).1 (s.cross w)
def d (w : Ω) := problem (a w) (s.u w)
def Packet := Q4Merge.Packet s.m (l s) (r s) (g s) s.old
def passed (w : Ω) :=
  s.m.t w=s.m.u w*s.m.v w ∧ Q4Merge.folded s.m (l s) (r s) s.old w=0

variable [Fintype Ω] {A : Ω → Prop}

/--
id: F6074
from: [I0790, F6063, F6064, F6073]
keywords: [tied inner product, joint price, cross, public readout, all coefficients]

The nuisance coefficient loses no more than the quoted scalar
charge even if the public cross depends arbitrarily on the first
scalar. The other residuals do not use either scalar.
-/
theorem fromDot :
    Cost (Q E) 5 (fun w => g s w=∑ i, l s w i*r s w i) (fun w => Q4ListFault.Exact (d s w)) := by
  have early : Fixed s.x (d s) := by
    intro w y
    rw [d,d,s.earlyA,s.earlyU]
  have fixed : Fixed s.r (d s) := by
    intro w y
    rw [d,d,s.a0,s.u0]
  have adaptive : ∀ w, ∃ k : E → E, ∀ u z, c s (s.r.put w (u,z))=k u := by
    intro w
    obtain ⟨k,h⟩ := s.prior w
    refine ⟨fun b => nuisance (a w) (s.u w) (s.x.get w) b (k b),fun u z => ?_⟩
    rw [c,s.a0,s.u0,s.x0,s.r.read,h]
  apply Cost.chain (d:=3) (scalars (d s) s.x.get s.r fixed s.x0 (c s) adaptive ?_)
    (vectors (d s) s.x early)
  intro w h
  exact Q4ListProduct.reduce _ _ _ _ _ _ h

/--
id: F6075
from: [I0790, F6057, F6066, F6074, F5895]
keywords: [adaptive screen, entire reduction, two terminal factors, fifty units, common scalar]

The 22 ordinary rounds cost 44. Add the terminal pair for one
unit and the projection block for five, preserving the incoming
residual and all score and moment checks simultaneously.
-/
theorem cost (run : Packet s) (ord : ∀ w, A w → Ordered (a w) (s.u w))
    (ok : ∀ w, A w → passed s w) :
    Cost (Q E) 50 A (fun w => s.old w=0 ∧ Moments (a w) ∧ Scores (a w)) := by
  have prod := Q4Merge.product s.m (l s) (r s) (g s) s.old run ok
  have t : Cost (Q E) 50 A (fun w => s.old w=0 ∧ Q4ListFault.Exact (d s w)) :=
    prod.chain ((fromDot s).map fun w h bad => ⟨h.2,fun e => bad ⟨h.1,e⟩⟩)
  exact t.map fun w h bad => ⟨h,fun e => bad ⟨e.1,discharge _ _ (ord w h) e.2⟩⟩

/--
id: F6076
from: [I0790, I0789, F6061, F6075, F6049]
keywords: [all pages, physical trace, range result, exact screen, unconditioned loss]

When applying the bound only to runs with certified membership,
the virtual gaps and signed coarse query identify the full page
checks of F6049, preserving the scalar for earlier tests.
-/
theorem screened (z : Ω → Q4Words.Source) (run : Packet s)
    (ok : ∀ w, A w → passed s w ∧ Ordered (a w) (s.u w) ∧
      Q4List.Layout (a w) (z w) ∧ Q4Raw.Linked (a w).x (z w) ∧ Q4Words.valid (z w)) :
    Cost (Q E) 50 A (fun w => s.old w=0 ∧ Pages (a w)) := by
  apply (cost s run (A:=A) (fun w h => (ok w h).2.1) (fun w h => (ok w h).1)).map
  intro w h bad
  obtain ⟨_,_,lay,ln,v⟩ := ok w h
  exact ⟨h,fun e => bad ⟨e.1,pages _ lay ln v e.2.1 e.2.2⟩⟩

end
end Akita.Q4Vote
