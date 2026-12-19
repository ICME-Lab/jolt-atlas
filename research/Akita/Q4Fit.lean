import Akita.Q4Delta

/-! I0804. The verifier needs one coefficient of a cubic.
Commit to a correction before the challenge when using a single
point. Alternatively use four compatible prior transcripts. -/
namespace Akita.Q4Fit
open Q4Field Q4Delta Q4Histogram Q4Tape Finset ColumnLookup Polynomial Suffix
open scoped Q4Field
noncomputable section

structure Mask where
  p : E[X]
  short : p.natDegree≤3
  absent : p.coeff 2=0

def linear (x : E) : Mask :=
  ⟨monomial 1 x,(natDegree_monomial_le _).trans (by decide),coeff_monomial_of_ne _ (by decide)⟩

def matched (v : Input) (z : E) (h : Lines) :=
  Match v z h ∧ v.m.eval z=labels v.b h z
def fits (v : Input) (z : E) (h : Lines) (p : Mask) :=
  gap v.b h z=p.p.eval z
def witness (v : Input) :=
  ∃ (s : Finset E) (p : Mask), 3<s.card ∧
    ∀ z ∈ s, ∃ h, matched v z h ∧ fits v z h p

/--
id: F6433
from: [I0804, F6427]
keywords: [fixed aggregate, linear correction, compatible point]

Any aggregate slope chosen before the challenge provides a
linear representative on every answer with this slope.
-/
theorem line (v : Input) (z : E) (h : Lines) (x : E) (a : slope v.b h=x) :
    fits v z h (linear x) := by
  rw [fits,gap,a,linear,eval_monomial,pow_one,mul_comm]

/--
id: F6434
from: [I0804, F1806, F6431, F6432]
keywords: [quadratic coefficient, four replies, correction, fixed input, supported values]

When the target is false, at most three distinct matched replies
can fit any one cubic with zero quadratic coefficient. The late
histogram itself may vary arbitrarily across the replies.
-/
theorem few (v : Input) (p : Mask) (bad : ¬Valid v) (s : Finset E)
    (a : ∀ z ∈ s, ∃ h, matched v z h ∧ fits v z h p) : s.card≤3 := by
  by_contra! n
  have c := support v s (by omega) (by
    intro z hz
    obtain ⟨h,b,_⟩ := a z hz
    exact ⟨h,b.1⟩)
  have t : (v.m-p.p).natDegree≤2*2-1 :=
    (natDegree_sub_le ..).trans (max_le v.cubic p.short)
  have ne : (v.m-p.p).coeff 2≠∑ i ∈ v.s, ∑ j, v.w i j*Q4Labels.values v.b (v.u i) j := by
    rw [coeff_sub,p.absent,sub_zero]
    exact fun g => bad ⟨c,g⟩
  apply (not_le.mpr n)
  apply ColumnLookup.early v.s v.u v.w (Q4Labels.values v.b) _ t ne
  intro z hz
  obtain ⟨h,⟨u,b⟩,e⟩ := a z hz
  unfold fits at e
  rw [eval_sub,b,total v z h c u,e,add_sub_cancel_right]

/--
id: F6435
from: [I0804, F6434]
keywords: [four distinct points, same posted cubic, existential certificate, true coefficient]

One such quartet fixes the target of this input for all replies.
Each member must use the same input, including the posted cubic.
-/
theorem quartet (v : Input) (w : witness v) : Valid v := by
  obtain ⟨s,p,n,a⟩ := w
  exact Classical.byContradiction fun bad => (not_le.mpr n) (few v p bad s a)

variable {Ω : Type*} [Fintype Ω] (a : Q4Lookup.Transcript Ω)
def obs (w : Ω) := matched (a.v w) (a.z.get w) (a.h w)
def usable (p : Ω → Mask) (w : Ω) :=
  fits (a.v w) (a.z.get w) (a.h w) (p w) ∨ witness (a.v w)
def result (p : Ω → Mask) (w : Ω) :=
  covered (a.v w) ∧ (usable a p w → Valid (a.v w))

/--
id: F6436
from: [I0804, F5892, F6431, F6434, F6435]
keywords: [same column challenge, aggregate mask, zero quadratic, support, simultaneous]

Charge the same three units for unconditional support and a
correct target when the aggregate fits. The single-answer mask
must be fixed when resampling z. No such restriction is placed
on the histogram itself.
-/
theorem column (p : Ω → Mask) (fixed : Fixed a.z p) :
    Cost (Q E) 3 (obs a) (result a p) := by
  apply Q4Tape.scalar a.z
  intro w s pass
  by_contra! n
  have h (z : E) (hz : z ∈ s) := pass z hz
  simp only [obs,result,usable,a.beforeZ w,a.z.read,fixed w] at h
  have c := support (a.v w) s (by omega)
    (fun z hz => ⟨_,(h z hz).1.1⟩)
  have t (z : E) (hz : z ∈ s) := Classical.not_imp.mp
    (show ¬ ((fits (a.v w) z (a.h (a.z.put w z)) (p w) ∨ witness (a.v w)) →
      Valid (a.v w)) from fun f => (h z hz).2 ⟨c,f⟩)
  obtain ⟨z,hz⟩ := card_pos.mp (show 0<s.card by omega)
  have bad := (t z hz).2
  exact (not_le.mpr n) (few (a.v w) (p w) bad s (fun y hy =>
    ⟨_,(h y hy).1,(t y hy).1.resolve_right (fun r => bad (quartet _ r))⟩))

/--
id: F6437
from: [I0804, F5965, F5966, F6055, F6436]
keywords: [guarded late pole, physical histogram, no early stability, fixed correction]

All earlier column and rational tests remain in force. A failure
of the new local condition costs nothing for the support conclusion.
-/
theorem read (p : Ω → Mask) (fixed : Fixed a.z p) :
    Cost (Q E) (971571199+40) (Q4Lookup.passed a) (fun w => obs a w ∧ result a p w) := by
  obtain ⟨cv,cz,cp,cg,ch⟩ := a.beforeY
  obtain ⟨dv,dz,dh⟩ := a.beforeP
  have c := Q4Column.certified a.e a.v a.z.get a.p.get a.g a.h a.y a.x a.t
    cv cz cp cg ch a.packets
  refine (c.map ?_).chain ((Q4Lookup.recover a.v a.z.get a.h a.p dv dz dh).chain
    (Q4Merge.keep (column a p fixed) (fun _ t => t)))
  intro w h no
  exact ⟨h.1,fun eq => no ⟨h.2.symm.trans eq.1,eq.2⟩⟩

end
end Akita.Q4Fit
