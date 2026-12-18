import Akita.Q4Readout
import Akita.Q4Bilinear

/-! I0789. The missing quadratic coefficient of the lookup
polynomial. Keep the state discrepancy as the independent offset. -/
namespace Akita.Q4Coefficients
open Q4State Q4Even Q4Packing Q4Field Q4Histogram Q4Labels Q4Readout
  Q4Prefix Q4Bilinear Finset
open scoped Q4Field
noncomputable section

abbrev Axis := Head × Bool
abbrev Test := Coins Axis Pos E
variable {k : ℕ} (a : Candidate k) (p : Probe) (q : Test)

def actual (i : Axis) (t : Pos) :=
  if i.2 then ∑ j, inc (before a i.1 t.val j) else ∑ j, inc (now a i.1 t.val j)
def target (i : Axis) (t : Pos) :=
  if i.2 then inc (4097+Q4Raw.att a.x i.1 t.val 3)
  else inc (4096-Q4Raw.att a.x i.1 t.val 2)
def errors (i : Axis) (t : Pos) := inc (residual a i.1 t.val i.2)

def weights : Q4Packing.Site → Fin 2 → E
  | .inl g, j => if j=0 then Q4Readout.gate a p g else 0
  | .inr (g,⟨t,u⟩), j =>
    if j=0 then difference a p g t u+q.1 t*q.2 (g,false)
    else q.1 t*q.2 (g,true)
def read (s : Q4Packing.Site) :=
  ∑ j, weights a p q s j*values (book a) (source a s) j

/--
id: F6040
from: [I0789, F5928, F6023, F6033]
keywords: [gate term, linear label, quadratic coefficient, typed address]

The unmarked part contributes only the product with the gate label.
-/
theorem gateTerm (g : Gate) :
    read a p q (.inl g)=Q4Readout.gate a p g*inc (label a g.1 g.2.1.val g.2.2) := by
  rcases g with ⟨l,t,j⟩
  simp [read,weights,source,values,code,inc,label,book]

/--
id: F6041
from: [I0789, F5928, F6022, F6035]
keywords: [typed occurrence, causal query, two masses, value difference]

The coefficient over a full causal row splits into one centered
read and two independent head tests with shared time coefficients.
-/
theorem headTerm (g : Head) (t : Pos) :
    (∑ j : Fin (t.val+1), read a p q (.inr (g,⟨t,j⟩)))=
      qa a p g.1 g.2 t + ∑ b, q.2 (g,b)*(q.1 t*actual a (g,b) t) := by
  have each (j : Fin (t.val+1)) :
      read a p q (.inr (g,⟨t,j⟩))=
        (difference a p g t j+q.1 t*q.2 (g,false))*inc (now a g t.val j)+
          q.1 t*q.2 (g,true)*inc (before a g t.val j) := by
    simp [read,Fin.sum_univ_two,weights,source,values,code,mark,inc,now,before]
  simp only [each,qa,Fintype.sum_bool,actual,if_true,Bool.false_eq_true,if_false,mul_sum,
    ← sum_add_distrib]
  exact sum_congr rfl fun j _ => by ring

/--
id: F6042
from: [I0789, F6007, F6040, F6041, F6036]
keywords: [lookup, active occurrence set, typed coefficient, virtual prefix, mass tests]

Use the physical packing equivalence to sum all 963182592 terms.
The state and the two mass arrays share a single field coefficient.
-/
theorem lookupSum (v : Input) (aligned : Aligned a v)
    (ww : v.w=weights a p q ∘ locate.symm) :
    (∑ i ∈ v.s, ∑ j, v.w i j*values v.b (v.u i) j)=
      projected a p-Q4Readout.fixed a p+mix (actual a) q := by
  rw [aligned.1,aligned.2.1,aligned.2.2,ww]
  change (∑ i : Occ, read a p q (locate.symm i))=_
  rw [Q4Packing.each]
  simp only [Equiv.symm_apply_apply,gateTerm,headTerm,sum_add_distrib]
  have e : mix (actual a) q=∑ g : Head, ∑ t, ∑ b, q.2 (g,b)*(q.1 t*actual a (g,b) t) := by
    rw [mix,Fintype.sum_prod_type]
    exact sum_congr rfl fun _ _ => sum_comm
  rw [e,exactRead]
  unfold gates Q4Readout.heads
  abel

def Auth (s : E) (v : Input) :=
  Aligned a v ∧ v.w=weights a p q ∘ locate.symm ∧
  v.m.coeff 2=s-Q4Readout.fixed a p+mix (target a) q

/--
id: F6043
from: [I0789, F6039, F6042, F5935]
keywords: [middle coefficient, state error, mass slacks, bilinear residual, shared projection]

The residual is an offset fixed before either vector plus a single
rectangular form. The offset is the difference from the posted state.
-/
theorem equation {s : E} {v : Input} (au : Auth a p q s v) (ok : Valid v) :
    projected a p-s+mix (errors a) q=0 := by
  have e := ok.2
  rw [au.2.2,lookupSum a p q v au.1 au.2.1] at e
  have f : errors a=fun i t => actual a i t-target a i t := by
    funext i t
    rcases i with ⟨g,_|_⟩ <;> simp [errors,actual,target,Q4Even.residual]
  rw [f,Q4Bilinear.sub]
  linear_combination -e

/--
id: F6044
from: [I0789, F5917, F6025, F6043]
keywords: [all mass identities, coefficient detection, finite time, embedding]

Identically zero entries suffice for both modular checks at every
position, including inactive padded rows.
-/
theorem allMass (e : ∀ i t, errors a i t=0) : Mass a := by
  intro g t ht b
  apply constants.1
  rw [map_zero]
  exact e (g,b) ⟨t,ht⟩

end
end Akita.Q4Coefficients
