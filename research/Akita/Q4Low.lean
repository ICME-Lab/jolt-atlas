import Akita.Q4Limbs

/-! I0795. The physical model and trace scalars and their actual
low point layouts. -/
namespace Akita.Q4Low
open Q4Field Q4Tape Q4High Q4Matrix Q4Bits Q4Packing Q4Scatter
  EntryPrices RowCheck Suffix Finset
open scoped Q4Field
noncomputable section

def mat (q : Model) : Q4Patch.Raw := fun i => q.src (bits 2 i.val)
def corrected (q : Model) (e : Q4Patch.Edits) (x : RowPt) (y : ColPt) (i : Seg) :=
  q.values (bits 2 i.val)+Q4Patch.change e x y i
variable {I : Type} [Fintype I] {Ω : Type*}
variable (s : Q4Route.Tape Ω I) (q : Ω → Model) (e : Q4Patch.Edits)

def linked (w : Ω) :=
  (q w).low=Q4Patch.coords (s.x w) (s.y w) ∧
  (s.m w).mat=Q4Patch.logical (mat (q w)) e
def final (w : Ω) :=
  (∑ i, corrected (q w) e (s.x w) (s.y w) i*
    project (fun j => coeff (s.m w) (s.x w) (s.u w) (s.d w) (s.l.get w) (i,j)) (s.y w))+
  Q4Carry.theta (s.y w)*Q4Route.price s w

/--
id: F6228
from: [I0795, F6215, F6219, F6223]
keywords: [weight opening, low projection, logical terminal, public corrections]

The scalar in the verifier after correcting the four transmitted
projections agrees with the logical column terminal, including
the deferred direct Value summand.
-/
theorem terminal (w : Ω) (l : linked s q e w) (u : (q w).values=trueLow (q w)) :
    final s q e w=Q4Route.last s w := by
  have same (i : Seg) : corrected (q w) e (s.x w) (s.y w) i=
      Q4Matrix.segment (s.m w).mat (s.x w) (s.y w) i := by
    rw [l.2,Q4Patch.corrected,corrected,u,trueLow,l.1]
    rfl
  simp only [final,same,Q4Route.last,Q4Route.col,columns]

abbrev Cell := Fin 2048 × Pos × Q4Packing.Lane
def site (c : Cell) := bits 30 (524288*c.1.val+512*c.2.1.val+c.2.2.val)

/--
id: F6229
from: [I0795, F6050, F6161]
keywords: [signed source, full address cube, 2048 planes, 30 coordinates]

One physical signed coefficient exists for every address, even
outside the image of any particular family of virtual words.
-/
theorem bijective : Function.Bijective site := by
  apply (Fintype.bijective_iff_injective_and_card _).mpr
  constructor
  · intro a b eq
    have t := distinguish (n:=30)
      (524288*a.1.val+512*a.2.1.val+a.2.2.val) (524288*b.1.val+512*b.2.1.val+b.2.2.val)
      (by norm_num; omega) (by norm_num; omega) (congrFun eq)
    exact Prod.ext (Fin.ext (by omega)) (Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega)))
  simp [Cell,Pos,Q4Packing.Lane,Row]

def addr : Cell ≃ Row 30 := Equiv.ofBijective site bijective
def vector (f : Cell → E) : Row 30 → E := f ∘ addr.symm
def source (x : Q4Raw.Raw) (c : Cell) := inc (x c.1 c.2.1 c.2.2)

/--
id: F6230
from: [I0795, F6160, F6229]
keywords: [signed transpose, plane, time, lane, multilinear terminal]

The product of the three ordered equality weights matches the
coefficient in the full signed table.
-/
theorem location (x : V E 30) (c : Cell) :
    eqWeight x (addr c)=
      wt (head 9 21 x) c.2.2.val*wt (head 10 11 (tail 9 21 x)) c.2.1.val*
      wt (tail 10 11 (tail 9 21 x)) c.1.val := by
  have e : 524288*c.1.val+512*c.2.1.val+c.2.2.val=
      2^9*(2^10*c.1.val+c.2.1.val)+c.2.2.val := by norm_num; ring
  change wt x (524288*c.1.val+512*c.2.1.val+c.2.2.val)=_
  rw [e,Q4Bits.cut (n:=9) (m:=21) _ _ _ c.2.2.isLt,
    Q4Bits.cut (n:=10) (m:=11) _ _ _ c.2.1.isLt,mul_assoc]

/--
id: F6231
from: [I0795, F6229, F5956]
keywords: [signed contraction, physical indices, scalar trace]

Both factors have exactly the same logical to physical order.
-/
theorem dot (a b : Cell → E) :
    (∑ i, vector a i*vector b i)=∑ i, a i*b i := by
  rw [← Equiv.sum_comp addr]
  simp only [vector,Function.comp_apply,Equiv.symm_apply_apply]

end
end Akita.Q4Low
