import Akita.Q4Field
import Akita.Q4Early
import Akita.Q4Mass
import Akita.ColumnLookup

/-! I0785. The full physical slot domain and the two columns of the
fixed function on lookup addresses. Values before the range proof
are allowed to be arbitrary base residues. -/
namespace Akita.Q4Labels
open Q4Field Q4Early Finset
open scoped Q4Field
noncomputable section

abbrev Line := Fin 8388608
abbrev Gap := Fin 131072
abbrev Kind := Gap ⊕ Slot
structure Book where
  ext : Data
  gate : Q4Gate.Table
  mass : Q4Mass.Table

def unpack (i : Line) : Kind :=
  if h : i.val<131072 then .inl ⟨i.val,h⟩
  else if e : i.val<8159232 then .inr (.fixed ⟨(i.val:ℤ)-3960832,by omega⟩)
  else if k : i.val<8372224 then .inr (.neg
    ⟨(i.val-8159232)/16384,by omega⟩ ⟨(i.val-8159232)%16384,by omega⟩)
  else .inr (.pos ⟨i.val-8372224,by omega⟩)

def pack : Kind → Line
  | .inl i => ⟨i.val,by omega⟩
  | .inr (.fixed x) => ⟨(x.val+3960832).toNat,by have := x.property; omega⟩
  | .inr (.neg j i) => ⟨8159232+16384*j.val+i.val,by omega⟩
  | .inr (.pos i) => ⟨8372224+i.val,by omega⟩

def addr (b : Book) : Kind → E
  | .inl i => code true i.val
  | .inr s => code false (key b.ext s)

def here (b : Book) (x : Base) : Base := b.mass.w x.val
def prev (b : Book) (x : Base) : Base := b.mass.w ((x.val:ℤ)-1)
def values (b : Book) (x : E) (j : Fin 2) : E :=
  if x.im=0 then if j=0 then inc (atKey b.gate b.ext x.re) else 0
  else if j=0 then inc (here b x.re) else inc (prev b x.re)

def physical (b : Book) (z : E) : Kind → E
  | .inl i => inc (b.mass.w ((i.val:ℤ)-1))+z*inc (b.mass.w i.val)
  | .inr s => z*inc (label b.gate b.ext s)

/--
id: F5926
from: [I0785, I0784, E05546]
keywords: [histogram slots, physical address, affine extension, negative table, marked gap]

All fixed and extension slots, with multiplicity, are in the
32 blocks of 262144 entries. No out-of-range word is excluded.
-/
theorem layout : Function.LeftInverse unpack pack ∧ Function.RightInverse unpack pack := by
  constructor
  · intro y
    rcases y with g|s
    · simp [pack,unpack,g.isLt]
    cases s with
    | fixed x =>
      have := x.property
      simp only [pack,unpack]
      split_ifs <;> try omega
      simp only [Sum.inr.injEq,Slot.fixed.injEq,Subtype.ext_iff]
      omega
    | neg j i =>
      simp only [pack,unpack]
      split_ifs <;> try omega
      simp only [Sum.inr.injEq,Slot.neg.injEq,Fin.ext_iff]
      omega
    | pos i =>
      simp only [pack,unpack]
      split_ifs <;> try omega
      simp only [Sum.inr.injEq,Slot.pos.injEq,Fin.ext_iff]
      omega
  · intro i
    unfold unpack
    split_ifs <;> ext <;> simp only [pack] <;> omega

/--
id: F5927
from: [I0785, F1802]
keywords: [column polynomial, two labels, constant, linear term]

The reader order puts the current value on the linear coefficient.
-/
theorem two (f : E → Fin 2 → E) (z x : E) :
    ColumnLookup.readAt f z x=f x 1+z*f x 0 := by
  simp [ColumnLookup.readAt,ColumnLookup.right,Fin.sum_univ_two,Polynomial.eval_monomial]
  ring

/--
id: F5928
from: [I0785, F5919, F5927]
keywords: [mark, gap, current, previous, gate, early totalization]

Both address families have the intended labels even before an
integer interpretation of the gate slots is available.
-/
theorem labels (b : Book) (z : E) (x : Base) :
    ColumnLookup.readAt (values b) z (code true x)=inc (prev b x)+z*inc (here b x) ∧
    ColumnLookup.readAt (values b) z (code false x)=z*inc (atKey b.gate b.ext x) := by
  simp [two,values,code,mark,inc]

/--
id: F5929
from: [I0785, I0784, F5878, F5926, F5928]
keywords: [fixed function, physical labels, stable dictionary, repeated key, pre-challenge]

Exact agreement for every physical label and every scalar is
equivalent to early stability, even when zero weights are allowed.
-/
theorem agreement (b : Book) : Stable b.gate b.ext ↔
    ∀ (i : Line) (z : E), physical b z (unpack i)=
      ColumnLookup.readAt (values b) z (addr b (unpack i)) := by
  constructor
  · intro h i z
    cases unpack i with
    | inl g =>
      have e : (g.val:Base).val=g.val :=
        ZMod.val_natCast_of_lt (by unfold RoundTie.P; omega)
      rw [addr,(labels b z _).1,physical,prev,here,e]
    | inr s =>
      rw [addr,(labels b z _).2,(stable _ _).mp h,physical]
  · intro h
    apply (stable _ _).mpr
    intro s
    have e := h (pack (.inr s)) 1
    rw [layout.1 _,addr,(labels b 1 _).2,physical,one_mul,one_mul] at e
    exact constants.1 e.symm

/--
id: F5930
from: [I0785, F5919, F5928, F5867]
keywords: [typed support, 17-bit gap, paired mass, modular label]

One covered gap supplies the current and predecessor mass at the
same canonical integer. This assertion has no gate premise.
-/
theorem gap (b : Book) (x : Base) (i : Line) (h : addr b (unpack i)=code true x) :
    Q4Mass.Address b.mass x (here b x) (prev b x) := by
  cases e : unpack i with
  | inl g =>
    rw [e,addr,separate] at h
    obtain rfl := h.2
    have eq : (g.val:Base).val=g.val :=
      ZMod.val_natCast_of_lt (by unfold RoundTie.P; omega)
    exact ⟨g.val,by unfold SharedDivisor.low; omega,by simp,by simp [here,eq],by simp [prev,eq]⟩
  | inr s =>
    rw [e,addr,separate] at h
    cases h.1

/--
id: F5931
from: [I0785, F5882, F5919, F5928]
keywords: [typed support, activation, integer coverage, dictionary]

An unmarked key cannot use any of the gap slots. Conclude its
registered activation after the range proof.
-/
theorem gate (b : Book) (o : Bounded b.ext) (x : Base) (i : Line)
    (h : addr b (unpack i)=code false x) :
    Q4Gate.Covered b.gate x (atKey b.gate b.ext x) := by
  apply covered _ _ o
  cases e : unpack i with
  | inl g =>
    rw [e,addr,separate] at h
    cases h.1
  | inr s =>
    rw [e,addr,separate] at h
    exact ⟨s,h.2⟩

end
end Akita.Q4Labels
