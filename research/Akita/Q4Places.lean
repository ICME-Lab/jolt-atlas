import Akita.Q4Mixed

/-! I0791. Exact positions of the two families in the 28-bit
product. The KEY rows used for scalar products still carry energy. -/
namespace Akita.Q4Places
open Q4Twist Q4Scatter RowCheck
open Q4Packing (Pos)
noncomputable section
abbrev UnitCell := Head × Pos × J
abbrev Causal := Q4Packing.Head × Pos × J
abbrev Scalar := Head × Pos × Fin 7
abbrev Other := Causal ⊕ Scalar

def serial (g : Head) : ℕ :=
  match g.2 with
  | .inl i => 32*g.1.val+i.val
  | .inr i => 1152+8*g.1.val+i.val
def index (plane : ℕ) (t : Pos) (lane : ℕ) := bits 28 (524288*plane+512*t.val+lane)
def unit (i : UnitCell) :=
  index (serial i.1/4) i.2.1 (128*(serial i.1%4)+i.2.2.val)
def embed (i : Causal) : UnitCell := ((i.1.1,.inl i.1.2),i.2)
def extra (i : Scalar) :=
  index (288+3*i.2.2.val+Q4Twist.id i.1/512) i.2.1 (Q4Twist.id i.1%512)
def other : Other → Row 28 := Sum.elim (unit ∘ embed) extra

/--
id: F6088
from: [I0791, F6050]
keywords: [28-bit cube, plane index, lane, time, low bits]

The three axes are recoverable even in the presence of padding.
-/
theorem recover {p q i j : ℕ} {t u : Pos} (hp : p<512) (hq : q<512)
    (hi : i<512) (hj : j<512) (e : index p t i=index q u j) :
    p=q ∧ t=u ∧ i=j := by
  have h := distinguish (n:=28) (524288*p+512*t.val+i) (524288*q+512*u.val+j)
    (by norm_num; omega) (by norm_num; omega) (congrFun e)
  exact ⟨by omega,Fin.ext (by omega),by omega⟩

/--
id: F6089
from: [I0791, F6081, E05214]
keywords: [physical key order, query order, layer, head number, scalar slot]

The head-major tag numbering and the query-major energy order are
two distinct injections, each covering 1440 possible positions.
-/
theorem ids : Function.Injective Q4Twist.id ∧ Function.Injective serial ∧
    ∀ g, serial g<1440 := by
  refine ⟨?_,?_,?_⟩
  · rintro ⟨l,i|i⟩ ⟨m,j|j⟩ h <;> simp only [Q4Twist.id,num,Prod.mk.injEq,
      Sum.inl.injEq,Sum.inr.injEq,Fin.ext_iff] at * <;> omega
  · rintro ⟨l,i|i⟩ ⟨m,j|j⟩ h <;> simp only [serial,Prod.mk.injEq,
      Sum.inl.injEq,Sum.inr.injEq,Fin.ext_iff] at * <;> omega
  rintro ⟨l,i|i⟩ <;> simp only [serial] <;> omega

/--
id: F6090
from: [I0791, F6088, F6089]
keywords: [energy, key slots, 360 planes, 128 channels]

Each restored input contributes one square at a distinct physical
site. The gain exponent shares its entire head.
-/
theorem unique : Function.Injective unit := by
  rintro ⟨g,t,i⟩ ⟨h,u,j⟩ e
  have := ids.2.2 g
  have b := ids.2.2 h
  simp only [unit] at e
  obtain ⟨p,rfl,q⟩ := recover (by omega) (by omega) (by omega) (by omega) e
  have e₁ : g=h := ids.2.1 (show serial g=serial h by omega)
  have e₂ : i=j := Fin.ext (show i.val=j.val by omega)
  rw [e₁,e₂]

/--
id: F6091
from: [I0791, F6081, F6088, F6089, E05213]
keywords: [seven products, three planes, scalar head, padding]

The scalar layer uses exactly the region from plane 288 through
308 with the 96 spare lanes in every third plane left inactive.
-/
theorem distinct : Function.Injective extra ∧
    ∀ i : Scalar, 288+3*i.2.2.val+Q4Twist.id i.1/512≤308 := by
  have size (g : Head) := (sizes g).2.1
  constructor
  · rintro ⟨g,t,i⟩ ⟨h,u,j⟩ e
    have a := size g
    have b := size h
    simp only [extra] at e
    obtain ⟨p,rfl,q⟩ := recover (by omega) (by omega) (by omega) (by omega) e
    have e₁ : g=h := ids.1 (show Q4Twist.id g=Q4Twist.id h by omega)
    have e₂ : i=j := Fin.ext (show i.val=j.val by omega)
    rw [e₁,e₂]
  intro i
  have := size i.1
  omega

/--
id: F6092
from: [I0791, F6090, F6091, F6088, F6085]
keywords: [attention, hidden row product, separate addresses, common cube]

No causal product shares a secondary address with a scalar
product. This statement does not exclude energy contributions.
-/
theorem secondary : Function.Injective other := by
  have sep (i : Causal) (j : Scalar) : unit (embed i)≠extra j := by
    have u := (distinct.2 j)
    intro e
    simp only [unit,embed,serial,extra] at e
    have h := (recover (by omega) (by omega) (by omega) (by omega) e).1
    omega
  rintro (i|i) (j|j) e
  · have d : embed i=embed j := unique e
    rcases i with ⟨⟨l,q⟩,p⟩
    rcases j with ⟨⟨m,r⟩,s⟩
    simp only [embed,Prod.mk.injEq,Sum.inl.injEq] at d
    simp [d.1.1,d.1.2,d.2]
  · exact (sep _ _ e).elim
  · exact (sep _ _ e.symm).elim
  · exact congrArg Sum.inr (distinct.1 e)

end
end Akita.Q4Places
