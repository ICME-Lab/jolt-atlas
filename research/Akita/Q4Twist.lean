import Akita.Q4HeadLine

/-! I0791. The same physical AUX slot participates in both virtual
digits. The virtual upper slot occupies its range address. -/
namespace Akita.Q4Twist
open Q4Raw Q4State Q4HeadLine Q4Field Q4Early Q4Packing SquaredRadius
open scoped Q4Field
noncomputable section

abbrev Head := Layer × (Q4Attention.Q ⊕ Q4Attention.KV)
abbrev J := Q4Head.J
def num : Q4Attention.Q ⊕ Q4Attention.KV → ℕ
  | .inl q => q.val
  | .inr b => 32+b.val
def id (g : Head) := 40*g.1.val+num g.2
def stripe (g : Head) := 10*g.1.val+num g.2/4
def offset (g : Head) (i : J) := 128*num g.2+i.val
def upper (g : Head) (t : Pos) (i : J) :=
  site (1522+stripe g) t.val (offset g i)
def lower (g : Head) (t : Pos) (i : J) :=
  site (2480+stripe g) t.val (offset g i)
def p (g : Head) (j : Fin 12) := 1882+3*j.val+id g/512
def addr (g : Head) (t : Pos) (j : Fin 3) :=
  site (2840+3*j.val+id g/512) t.val (id g)

def half : Base := 9223372036854775779
def inv : Base := (65536:Base)⁻¹
def hi (f : Line) (x o a : Base) := a+s f*(x-a)+z f*(half-o)
def lo (f : Line) (x o a : Base) :=
  x+half*(d f-1+s f)-d f*o-(d f-65536+c f-z f+s f*65536)*inv*a+s f*65536-z f

/--
id: F6080
from: [I0791, F4494, E05580]
keywords: [dyadic rotation, inverse, field half, both auxiliary words]

Only the two computed digits receive a range premise. The same
a appears as a field element even in the direct branch.
-/
theorem two (f : Line) (x o a : Base)
    (u : Lift 65536 (hi f x o a)) (l : Lift 65536 (lo f x o a)) :
    TwoRotary.accept (d f) (c f) (s f) (z f) x o := by
  obtain ⟨i,ei,ui⟩ := u
  obtain ⟨j,ej,lj⟩ := l
  refine ⟨a,i,j,ei,ej,?_⟩
  rw [ui,lj]
  exact TwoRotary.cleared half inv _ _ _ _ _ _ _ (by decide) (mul_inv_cancel₀ (by decide))

/--
id: F6081
from: [I0791, E05580]
keywords: [physical head, layer, Q and K, bounded index]

The same numbering fits the 1440 real scalar records and the
360 rotation planes, with 96 positions left over per scalar.
-/
theorem sizes (g : Head) :
    num g.2<40 ∧ id g<1440 ∧ stripe g<360 := by
  have h : num g.2<40 := by cases g.2 <;> simp only [num] <;> omega
  unfold id stripe
  omega

variable {k : ℕ} (a : Candidate k) (g : Head) (t : Pos)
def proj : Q4Head.Projection :=
  match g.2 with
  | .inl j => (a.m.attention g.1).query j
  | .inr j => (a.m.attention g.1).key j
def phase : Q4Head.Phase :=
  match g.2 with
  | .inl _ => (a.m.attention g.1).queryPhase t.val
  | .inr _ => (a.m.attention g.1).keyPhase t.val
def line : Line := fun j => byte a.x (p g j) t.val (id g)
def original := y a.x g.1 (num g.2) t.val
def restored := Q4Head.restore (proj a g) (original a g t)
def norm := energy (restored a g t)
def input (i : J) : Base := Q4Head.numerator (phase a g t) (restored a g t) i
def rotor := rot a.x g.1 (num g.2) t.val
def aux (i : J) := word a.x (1522+stripe g) t.val (offset g i)
def high (i : J) := hi (line a g t) (input a g t i) (rotor a g t i) (aux a g t i)
def low (i : J) := lo (line a g t) (input a g t i) (rotor a g t i) (aux a g t i)
def errs (j : Fin 7) := tests (line a g t) (norm a g t) j
def Agrees (v : Q4Words.Source) := ∀ h t,
  (∀ j, v.word (addr h t j)=limbs (line a h t) j) ∧
  ∀ i, v.word (upper h t i)=high a h t i ∧ v.word (lower h t i)=low a h t i
def Clear := ∀ h t j, errs a h t j=0

variable {a} {v : Q4Words.Source}

/--
id: F6082
from: [I0791, F5924, F6016]
keywords: [virtual range, site, narrow, unsigned]

A virtual slot in the first 3069 planes supplies an actual word.
-/
theorem wordAt (ok : Q4Words.valid v) {p : ℕ} (hp : p<3069) (i j : ℕ)
    {x : Base} (e : v.word (site p i j)=x) : Lift 65536 x := by
  have w : Q4Words.wide (site p i j)=false := by
    simp only [Q4Words.wide,site,idx,Nat.mod_eq_of_lt (show p<4096 by omega),
      decide_eq_false_iff_not]
    omega
  have h := ok (site p i j)
  rw [w,e] at h
  exact h

/--
id: F6083
from: [I0791, F6017, F6019, F6079, F6080, F6081, F6082, F5864]
keywords: [single rotary head, authenticated split digits, complete dyadic certificate]

The seven scalar checks and the three plus 256 virtual words of
a row suffice for the head checks at all 128 physical channels.
-/
theorem one (ln : Linked a.x v) (ok : Q4Words.valid v)
    (lay : Agrees a v) (e : Clear a) :
    Q4Head.Checks (phase a g t) (restored a g t) (rotor a g t) := by
  obtain ⟨hn,hid,hs⟩ := sizes g
  have direct (j : Fin 12) : Direct (p g j) t.val := by unfold Direct p; omega
  have short (j) := (narrow ln ok _ _ (id g) (direct j)).1
  obtain ⟨L,U,w,m⟩ := certificate (line a g t) (norm a g t) short
    (fun j => wordAt ok (p:=2840+3*j.val+id g/512) (by omega) _ _ ((lay g t).1 j))
    (e g t)
  refine ⟨_,_,L,U,_,_,_,_,w,_,_,m,fun i => ⟨?_,?_⟩⟩
  · exact (reads ln ok a.δ a.edits t.val).2.2.1 g.1 (num g.2) hn i
  exact two (line a g t) (input a g t i) (rotor a g t i) (aux a g t i)
    (wordAt ok (p:=1522+stripe g) (by omega) _ _ ((lay g t).2 i).1)
    (wordAt ok (p:=2480+stripe g) (by omega) _ _ ((lay g t).2 i).2)

/--
id: F6084
from: [I0791, F6026, F6083]
keywords: [all rotary rows, full attention, hidden branch, shared key]

All 32 queries and eight keys in every layer and position are
derived from their own fixed factors.
-/
theorem all (ln : Linked a.x v) (ok : Q4Words.valid v)
    (lay : Agrees a v) (e : Clear a) : Q4Even.Twist a := by
  intro l t ht
  exact ⟨fun i => one (l,.inl i) ⟨t,ht⟩ ln ok lay e,
    fun i => one (l,.inr i) ⟨t,ht⟩ ln ok lay e⟩

end
end Akita.Q4Twist
