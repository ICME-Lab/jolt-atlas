import Akita.Q4Local

/-! I0792. Physical low words, optional bank, and the two wide
range addresses for each of the 191365120 state coordinates. -/
namespace Akita.Q4Bank
open Q4Sheet Q4Choice Q4Local Q4Raw Q4Field Q4State Q4Digits
open Q4Packing (Pos)
open scoped Q4Field
noncomputable section

abbrev Plan := Place → Mode
def block (u : Place) (i : Channel) := 5*u.1.val+i.val/512
def loc (u : Place) (i : Channel) := site (3069+block u i) u.2.val i.val
def guard (u : Place) (i : Channel) := site (3434+block u i) u.2.val i.val
def slot : Mode → Fin 2048 | none => 0 | some r => r.slot
def chunk (m : Mode) (i : Channel) := 5*((slot m).val/1024)+i.val/512
def partner (m : Mode) (i : Channel) := site (2849+chunk m i) (slot m).val i.val
def lo (x : Raw) (u : Place) (i : Channel) := byte x (365+block u i) u.2.val i.val
def hi (x : Raw) (m : Mode) (i : Channel) := byte x (1935+chunk m i) (slot m).val i.val
def ext (x : Raw) (m : Mode) (i : Channel) :=
  match m with
  | none => 0
  | some r => if 20<r.p.k then B*hi x m i else 0

variable {k : ℕ} (a : Candidate k) (d : Plan) (u : Place) (i : Channel)
def fields := Q4Sheet.read (get a.x u)
def X := state a u.1.val u.2.val
def H := Q4State.h a u.1.val u.2.val
def source := lo a.x u i+ext a.x (d u) i
def digit := virtual (fields a u) (d u) (X a u i) (H a u i) (source a d u i)
def second := digit a d u i+1048576-(limit (fields a u) (d u):Base)
def agrees (z : Q4Words.Source) := ∀ r j,
  z.word (loc r j)=digit a d r j ∧ z.word (guard r j)=second a d r j ∧
  (bank (d r) → z.word (partner (d r) j)=((hi a.x (d r) j+B-16:ℤ):Base))
def checkedPlan := ∀ r, allowed r.1.val (d r)
def checks := ∀ r, ∀ h : Short (fields a r), Tests (fields a r) (d r) r.1.val h
def stats := ∀ r, Statistics (fields a r) (d r) r.1.val (X a r) (H a r)

variable {a d} {z : Q4Words.Source}

/--
id: F6119
from: [I0792, F5924, F6060]
keywords: [wide virtual words, 20-bit sites, tag, range table]

Use the tagged alphabet for every high virtual word and guard.
-/
theorem wide (ok : Q4Words.valid z) {p : ℕ} (hp : 3069≤p ∧ p<4096)
    (i j : ℕ) {x : Base} (e : z.word (site p i j)=x) :
    Q4Early.Lift W x := by
  have q : Q4Words.wide (site p i j)=true := by
    simp only [Q4Words.wide,site,Q4Raw.idx,Nat.mod_eq_of_lt hp.2,decide_eq_true_eq]
    exact hp.1
  have h := ok (site p i j)
  rw [q,e] at h
  exact h

/--
id: F6120
from: [I0792, F6017, F6082, F5843]
keywords: [bank, four high bits, shared low word, inactive row]

Both the direct slot and the narrow complementary address are
needed for a 4-bit bank word. The slot counter uses ten planes.
-/
theorem banked (ln : Linked a.x z) (ok : Q4Words.valid z) (lay : agrees a d z) :
    (¬bank (d u) → source a d u i=lo a.x u i) ∧
    (bank (d u) → ∃ r, checked B 16 r ∧ source a d u i=lo a.x u i+B*r) := by
  have small : chunk (d u) i<10 := by unfold chunk; omega
  have narrowHi := (narrow ln ok (1935+chunk (d u) i) (slot (d u)).val i.val
    (by unfold Direct; omega)).1
  constructor
  · intro h
    unfold source ext
    cases m : d u <;> simp [m,bank] at h ⊢
    simp [h]
  intro h
  have side := Q4Twist.wordAt ok (p:=2849+chunk (d u) i) (by omega) _ _
    ((lay u i).2.2 h)
  obtain ⟨l,hl,b⟩ := side
  refine ⟨hi a.x (d u) i,⟨narrowHi,l,hl,b⟩,?_⟩
  unfold source ext
  cases m : d u <;> simp [m,bank] at h ⊢
  intro e
  omega

/--
id: F6121
from: [I0792, F6017, F6019, F6119, F6120, F6115]
keywords: [virtual digit, complementary range, physical height, aligned source]

All coordinate premises of the single-row rule are consequences
of exact addressing and the common certified range table.
-/
theorem cell (ln : Linked a.x z) (ok : Q4Words.valid z) (lay : agrees a d z) :
    Cell (fields a u) (d u) (X a u i) (H a u i) := by
  have b : block u i<365 := by unfold block; omega
  have l := (narrow ln ok (365+block u i) u.2.val i.val (.inl (by omega))).1
  obtain ⟨v,hv,vx⟩ := wide ok (p:=3069+block u i) (by omega) _ _ (lay u i).1
  obtain ⟨r,hr,rx⟩ := wide ok (p:=3434+block u i) (by omega) _ _ (lay u i).2.1
  obtain ⟨x,y⟩ := banked u i ln ok lay
  refine ⟨(reads ln ok a.δ a.edits u.2.val).1 u.1.val (by omega) i,
    lo a.x u i,v,source a d u i,l,x,y,⟨hv,r,hr,?_⟩,vx⟩
  rw [rx,second,← vx,Int.cast_sub,Int.cast_add]
  norm_num [W]

/--
id: F6122
from: [I0792, F6111, F6118, F6121, F6049]
keywords: [all directions, 73 stages, full trace, common range table, two branches]

Only the 24 local algebraic tests and the three projected
statistics remain after the explicit physical range interface.
-/
theorem rows (ln : Linked a.x z) (ok : Q4Words.valid z) (lay : agrees a d z)
    (ad : checkedPlan d) (f : checks a d) (e : stats a d) : Q4Even.Rows a := by
  intro s hs t ht
  let u : Place := (⟨s,by omega⟩,⟨t,ht.trans_le a.r.fit⟩)
  exact Q4Local.valid (f u (packed ln ok u).1) (ad u) (e u) (fun j => cell u j ln ok lay)

end
end Akita.Q4Bank
