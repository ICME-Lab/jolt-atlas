import Akita.Q4Moments

/-! I0792. Read the physical direction data as integers even before
membership. Do not constrain the four-limb inverse to be canonical. -/
namespace Akita.Q4Sheet
open Q4Field Q4Raw Q4Digits Q4Direction SharedDivisor
open Q4Packing (Pos)
open scoped Q4Field
noncomputable section

abbrev Stage := Fin 73
abbrev Place := Stage × Pos
abbrev Bytes := ℕ → ℤ

def get (x : Raw) (u : Place) (i : ℕ) :=
  byte x (2014+i%56/4) u.2.val (128*(i%4)+u.1.val)
def pair (v : Bytes) (i : ℕ) (a : ℤ) := v i+a*v (i+1)
def triple (v : Bytes) (i : ℕ) (a : ℤ) := v i+65536*v (i+1)+a*v (i+2)
def quad (v : Bytes) (i : ℕ) (a : ℤ) := triple v i (2^32)+a*v (i+3)

structure Fields where
  a : Q4Band.I → ℤ
  j : ℤ
  gap : ℤ
  q : ℤ
  d : ℤ
  inv : ℤ
  slack : ℤ
  v : ℤ
  w : ℤ
  h : ℤ
  l : ℤ
  y : ℤ
  r : ℤ
  h' : ℤ
  l' : ℤ
  y' : ℤ
  r' : ℤ

def read (v : Bytes) : Fields :=
  ⟨fun i => v i.val,v 13,v 14,v 15,triple v 16 (2^32),quad v 19 (2^48),
   pair v 23 1024,quad v 25 (2^44),quad v 29 (2^44),
   pair v 33 511,pair v 35 511,triple v 37 (2^20),triple v 40 (2^20),
   pair v 43 511,pair v 45 511,triple v 47 (2^20),triple v 50 (2^20)⟩

structure Short (u : Fields) : Prop where
  selector : ∀ i, low B (u.a i)
  j : low B u.j
  gap : low B u.gap
  q : low B u.q
  d : low (2^48) u.d
  slack : 0≤u.slack ∧ u.slack≤65535*1025
  v : DirectionSlack.quad u.v
  w : DirectionSlack.quad u.w
  first : low (2^25) u.h ∧ low (2^25) u.l ∧ low (2^37) u.y ∧ low (2^37) u.r
  second : low (2^25) u.h' ∧ low (2^25) u.l' ∧ low (2^37) u.y' ∧ low (2^37) u.r'

variable {u : Fields}
def header (s : Short u) : Q4Band.Header :=
  ⟨u.a,u.j,u.gap,u.q,u.d,s.selector,s.j,s.gap,s.q,s.d⟩
def top (s : Short u) : Cut := ⟨u.h,u.l,u.y,u.r,s.first⟩
def bottom (s : Short u) : Cut := ⟨u.h',u.l',u.y',u.r',s.second⟩

/--
id: F6110
from: [I0792, F4225, F5500, E05586]
keywords: [physical digits, overlapping coefficients, slack, cut, four words]

All packed lengths used by the private certificates follow from
the individual word checks. No uniqueness of overlapping digits
is required. The inverse has no integer bound premise.
-/
theorem short (v : Bytes) (h : ∀ i, low B (v i)) : Short (read v) := by
  have two (i) : low (2^25) (pair v i 511) :=
    ((PrivateBand.short 0).2.2 _ _ _ (h i) (h (i+1)) (h (i+2))).1
  have three (i) : low (2^37) (triple v i (2^20)) :=
    ((PrivateBand.short 0).2.2 _ _ _ (h i) (h (i+1)) (h (i+2))).2
  have four (i) : DirectionSlack.quad (quad v i (2^44)) :=
    ⟨_,_,_,_,h i,h (i+1),h (i+2),h (i+3),rfl⟩
  refine ⟨fun i => h i.val,h 13,h 14,h 15,?_,?_,four 25,four 29,
    ⟨two 33,two 35,three 37,three 40⟩,⟨two 43,two 45,three 47,three 50⟩⟩
  · have a := h 16
    have b := h 17
    have c := h 18
    change low _ (v 16+65536*v 17+2^32*v 18)
    unfold low B at *
    omega
  have a := h 23
  have b := h 24
  simp only [read,pair,show 23+1=24 by decide]
  unfold low B at a b
  omega

/--
id: F6111
from: [I0792, F6017, F6110]
keywords: [physical band, direct range, 14 planes, stage, signed word]

Every stage and position obtains its words from the same direct
part of the signed trace. The unused final three lanes are inert.
-/
theorem packed {x : Raw} {z : Q4Words.Source} (ln : Linked x z)
    (ok : Q4Words.valid z) (u : Place) :
    Short (read (get x u)) ∧ ∀ j<53,
      get x u j=byte x (2014+j/4) u.2.val (128*(j%4)+u.1.val) := by
  constructor
  · apply short
    intro i
    exact (narrow ln ok (2014+i%56/4) u.2.val (128*(i%4)+u.1.val) (Or.inr (Or.inr ⟨by omega,by omega⟩))).1
  intro j hj
  rw [get,Nat.mod_eq_of_lt (show j<56 by omega)]

end
end Akita.Q4Sheet
