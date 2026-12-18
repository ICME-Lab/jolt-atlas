import Akita.NearComparison

/-! I0696. Two fixed tables with row-specific linear combinations
of their columns. The second uses the parity of a doubled residual. -/
namespace Akita.NearTable
open NearComparison

def direction (h : ℤ) : ℤ := if h < 0 then -1 else if h = 0 then 0 else 1

def slot (h j : ℤ) := j=0 ∨ j=1 ∨ j=2 ∧ h=0

def offset (a E h j : ℤ) : ℤ :=
  if a%2=0 then
    if j=1 then
      if E<0 then -direction h else if E=0 then -1 else if h<0 then -1 else 1
    else if j=2 ∧ 0<E then -1 else 0
  else 0

def address (H h j : ℤ) : ℤ := if j=2 then 0 else 1+2*(h+H)+j

def shift (a E h : ℤ) : ℤ :=
  if a%2=0 then if E<0 then -direction h else if E=0 then -1 else direction h
  else 0

def radius (a E : ℤ) : ℤ := if a%2=0 ∧ 0<E then a else a-1

/--
id: F4903
from: [I0696, F4894, E04906, E04909]
keywords: [signed threshold, half tie, sign table, zero direction]

The two comparison bits are determined by sign tests alone.
-/
theorem bits (E h : ℤ) :
    (E*(2*h-1) ≤ 0 ↔ E=0 ∨ E<0 ∧ 0<h ∨ 0<E ∧ h≤0) ∧
    (0 < E*(2*h+1) ↔ E<0 ∧ h<0 ∨ 0<E ∧ 0≤h) := by
  rw [mul_nonpos_iff,mul_pos_iff]
  omega

/--
id: F4904
from: [I0696, F4895, F4903, E04909]
keywords: [joint lookup, three slots at zero, signed offset, fixed table]

One dictionary gives exactly the allowed offsets at every
direction. The extra slot is confined to the zero direction.
-/
theorem table (a E h e : ℤ) :
    mark a E h e ↔ ∃ j, slot h j ∧ offset a E h j=e := by
  have cases : (∃ j, slot h j ∧ offset a E h j=e) ↔
      offset a E h 0=e ∨ offset a E h 1=e ∨ h=0 ∧ offset a E h 2=e := by
    constructor
    · rintro ⟨j,hj,w⟩
      rcases hj with rfl|rfl|⟨rfl,r⟩
      · exact .inl w
      · exact .inr (.inl w)
      · exact .inr (.inr ⟨r,w⟩)
    · rintro (w|w|⟨r,w⟩)
      · exact ⟨0,.inl rfl,w⟩
      · exact ⟨1,.inr (.inl rfl),w⟩
      · exact ⟨2,.inr (.inr ⟨rfl,r⟩),w⟩
  rw [cases,mark,(bits E h).1,(bits E h).2]
  simp [offset,direction]
  split_ifs <;> omega

/--
id: F4905
from: [I0696, F4904, E04909]
keywords: [joint address, exact table size, integer direction, three slots]

The image of the joint address is the entire stated interval.
-/
theorem image (H k : ℤ) (hh : 0 ≤ H) :
    (∃ h j, |h| ≤ H ∧ slot h j ∧ address H h j=k) ↔ 0≤k ∧ k<4*H+3 := by
  unfold slot address
  constructor
  · rintro ⟨h,j,bd,s,e⟩
    rw [abs_le] at bd
    split at e <;> omega
  · intro bd
    by_cases z : k=0
    · exact ⟨0,2,by simpa,by omega,by simp [z]⟩
    exact ⟨(k-1)/2-H,(k-1)%2,abs_le.mpr (by omega),by omega,by split <;> omega⟩

/--
id: F4906
from: [I0696, F4904, F4905, E04909]
keywords: [joint address, table decoding, injective encoding, fixed lookup]

The same address recovers both the direction and the slot.
-/
theorem inject (H h j g k : ℤ) (u : |h| ≤ H) (v : |g| ≤ H)
    (s : slot h j) (t : slot g k) (eq : address H h j=address H g k) :
    h=g ∧ j=k := by
  rw [abs_le] at u v
  unfold slot at s t
  unfold address at eq
  split_ifs at eq <;> omega

/--
id: F4907
from: [I0696, F4894, F4903, E04910]
keywords: [doubled residual, sign column, deterministic shift, exact parity]

A fixed sign column replaces the choice of a slot when the
residual can be doubled. At zero both boundary decisions matter.
-/
theorem doubled (a E h y : ℤ) :
    edges a E h y ↔ |2*y-shift a E h| ≤ radius a E := by
  rw [edges,(bits E h).1,(bits E h).2,abs_le]
  unfold shift radius direction
  split_ifs <;> omega

end Akita.NearTable
