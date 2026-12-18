import Akita.WindowWidth

/-! I0699. A variable upper alphabet with the original table
corrections and an unchanged virtual low digit. -/
namespace Akita.WindowPair
open StripPair StripGrid StripAddress AddressWindow NearComparison
open SharedDivisor (low)
variable {a b E : ℤ}

def shift (p : Plan a b E) (t e : ℤ) :=
  start (K p.m) t (last b 8192 (p.z e) (lower p.m a b p.v))
def old (p : Plan a b E) (t u w : ℤ) :=
  u+B p.m*shift p t (branch a E (w/8))
def valid (p : Plan a b E) (t u w l : ℤ) :=
  low (B p.m*t) u ∧ low 65536 w ∧ low 65536 l

/--
id: F4998
from: [I0657, I0697, I0699, F4947, F4953, F4954, E04951, E04954]
keywords: [affine correction, unchanged low, translated address, shared scale]

A displacement by whole blocks moves the direction and source
by two public multiples. Carries of the upper digit need no
additional table function, even across signed offsets.
-/
theorem correction (p : Plan a b E) (u w s : ℤ) :
    dir p (u+B p.m*s) w=dir p u w+b*s ∧
    top p (u+B p.m*s) w=top p u w+a*s := by
  have hb := (StripAddress.sizes p.m p.shape.first p.shape.last).1
  have eq : digit p.m (u+B p.m*s) w 0=digit p.m u w 0 := by
    simp only [digit,Int.add_mul_emod_self_left]
  have hd : dir p (u+B p.m*s) w=dir p u w+b*s := by
    unfold dir k
    rw [eq,Int.add_mul_ediv_left _ _ hb.ne']
    ring
  refine ⟨hd,?_⟩
  unfold top
  rw [hd,eq,show ∀ y : ℤ, y+a*(dir p u w+b*s)=y+a*dir p u w+b*(a*s) by intro; ring,
    Int.add_mul_ediv_left _ _ p.shape.pos.ne']

/--
id: F4999
from: [I0697, I0699, F4948, F4998, E04951, E04954]
keywords: [fixed indicators, two endpoint flags, public coefficients, affine selection]

Any correction selected by the signed endpoint can be expanded
in the same two fixed equality indicators and a constant.
-/
theorem flags (a E g : ℤ) (f : ℤ → ℤ) :
    f (branch a E g)=f 0+
      (f (branch a E 8190)-f 0)*(if g=8190 then 1 else 0)+
      (f (branch a E 8191)-f 0)*(if g=8191 then 1 else 0) := by
  by_cases h : g=8190
  · rw [h]
    norm_num
  by_cases h' : g=8191
  · rw [h']
    norm_num
  simp [branch,h,h']

/--
id: F5000
from: [I0697, I0699, F4947, F4955, F4993, E04951]
keywords: [smaller word, raw direction, arbitrary keys, signed edges]

Every address of the shortened alphabet still satisfies the
short signed comparisons and the preliminary direction cap.
-/
theorem sound (p : Plan a b E) (t u w l : ℤ) (sz : t ≤ K p.m)
    (sm : valid p t u w l) :
    |dir p (old p t u w) w|≤524288 ∧ edges a E (dir p (old p t u w) w)
      (b*(top p (old p t u w) w+l)-a*dir p (old p t u w) w) := by
  obtain ⟨pos,_,len⟩ := StripAddress.sizes p.m p.shape.first p.shape.last
  apply StripPair.sound
  refine ⟨?_,sm.2⟩
  rw [← len]
  exact (translate _ _ _ _ pos sz).1 u sm.1

/--
id: F5001
from: [I0697, I0699, F4945, F4947, F4949, F4956, F4992, F4993, E04951, E04954]
keywords: [complete restricted alphabet, translated compensation, identical direction, exact source]

Every old word producing a required direction has a preimage
regardless of its endpoint tag, residual choices and tie status.
-/
theorem preimage (p : Plan a b E) (t u w l : ℤ) (sz : t ≤ K p.m)
    (room : 16385+upper p.m a b p.v-lower p.m a b p.v≤b*t)
    (sm : small u w l) (cap : |dir p u w|≤8192) :
    ∃ r, valid p t r w l ∧ old p t r w=u := by
  obtain ⟨pos,_,_⟩ := StripAddress.sizes p.m p.shape.first p.shape.last
  obtain ⟨cell,idx⟩ := StripAddress.read p.m u w 0 p.shape.first p.shape.last
    ⟨sm.1,sm.2.1,by unfold low; decide⟩
  have drift := (frame p.m a b p.v p.shape).band _ cell
  have there := retain b 8192 (p.z (branch a E (w/8))) _ _ _ t _ _
    p.shape.pos sz room idx drift cap
  exact ⟨_,⟨(translate _ _ _ _ pos sz).2 u there,sm.2⟩,sub_add_cancel _ _⟩

/--
id: F5002
from: [I0697, I0698, I0699, F4956, F4979, F5001, E04951, E04954]
keywords: [complete author, signed short comparison, tight radius, all endpoint copies]

The same shortened alphabet works for all bounded pairs
satisfying the short edges at the chosen scale.
-/
theorem complete (p : Plan a b E) (t x h : ℤ) (sz : t ≤ K p.m)
    (room : 16385+upper p.m a b p.v-lower p.m a b p.v≤b*t)
    (ha : 0<a) (cap : |h|≤8192) (ok : edges a E h (b*x-a*h)) :
    ∃ u w l, valid p t u w l ∧ dir p (old p t u w) w=h ∧ top p (old p t u w) w+l=x := by
  obtain ⟨u,w,l,sm,eq,out⟩ := StripPair.complete p x h ha (by omega) ok
  obtain ⟨r,s,rel⟩ := preimage p t u w l sz room sm (by rw [eq]; exact cap)
  exact ⟨r,w,l,s,by rw [rel,eq],by rw [rel,out]⟩

end Akita.WindowPair
