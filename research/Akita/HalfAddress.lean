import Akita.UsefulStep

/-! I0713. Two overlapping halves, with duplicate edge positions
for optional steps. One function serves both explicit addresses. -/
namespace Akita.HalfAddress
open SharedDivisor (low)
open UsefulStep OutwardPair KeepPrice
open RadiusCrossing (rn)

def band (d : ℤ) := 402653184≤d ∧ d≤805306367
abbrev small := low 16384
abbrev wide := low 65536
def flag (v : ℤ) := if v<8192 then (-1:ℤ) else if v<57344 then 0 else 1
def localPos (l : ℤ) := l-8192-8192*flag l
def start (d u : ℤ) := 49152*u+(d-805306368)*(1+flag u)
def offset (d u l : ℤ) := start d u+localPos l
def now (b u : ℤ) := b-8192-flag u
def prev (b u l : ℤ) := now b u+flag l
def source (d b u l : ℤ) := d*now b u+offset d u l-d/2
def box (b u l : ℤ) := small b ∧ small u ∧ wide l

/--
id: F5319
from: [I0695, I0713, E05102]
keywords: [three high bits, fixed quotient, high band, half bit]

The same function uses three high bits on the wide word and one
on the small one. The reference range lies inside the band.
-/
theorem bits (v : ℤ) :
    (wide v → flag v=v/8192/7-(if v/8192=0 then 1 else 0)) ∧
    (small v → flag v=v/8192-1) ∧ (720995226≤v → v≤805224406 → band v) := by
  unfold wide small low flag band
  split_ifs <;> omega

/--
id: F5320
from: [I0713, F5319, E05102]
keywords: [duplicated edges, signed jump, short stride, word safety]

The wide word always decodes to a valid position inside a chunk
and a step in the ternary alphabet.
-/
theorem inner (l : ℤ) (w : wide l) :
    low 49152 (localPos l) ∧ |flag l|≤1 := by
  unfold wide low at w
  unfold low localPos flag
  rw [abs_le]
  split_ifs <;> omega

/--
id: F5321
from: [I0713, F5320, E05102, E05104]
keywords: [two halves, signed address, full box, nearest rounding]

Every triple is safe for the current rounding. No promise on
the signs of the two scores is used here.
-/
theorem safe (d b u l : ℤ) (hd : band d) (w : box b u l) :
    |now b u|≤8192 ∧ |prev b u l-now b u|≤1 ∧ low d (offset d u l) ∧
      rn (source d b u l) d=now b u := by
  obtain ⟨sb,su,wl⟩ := w
  obtain ⟨t,j⟩ := inner l wl
  unfold band at hd
  unfold small low at sb su
  unfold low at t
  have bounds : |now b u|≤8192 ∧ low d (offset d u l) := by
    rw [abs_le]
    unfold now offset low start flag
    split_ifs <;> omega
  refine ⟨bounds.1,by simpa only [prev,add_sub_cancel_left] using j,bounds.2,?_⟩
  rw [interval _ _ _ (by omega)]
  have e : unsigned (source d b u l) (now b u) d=offset d u l := by
    unfold unsigned source
    omega
  rw [e]
  exact bounds.2

/--
id: F5322
from: [I0713, F5317, F5320, E05102]
keywords: [duplicate chunk, low address, prescribed change, boundary]

An ordinary position may always stay unchanged, with additional
choices at the first and last 8192 positions.
-/
theorem duplicate (t j : ℤ) (ht : low 49152 t)
    (edge : j=0 ∨ (j= -1 ∧ t<8192) ∨ (j=1 ∧ 40960≤t)) :
    ∃ l, wide l ∧ localPos l=t ∧ flag l=j := by
  unfold low at ht
  rcases edge with h|h|h
  · refine ⟨t+8192,?_⟩
    unfold wide low localPos flag
    split_ifs <;> omega
  · refine ⟨t,?_⟩
    unfold wide low localPos flag
    split_ifs <;> omega
  · refine ⟨t+16384,?_⟩
    unfold wide low localPos flag
    split_ifs <;> omega

/--
id: F5323
from: [I0713, F5318, F5319, E05097, E05102, E05104]
keywords: [center overlap, radius cap, two halves, 14-bit address]

Both halves cover the central residual. Choose the half that can
express the current direction at each of its signed endpoints.
-/
theorem split_half (d h y : ℤ) (hd : band d) (hy : low d y) (hh : |h|≤8192)
    (inward : (h=8192 → y≤d/2) ∧ (h= -8192 → d/2≤y)) :
    ∃ b u t, small b ∧ small u ∧ low 49152 t ∧ now b u=h ∧ start d u+t=y ∧
      t≤y ∧ y-d+49152≤t := by
  unfold band at hd
  unfold low at hy
  rw [abs_le] at hh
  by_cases left : y≤d/2 ∧ h≠ -8192
  · refine ⟨h+8191,y/49152,y%49152,?_⟩
    have f : flag (y/49152)= -1 := if_pos (by omega)
    unfold small low now start
    rw [f]
    omega
  · have r : d/2≤y ∧ h≠8192 := by omega
    let v := y-d+402653184
    have lo : 0≤v ∧ v<402653184 := by unfold v; omega
    refine ⟨h+8192,v/49152+8192,v%49152,?_⟩
    have f : flag (v/49152+8192)=0 := by unfold flag; split_ifs <;> omega
    unfold small low now start
    rw [f]
    unfold v
    omega

/--
id: F5324
from: [I0712, I0713, F5316, F5317, F5318, F5322, F5323, E05102]
keywords: [complete cell, retained predecessor, two explicit words, virtual base]

Every nonlosing legal pair of nearest current and optional prior
directions satisfying the endpoint signs has a 44-bit address.
-/
theorem realize (x h k d : ℤ) (hd : band d) (n : rn x d=h)
    (inward : (h=8192 → unsigned x h d≤d/2) ∧ (h= -8192 → d/2≤unsigned x h d))
    (ok : legal 8192 h k) (gain : 0≤cost x (d-1) k h) :
    ∃ b u l, box b u l ∧ now b u=h ∧ prev b u l=k ∧ source d b u l=x := by
  have pos : 0<d := by have := hd.1; omega
  obtain ⟨b,u,t,sb,su,lt,cur,startEq,p,q⟩ :=
    split_half d h _ hd ((interval x h d pos).mp n) ok.1 inward
  have e := UsefulStep.edge _ _ _ _ _ ok gain
  obtain ⟨l,wl,v,j⟩ := duplicate t (k-h) lt (by omega)
  refine ⟨b,u,l,⟨sb,su,wl⟩,cur,?_,?_⟩
  · rw [prev,cur,j]
    omega
  · rw [source,cur,offset,v,startEq]
    unfold unsigned
    omega

end Akita.HalfAddress
