import Akita.CornerStride

/-! I0703. Project a variable final row with two strides.
An extra last entry gives a converse from the two exterior gaps. -/
namespace Akita.LongerBank
open SharedDivisor (low)
open RectangularStride (bank)

def key (m k p i j : ℤ) : Prop :=
  (low m i ∧ low k j) ∨ (i=m ∧ low (p+1) j)

def hit (W m k p c r x : ℤ) : Prop :=
  ∃ i j, key m k p i j ∧ low W (x-c*i-r*j)

variable {W m k p c r : ℤ}

/--
id: F5104
from: [I0548, I0550, I0703, F3687, F3704, E04998]
keywords: [last row, interval cover, incomplete rectangle, translated endpoints]

The final row may be shorter, equal or longer. It must reach
the old endpoint and touch the preceding union.
-/
theorem cover (hm : 1≤m) (hk : 1≤k) (hp : 0≤p) (hr : 0≤r ∧ r≤W)
    (hc : 0≤c ∧ c≤W+(k-1)*r) (reach : (k-1)*r≤c+p*r) (x : ℤ) :
    hit W m k p c r x ↔ low (W+m*c+p*r) x := by
  have prev := bank (W+(k-1)*r) m c x hm hc
  have last := bank W (p+1) r (x-c*m) (by omega) hr
  rw [show p+1-1=p by omega] at last
  have overlap : c*m≤W+(k-1)*r+(m-1)*c := by linarith only [hc.2]
  have high : W+(k-1)*r+(m-1)*c≤W+m*c+p*r := by linarith only [reach]
  have nonneg := mul_nonneg hc.1 (show 0≤m by omega)
  rw [mul_comm m c]
  rw [mul_comm m c] at high
  constructor
  · rintro ⟨i,j,⟨l,s⟩|⟨rfl,s⟩,v⟩
    · have e := prev.mp ⟨i,l,(bank W k r _ hk hr).mp ⟨j,s,v⟩⟩
      exact ⟨e.1,e.2.trans_le high⟩
    · have e := last.mp ⟨j,s,v⟩
      unfold low at *
      omega
  · intro h
    by_cases y : x<W+(k-1)*r+(m-1)*c
    · obtain ⟨i,l,t⟩ := prev.mpr ⟨h.1,y⟩
      obtain ⟨j,s,v⟩ := (bank W k r _ hk hr).mpr t
      exact ⟨i,j,.inl ⟨l,s⟩,v⟩
    · obtain ⟨j,s,v⟩ := last.mpr (by unfold low at *; omega)
      exact ⟨m,j,.inr ⟨rfl,s⟩,v⟩

/--
id: F5105
from: [I0550, I0690, I0703, F3704, F4826, F5104, E04998]
keywords: [two exterior gaps, longer final row, necessary stride, exact projection]

If the last row is strictly longer, full coverage forces both
overlaps. A missing first transition or last step leaves a hole.
-/
theorem exactImage (hw : 0<W) (hm : 1≤m) (hk : 1≤k) (hp : k≤p)
    (hc : 0≤c) (hr : 0≤r) :
    (∀ x, hit W m k p c r x ↔ low (W+m*c+p*r) x) ↔ c≤W+(k-1)*r ∧ r≤W := by
  have reach := mul_le_mul_of_nonneg_right (show k-1≤p by omega) hr
  have mc := le_mul_of_one_le_left hc hm
  have kr := mul_nonneg (show 0≤k-1 by omega) hr
  have pr := mul_nonneg (show 0≤p-1 by omega) hr
  constructor
  · intro h
    constructor
    · by_contra! large
      obtain ⟨i,j,t,v⟩ := (h (W+(k-1)*r)).mpr ⟨by omega,by omega⟩
      unfold key low at *
      have j0 : 0≤j := by omega
      have nj := mul_nonneg hr j0
      by_cases z : i=0
      · have bound := mul_le_mul_of_nonneg_left (show j≤k-1 by omega) hr
        rw [z,mul_zero] at v
        rw [mul_comm (k-1) r] at v
        omega
      · have := le_mul_of_one_le_right hc (show 1 ≤ i by omega)
        omega
    · by_contra! large
      obtain ⟨i,j,t,v⟩ := (h (W+m*c+(p-1)*r)).mpr ⟨by omega,by linarith only [large,hw]⟩
      unfold key low at *
      have b := mul_le_mul_of_nonneg_left (show i≤m by omega) hc
      by_cases z : j=p
      · have im : i=m := by omega
        rw [z,im,mul_comm c m,mul_comm r p,sub_mul,one_mul] at v
        omega
      · have a := mul_le_mul_of_nonneg_left (show j≤p-1 by omega) hr
        rw [mul_comm (p-1) r,mul_comm m c] at v
        omega
  · rintro ⟨cap,s⟩
    exact cover hm hk (by omega) ⟨hr,s⟩ ⟨hc,cap⟩ (by omega)

end Akita.LongerBank
