import Akita.LongerBank

/-! I0703. Realize the entire table with an ordinary address and
one integer-valued function even when the last row is longer. -/
namespace Akita.LongerWord
open LongerBank SharedDivisor
variable {m k p s i j : ℤ}

def f (m k s : ℤ) := min (s/k) m
def g (m k s : ℤ) := s-k*f m k s

/--
id: F5106
from: [I0545, I0550, I0703, F3669, F3704, F5104, E04997, E05001]
keywords: [clipped quotient, Cartesian support, mixed radix, last group]

The formulas recover the correct integer pair even beyond the
last ordinary block. This works for any positive last length.
-/
theorem encode (hm : 1≤m) (hk : 1≤k) (hp : 0≤p) (h : key m k p i j) :
    low (k*m+p+1) (j+k*i) ∧ f m k (j+k*i)=i ∧ g m k (j+k*i)=j := by
  have pos : 0<k := hk
  have cap := mul_nonneg pos.le (show 0≤m by omega)
  have word : low (k*m+p+1) (j+k*i) ∧ f m k (j+k*i)=i := by
    unfold f
    rcases h with ⟨a,b⟩|⟨rfl,b⟩
    · have w := (DirectionCover.split k m (j+k*i) pos).mpr ⟨j,i,b,a,rfl⟩
      rw [Int.add_mul_ediv_left _ _ pos.ne',Int.ediv_eq_zero_of_lt b.1 b.2,zero_add,
        min_eq_left a.2.le]
      unfold low at *
      omega
    · have h0 := Int.ediv_nonneg b.1 pos.le
      rw [Int.add_mul_ediv_left _ _ pos.ne',min_eq_right (by omega)]
      unfold low at *
      omega
  exact ⟨word.1,word.2,by unfold g; rw [word.2]; ring⟩

/--
id: F5107
from: [I0545, I0550, I0703, F3669, F5106, E04997]
keywords: [total decoding, no invalid address, one corner, word coverage]

No address of the stated width is unused or needs rejection.
-/
theorem decode (hm : 1≤m) (hk : 1≤k) (hp : 0≤p) (h : low (k*m+p+1) s) :
    key m k p (f m k s) (g m k s) := by
  have h' : ∃ i j, key m k p i j ∧ s=j+k*i := by
    by_cases lt : s<k*m
    · obtain ⟨j,i,b,a,e⟩ := (DirectionCover.split k m s hk).mp ⟨h.1,lt⟩
      exact ⟨i,j,.inl ⟨a,b⟩,e⟩
    · exact ⟨m,s-k*m,.inr ⟨rfl,by unfold low at *; omega⟩,by ring⟩
  obtain ⟨i,j,kij,rfl⟩ := h'
  obtain ⟨_,ef,eg⟩ := encode hm hk hp kij
  rwa [ef,eg]

def reach (W m k p c r x : ℤ) : Prop :=
  ∃ t, low (k*m+p+1) t ∧ low W (x-c*f m k t-r*g m k t)

def image (W m k p c r d : ℤ) : Prop := ∀ x, reach W m k p c r x ↔ low d x

variable {W c r d : ℤ}

/--
id: F5108
from: [I0703, F5106, F5107, E04997]
keywords: [single quotient, word projection, inverse map, residual]

The projected support uses only the address and its clipped quotient.
-/
theorem project (hm : 1≤m) (hk : 1≤k) (hp : 0≤p) (x : ℤ) :
    reach W m k p c r x ↔ hit W m k p c r x := by
  constructor
  · rintro ⟨t,h,l⟩
    exact ⟨_,_,decode hm hk hp h,l⟩
  · rintro ⟨i,j,h,l⟩
    obtain ⟨w,e,b⟩ := encode hm hk hp h
    exact ⟨_,w,by rwa [e,b]⟩

/--
id: F5109
from: [I0550, I0690, I0703, F5105, F5108, E04998, E05001]
keywords: [affine projection, maximum address, exact width, complete interval]

The largest attained integer fixes the width. The two gaps
characterize all nonnegative strides for the full image.
-/
theorem criteria (hw : 0<W) (hm : 1≤m) (hk : 1≤k) (hp : k≤p)
    (hc : 0≤c) (hr : 0≤r) :
    image W m k p c r d ↔ c≤W+(k-1)*r ∧ r≤W ∧ W+m*c+p*r=d := by
  unfold image
  have pos : 0≤p := by omega
  simp_rw [project hm hk pos]
  have e := exactImage hw hm hk hp hc hr
  constructor
  · intro h
    have high : hit W m k p c r (W+m*c+p*r-1) := by
      refine ⟨m,p,.inr ⟨rfl,by unfold low; omega⟩,?_⟩
      rw [mul_comm m c,mul_comm p r]
      unfold low
      omega
    have l := ((h _).mp high).2
    have width : d=W+m*c+p*r := by
      obtain ⟨i,j,t,v⟩ := (h (d-1)).mpr ⟨by
        have := ((h _).mp high).1
        omega, by omega⟩
      unfold key low at *
      have b := mul_le_mul_of_nonneg_right (show i≤m by omega) hc
      have a := mul_le_mul_of_nonneg_right (show j≤p by omega) hr
      rw [mul_comm c i,mul_comm r j] at v
      omega
    rw [width] at h
    exact ⟨(e.mp h).1,(e.mp h).2,width.symm⟩
  · rintro ⟨a,b,rfl⟩
    exact e.mpr ⟨a,b⟩

end Akita.LongerWord
