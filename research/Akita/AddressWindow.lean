import Akita.SharedDivisor

/-! I0699. Restrict one digit while keeping a complete word of
lower digits. The interval argument has no divisibility or sign
condition on the public offset. -/
namespace Akita.AddressWindow
open SharedDivisor (low)

def start (K T hi : ℤ) := max 0 (min (K-T) (hi+1-T))
def last (b R z L : ℤ) := (R-z-L)/b

/--
id: F4990
from: [I0697, I0699, F4936, F4945, E04951, E04952]
keywords: [affine displacement, interval support, signed offset, integer division]

When displacements fill the interval, these are exactly the
usable compensation values, even if some endpoints are negative.
-/
theorem support (b R z L U k : ℤ) (hb : 0<b) (hr : 0≤R) (ord : L≤U) :
    (∃ d, L≤d ∧ d≤U ∧ |z+d+b*k|≤R) ↔
      -last b R (-z) (-U) ≤ k ∧ k ≤ last b R z L := by
  unfold last
  rw [neg_le,Int.le_ediv_iff_mul_le hb,Int.le_ediv_iff_mul_le hb,neg_mul,mul_comm k b]
  constructor
  · rintro ⟨d,dl,du,h⟩
    rw [abs_le] at h
    omega
  · intro h
    exact ⟨max L (-R-z-b*k),by omega,by omega,abs_le.mpr (by omega)⟩

/--
id: F4991
from: [I0699, E04951, E04952]
keywords: [clipped start, alphabet inclusion, nonnegative interval, upper saturation]

Clipping either end preserves the inclusion of the whole
smaller alphabet and retains every needed old index.
-/
theorem clip (K T hi : ℤ) (size : T ≤ K) :
    (0 ≤ start K T hi ∧ start K T hi+T ≤ K) ∧
    ∀ k, low K k → k≤hi → hi<k+T → low T (k-start K T hi) := by
  unfold start low
  exact ⟨by omega,fun _ _ _ _ => by omega⟩

/--
id: F4992
from: [I0699, F4990, F4991, E04951, E04952]
keywords: [compensation range, displacement spread, closed interval, signed direction]

A bound on the spread alone works for all translates. Only
displacements actually used by the author need be bounded.
-/
theorem retain (b R z L U K T k d : ℤ) (hb : 0<b) (size : T≤K)
    (room : 2*R+1+U-L ≤ b*T) (idx : low K k)
    (drift : L≤d ∧ d≤U) (bound : |z+d+b*k|≤R) :
    low T (k-start K T (last b R z L)) := by
  have range := (support b R z L U k hb ((abs_nonneg _).trans bound)
    (drift.1.trans drift.2)).mp ⟨d,drift.1,drift.2,bound⟩
  apply (clip K T _ size).2 k idx range.2
  apply (Int.ediv_lt_iff_lt_mul hb).mpr
  rw [abs_le] at bound
  linarith only [room,drift.2,bound.1]

/--
id: F4993
from: [I0657, I0699, F4947, F4991, E04951]
keywords: [word translation, preserved low digit, integer window, quotient reconstruction]

Subtracting a multiple of the block size truncates exactly a
window of upper digits. Translation back is total on the window.
-/
theorem translate (B K T hi : ℤ) (hb : 0<B) (size : T≤K) :
    (∀ u, low (B*T) u → low (B*K) (u+B*start K T hi)) ∧
    (∀ u, low T (u/B-start K T hi) → low (B*T) (u-B*start K T hi)) := by
  obtain ⟨l,r⟩ := (clip K T hi size).1
  constructor
  · intro u hu
    refine ⟨add_nonneg hu.1 (mul_nonneg hb.le l),?_⟩
    linarith only [hu.2,mul_le_mul_of_nonneg_left r hb.le]
  · rintro u ⟨lo,up⟩
    have h := (Int.le_ediv_iff_mul_le hb).mp (show start K T hi ≤ u/B by omega)
    have g := (Int.ediv_lt_iff_lt_mul hb).mp (show u/B < start K T hi+T by omega)
    exact ⟨by linarith only [h],by linarith only [g]⟩

end Akita.AddressWindow
