import Akita.ShiftCell

/-! I0695. The ordinary route uses two signed keys. At the other
positions the reader can compute the translate from a public word pair. -/
namespace Akita.RatioKeys
open ShiftCell
open RadiusCrossing (rn)

def offset (p q c B h u : ℤ) := 2*((p-c*q)*h-q*B*u)

def edge (p q c B V h u : ℤ) :=
  start (-V) (2*V) (offset p q c B h u-p) (offset p q c B h u+p) (2*q)

def test (p q c B K U V h u l : ℤ) :=
  |u| ≤ K ∧
    if -U ≤ u ∧ u < -U+2*U then inside (-V) (2*V) l else
      |edge p q c B V h u-(-V)| < 2*V ∧ inside (edge p q c B V h u) (2*V) l

/--
id: F4881
from: [I0446, I0695, F3039, F4876, E04900]
keywords: [rational cell, low word, negative half tie, unit coefficient]

The exact rounding relation at either endpoint is a signed
half-open low interval. In the virtual low the source has coefficient one.
-/
theorem cell (x h u l p q c B : ℤ) (hp : 0 < p) (rep : x=c*h+B*u+l) :
    rn (q*x) p=h ↔ (offset p q c B h u-p ≤ 2*q*l ∧ 2*q*l < offset p q c B h u+p) := by
  rw [RadiusCrossing.nearest _ _ _ hp,rep]
  unfold offset
  constructor <;> rintro ⟨a,b⟩ <;> constructor <;> linarith only [a,b]

/--
id: F4882
from: [I0691, I0693, I0695, F3039, F4836, F4837, E04889]
keywords: [ordinary high range, half step, centered scale, strict rounding]

Doubling the center and source gives half-unit uncertainty in
the old interior rule without rounding its margin upward.
-/
theorem ordinary (x h u l p q c B H U V : ℤ)
    (hp : 0 < p) (hq : 0 < q) (hb : 0 < B) (center : |2*(p-c*q)| ≤ q)
    (rep : x=c*h+B*u+l) (cap : |h| ≤ H) (hi : inside (-U) (2*U) u)
    (lo : inside (-V) (2*V) l) (room : 4*(B*U+V)+2*H+1 < 2*c) :
    rn (q*x) p=h := by
  unfold inside at hi lo
  have r := CoarseCells.residual x h u l c B U V hb rep
    (abs_le.mpr (by omega)) (abs_le.mpr (by omega))
  have err : |2*p-2*c*q| ≤ 1*q := by
    rw [show 2*p-2*c*q=2*(p-c*q) by ring,one_mul]
    exact center
  have res : |2*x-2*c*h| ≤ 2*(B*U+V) := by
    rw [show 2*x-2*c*h=2*(x-c*h) by ring,abs_mul,abs_of_pos (by decide : (0:ℤ)<2)]
    omega
  have e := abs_lt.mp (CoarseCells.interior (2*x) h (2*p) q (2*c) _ H 1 hq
    (by decide) err cap res (by linarith only [room]))
  rw [RadiusCrossing.nearest _ _ _ hp]
  constructor <;> linarith only [e.1,e.2]

/--
id: F4883
from: [I0693, I0695, F4880, E04900]
keywords: [pre-lift bound, shifted range, signed low word]

This bound uses the keys alone before lifting the input or the ratio.
-/
theorem bounds (p q c B K U V h u l : ℤ) (ok : test p q c B K U V h u l) :
    |u| ≤ K ∧ |l| ≤ 3*V := by
  obtain ⟨a,b⟩ := ok
  refine ⟨a,?_⟩
  split at b
  · unfold inside at b
    rw [abs_le]
    omega
  · exact (ShiftCell.radius _ _ _ b.1 b.2).le

/--
id: F4884
from: [I0691, I0693, I0695, F4878, F4881, F4882, E04889, E04900]
keywords: [endpoint test, exact nearest, shifted low, half-open key]

Each of the two public routes certifies the exact rounding rule
after lifting the source and the ratio.
-/
theorem accept (x h u l p q c B K H U V : ℤ)
    (hp : 0 < p) (hq : 0 < q) (hb : 0 < B) (center : |2*(p-c*q)| ≤ q)
    (rep : x=c*h+B*u+l) (cap : |h| ≤ H) (wide : q*(2*V) ≤ p)
    (room : 4*(B*U+V)+2*H+1 < 2*c) (ok : test p q c B K U V h u l) :
    rn (q*x) p=h := by
  obtain ⟨_,a⟩ := ok
  split at a
  · exact ordinary _ _ _ _ _ _ _ _ _ _ _ hp hq hb center rep cap (by unfold inside; assumption) a room
  · rw [cell _ _ _ _ _ _ _ _ hp rep]
    exact ShiftCell.sound (-V) (2*V) _ _ _ _ (by omega) (by linarith only [wide]) a.2

/--
id: F4885
from: [I0692, I0695, F4879, F4881, E04890, E04900]
keywords: [honest key, signed ties, routing completeness, redundant alphabet]

A valid rounding and any honest split in the original alphabets
suffice, even with every high word outside the ordinary interval.
-/
theorem produce (x h u l p q c B K U V : ℤ) (hp : 0 < p) (hq : 0 < q)
    (rep : x=c*h+B*u+l) (hi : |u| ≤ K) (lo : inside (-V) (2*V) l)
    (eq : rn (q*x) p=h) : test p q c B K U V h u l := by
  refine ⟨hi,?_⟩
  split
  · exact lo
  · exact ShiftCell.complete _ _ _ _ _ _ (by omega) lo ((cell _ _ _ _ _ _ _ _ hp rep).mp eq)

end Akita.RatioKeys
