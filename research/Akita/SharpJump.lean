import Akita.RadiusSearch

/-! I0705. An exact criterion for the largest change of signed nearest codes. -/
namespace Akita.SharpJump
open RadiusCrossing
def index (x : ℤ) := 2*|x|-(if x<0 then 1 else 0)

/--
id: F5130
from: [I0452, I0705, F3084, E05011]
keywords: [zigzag index, signed input, half tie, alternating signs]

Every nonnegative threshold index occurs at an integer input.
-/
theorem onto (t : ℤ) (ht : 0≤t) : ∃ x, index x=t := by
  by_cases h : t%2=0
  · refine ⟨t/2,?_⟩
    unfold index
    rw [if_neg (by omega),abs_of_nonneg (by omega)]
    omega
  · refine ⟨-(t/2)-1,?_⟩
    unfold index
    rw [if_pos (by omega),abs_of_neg (by omega)]
    omega

/--
id: F5131
from: [I0452, I0658, I0705, F3084, E05011]
keywords: [absolute code cap, threshold index, signed rounding, cell count]

A whole centered interval of codes corresponds to one index prefix.
-/
theorem cells (x d H : ℤ) (hd : 0<d) :
    |rn x d|≤H ↔ index x<d*(2*H+1) := by
  have e := RadiusSearch.event x d (H+1) hd
  rw [show 2*(H+1)-1=2*H+1 by ring] at e
  unfold index
  omega

/--
id: F5132
from: [I0446, I0449, I0608, I0705, F3040, F3058, F4096, F5131, E05010, E05011]
keywords: [signed jump, arbitrary gap, threshold index, sharp upper bound]

A bound on the grid spacing controls the code difference for both signs.
-/
theorem bound (x a d H J : ℤ) (ha : 0<a) (ad : a≤d)
    (small : |rn x d|≤H) (gap : (d-a)*(2*H+1)≤2*a*J) :
    |rn x a-rn x d|≤J := by
  have hd := ha.trans_le ad
  have pre := (cells x d |rn x d| hd).mp le_rfl
  have cap : |rn x a|≤|rn x d|+J := by
    rw [cells x a _ ha]
    linarith only [pre,gap,mul_le_mul_of_nonneg_left small (sub_nonneg.mpr ad)]
  have m := mag x d a ha ad
  rcases le_total 0 x with pos|neg
  · have p := (RadiusPivot.sign x a ha).1 pos
    have q := (RadiusPivot.sign x d hd).1 pos
    rw [abs_of_nonneg p,abs_of_nonneg q] at m cap
    rw [abs_le]
    omega
  · have p := (RadiusPivot.sign x a ha).2 neg
    have q := (RadiusPivot.sign x d hd).2 neg
    rw [abs_of_nonpos p,abs_of_nonpos q] at m cap
    rw [abs_le]
    omega

/--
id: F5133
from: [I0452, I0608, I0705, F4096, F5130, F5131, F5132, E05010, E05011]
keywords: [sharp spacing, exact jump, necessity, integer cells, signed ties]

For independent integer inputs the gap condition is also necessary.
The last index of the outermost cell witnesses every violation.
-/
theorem criterion (a d H J : ℤ) (ha : 0<a) (ad : a≤d) (hh : 0≤H) :
    (∀ x, |rn x d|≤H → |rn x a-rn x d|≤J) ↔ (d-a)*(2*H+1)≤2*a*J := by
  refine ⟨?_,fun g x h => bound x a d H J ha ad h g⟩
  intro all
  have hd := ha.trans_le ad
  have t : 0<d*(2*H+1) := by positivity
  obtain ⟨x,e⟩ := onto (d*(2*H+1)-1) (by omega)
  have b := (cells x d H hd).mpr (by omega)
  have j := all x b
  have u : |rn x a|≤H+J := by
    rw [abs_le] at b j ⊢
    omega
  have l := (cells x a (H+J) ha).mp u
  rw [e] at l
  have u : d*(2*H+1)≤a*(2*(H+J)+1) := by omega
  linarith only [u]

end Akita.SharpJump
