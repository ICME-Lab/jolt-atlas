import Akita.EdgeEnergy
import Akita.BlockFilter

/-! I0714, I0715. Implicit field output from a short residual. -/
namespace Akita.EdgeCell
open EdgeAddress CeilingEnergy UsefulStep
open RoundTie (P)
open RadiusCrossing (rn)
open SharedDivisor (low)
open ShortRectangle (near)
noncomputable section
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

abbrev Plane := Fin 1024 → ZMod P
def value (x d u l : ℤ) : ZMod P := ((x : ZMod P)-(rem d u l : ZMod P))/(d : ZMod P)
def current (x : Row) (d : ℤ) (u l : Row) : Plane := fun i => value (x i) d (u i) (l i)
def prior (f : Plane) (u : Row) : Plane := fun i => f i+(step (u i) : ZMod P)
def cast (h : Row) : Plane := fun i => (h i : ZMod P)
def small (f : Plane) := ∀ i, near 134217726 (f i)
def based (f : Plane) (u : Row) := ∀ i, ∃ b : ℤ, low 16384 b ∧
  f i=((b-8191-high (u i) : ℤ) : ZMod P)

/--
id: F5349
from: [I0713, I0715, F0049, F4510, F5326, F5342, E05121]
keywords: [scale interval, nonzero divisor, ordinary energy window]

The single scale condition implies the unshifted charge parameters
and invertibility for all 1024 coordinates.
-/
theorem scale (d : ℤ) (hd : band d) : admissible 0 d ∧ (d : ZMod P)≠0 := by
  unfold band at hd
  constructor
  · norm_num [admissible,W]
    omega
  · intro eq
    have e : d=0 := by
      apply CenteredLift.distance _ _ 1 0 (by decide) (by simpa using eq : (d : ZMod P)=(↑(0:ℤ) : ZMod P))
      norm_num [P]
      rw [abs_of_pos (by omega : 0<d)]
      omega
    omega

/--
id: F5350
from: [I0659, I0714, I0715, F4510, F5327, F5343, F5349, E05121]
keywords: [implicit field output, integer lift, bounded input, two residual words]

Only the loose bound is required to lift the affine source equation.
-/
theorem lift (x d u l h : ℤ) (hd : band d) (w : box u l)
    (src : |x|≤2^62) (cap : |h|≤134217726) :
    value x d u l=(h : ZMod P) ↔ x=d*h+rem d u l := by
  rw [value,div_eq_iff (scale d hd).2,sub_eq_iff_eq_add,mul_comm (h : ZMod P),
    ← Int.cast_mul,← Int.cast_add]
  refine ⟨?_,fun e => by rw [e]⟩
  intro eq
  have off := (safe _ _ _ hd w).1
  unfold low at off
  unfold band at hd
  have b := mul_le_mul (show |d|≤1073610751 by rw [abs_le]; omega) cap (abs_nonneg h) (by decide)
  rw [← abs_mul] at b
  apply CenteredLift.distance _ _ 1 0 (by decide) eq
  norm_num [P,rem]
  rw [abs_le] at b
  rw [abs_le] at src
  rw [abs_eq_max_neg,abs_eq_max_neg]
  omega

/--
id: F5351
from: [I0714, I0715, F3408, F5316, F5343, F5350, E05121]
keywords: [short representative, whole row, nearest source, edge property]

Every fixed implicit output with short representatives comes from
integer rounding and has a bounded endpoint correction on every site.
-/
theorem read (x : Row) (d : ℤ) (u l : Row) (hd : band d)
    (src : ∀ i, |x i|≤2^62) (w : ∀ i, box (u i) (l i))
    (bound : small (current x d u l)) :
    ∃ h k : Row, current x d u l=cast h ∧ prior (cast h) u=cast k ∧
      (∀ i, k i=h i+step (u i)) ∧ RatioDirection.code x d 1=h ∧
      (∀ i, |h i|≤134217726) ∧ EdgeEnergy.edge x h k d := by
  unfold small near at bound
  choose h a b using bound
  have c (i : Fin 1024) := (lift _ _ _ _ _ hd (w i) (src i) (a i)).mp (b i).symm
  have lo := hd.1
  refine ⟨h,fun i => h i+step (u i),funext fun i => (b i).symm,?_,fun i => rfl,?_,a,?_⟩
  · funext i
    simp [prior,cast]
  · funext i
    simp only [RatioDirection.code,one_mul]
    rw [interval _ _ _ (by omega),unsigned,c i,rem]
    have t := (safe _ _ _ hd (w i)).1
    unfold low at t
    omega
  · intro i
    simp only [add_sub_cancel_left,c i]
    exact (safe _ _ _ hd (w i)).2

/--
id: F5352
from: [I0713, I0714, I0715, F3408, F5342, E05121]
keywords: [optional base range, implicit value, deterministic alternative]

One optional local 14-bit range supplies the loose premise directly.
-/
theorem deterministic (f : Plane) (u l : Row) (w : ∀ i, box (u i) (l i))
    (bound : based f u) : small f := by
  intro i
  obtain ⟨b,t,e⟩ := bound i
  refine ⟨_,?_,e.symm⟩
  have v := ((bits _).1 (w i).1).1
  unfold low at t v
  rw [abs_le]
  omega

end
end Akita.EdgeCell
