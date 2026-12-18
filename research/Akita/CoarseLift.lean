import Akita.CoarseCells
import Akita.CenteredLift

/-! I0691. Before the norm is known, use only the alphabet radii,
the upstream integer bound and public parameters for lifting. -/
namespace Akita.CoarseLift
open Finset RatioDirection RatioAngle CoarseMoment CoarseCells
variable {I : Type} [Fintype I] {m : ℕ}
variable {A c B K H U V W T b g : ℤ}

/--
id: F4840
from: [I0659, I0691, F4830, E04883]
keywords: [raw energy, coarse moment, malicious input, alphabet radius, independent lift]

An unconditional upper bound on the absolute moment before
the claimed energy interval can be used.
-/
theorem raw (h u : I → ℤ) (ha : 0 < A) (hk : 0 < K) (hu : 0 ≤ U)
    (cap : ∀ i, |h i| ≤ H) (hi : ∀ i, |u i| ≤ U) :
    |moment h u K A| ≤ K*(Fintype.card I*H^2+A)+U*(Fintype.card I*H) := by
  have sq : RatioDirection.norm h ≤ Fintype.card I*H^2 := by
    simpa using (sum_le_sum (s:=univ) (fun i _ =>
      (sq_le_sq.mpr ((cap i).trans (le_abs_self _)) : (h i)^2 ≤ H^2)))
  have one : mass h ≤ Fintype.card I*H := by
    simpa [mass] using (sum_le_sum (s:=univ) (fun i _ => cap i))
  have ns : 0 ≤ RatioDirection.norm h := sum_nonneg fun i _ => sq_nonneg _
  apply (abs_add_le _ _).trans
  apply add_le_add _ ((mixed h u U hi).trans (mul_le_mul_of_nonneg_left one hu))
  rw [abs_mul,abs_of_pos hk]
  apply mul_le_mul_of_nonneg_left _ hk.le
  apply (abs_sub _ _).trans
  rw [abs_of_nonneg ns,abs_of_pos ha]
  exact add_le_add sq le_rfl

/--
id: F4841
from: [I0347, I0659, I0691, F4510, F4836, E04875]
keywords: [implicit input, virtual low digit, independent upstream bound, coordinate lift]

Recover the integer coordinate from its authenticated residue.
No product with the claimed scale denominator is needed.
-/
theorem source (x h u l J : ℤ) (hc : 0 < c) (hb : 0 < B)
    (src : |x| ≤ J) (cap : |h| ≤ H) (hi : |u| ≤ U) (lo : |l| ≤ V)
    (eq : (x : ZMod m)=((c*h+B*u+l : ℤ) : ZMod m))
    (room : J+c*H+B*U+V < m) :
    x=c*h+B*u+l := by
  have a := residual (c*h+B*u+l) h u l c B U V hb rfl hi lo
  have t : |c*h| ≤ c*H := by
    rw [abs_mul,abs_of_pos hc]
    exact mul_le_mul_of_nonneg_left cap hc.le
  have bound := abs_add_le (c*h+B*u+l-c*h) (c*h)
  rw [sub_add_cancel] at bound
  apply CenteredLift.distance _ _ 1 0 (by decide) eq
  simp only [one_mul,sub_zero]
  linarith only [room,src,a,t,bound]

/--
id: F4842
from: [I0659, I0691, F4510, F4840, F4841, E04875, E04883]
keywords: [field interpretation, short signed target, no circular bound, two lifts]

Both integer relations follow from small authentic representatives
and two congruences. No energy or true-scale claim is used.
-/
theorem checked (x h u l : I → ℤ) (J t : ℤ)
    (w : Window (Fintype.card I) A c B K H U V W T b g)
    (src : ∀ i, |x i| ≤ J) (cap : ∀ i, |h i| ≤ H)
    (hi : ∀ i, |u i| ≤ U) (lo : ∀ i, |l i| ≤ V) (short : |t| ≤ T)
    (rep : ∀ i, (x i : ZMod m)=((c*h i+B*u i+l i : ℤ) : ZMod m))
    (sum : (moment h u K A : ZMod m)=(t : ZMod m))
    (input : J+c*H+B*U+V < m)
    (room : K*(Fintype.card I*H^2+A)+U*(Fintype.card I*H)+T < m) :
    cells x h u l c B ∧ |moment h u K A| ≤ T := by
  have mt : moment h u K A=t := by
    apply CenteredLift.distance _ _ 1 0 (by decide) sum
    simp only [one_mul,sub_zero]
    exact lt_of_le_of_lt (add_le_add (raw h u w.target w.factor w.high cap hi) short) room
  exact ⟨fun i => source _ _ _ _ _ w.center w.stride (src i) (cap i) (hi i) (lo i)
    (rep i) input,mt.symm ▸ short⟩

/--
id: F4843
from: [I0686, I0691, F4835, F4839, F4842, E04878, E04883]
keywords: [normalization, canonical code, short moment, signed lift, field congruence]

The interior field tests imply the canonical unit-grid relation
even if neither the numerator nor c times the denominator fits.
-/
theorem certify (x h u l : I → ℤ) (J t : ℤ)
    (w : Window (Fintype.card I) A c B K H U V W T b g)
    (space : 2*(B*U+V)+g*(2*H+1) < c)
    (src : ∀ i, |x i| ≤ J) (cap : ∀ i, |h i| ≤ H)
    (hi : ∀ i, |u i| ≤ U) (lo : ∀ i, |l i| ≤ V) (short : |t| ≤ T)
    (rep : ∀ i, (x i : ZMod m)=((c*h i+B*u i+l i : ℤ) : ZMod m))
    (sum : (moment h u K A : ZMod m)=(t : ZMod m))
    (input : J+c*H+B*U+V < m)
    (room : K*(Fintype.card I*H^2+A)+U*(Fintype.card I*H)+T < m) :
    RatioGrid.admissible (fun _ => 1) x h A 1 (num x h) (D h A) := by
  obtain ⟨eq,mt⟩ := checked x h u l J t w src cap hi lo short rep sum input room
  exact (unit _ _ _ _ _).mp (sound x h u l w space eq cap hi lo mt)

end Akita.CoarseLift
