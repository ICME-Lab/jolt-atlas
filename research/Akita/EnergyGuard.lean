import Akita.LowEnergy

/-! I0505. Test a few signed endpoints using only the original row energy. -/
namespace Akita.EnergyGuard
open Finset LowEnergy Residue

def floorAbs (h : ℤ) := max 0 (65536 * |h| - 32768)
def total (a : Finset (Fin 1024)) (h : Row) := ∑ i ∈ a, floorAbs (h i)^2
def covered (a : Finset (Fin 1024)) (h : Row) (s k : ℤ) :=
  0 ≤ k ∧ s < total a h + (k+1)^2

/--
id: F3410
from: [I0505, F0673, F3323, F3338, F3339, E03566]
keywords: [full energy, state bound, integer lift, nonnegative square, loose filter]

The whole row energy lifts even before proving signed 24-bit limits.
-/
theorem lift (x : Row) (s : ℤ) (bound : ∀ i, |x i| < 2^27)
    (hs : 0 ≤ s ∧ s ≤ 2^56)
    (eq : (energy x : ZMod RoundTie.P) = (s : ZMod RoundTie.P)) :
    energy x = s := by
  have h := CubicRead.energy x (fun _ => 2^27-1) (s : ZMod RoundTie.P)
    (fun i => by change |x i| ≤ 2^27-1; have := bound i; omega) (by norm_num [RoundTie.P]) eq.symm
  rw [ZMod.val_intCast,Int.emod_eq_of_lt hs.1 (by unfold RoundTie.P; omega)] at h
  exact h.symm

/--
id: F3411
from: [I0505, F0669, F3340, E03566]
keywords: [energy lower bound, signed endpoint, public high part, squared charge]

A checked low word supplies a lower bound without opening its value.
-/
theorem marked (x h : ℤ) (hx : tight (x-65536*h)) :
    floorAbs h ≤ |x| ∧ floorAbs h ^ 2 ≤ x ^ 2 := by
  have a : floorAbs h ≤ |x| := by
    unfold floorAbs
    apply max_le (abs_nonneg _)
    unfold tight at hx
    rcases le_total h 0 with hn|hn
    · rw [abs_of_nonpos hn]
      have := neg_le_abs x
      omega
    rw [abs_of_nonneg hn]
    have := le_abs_self x
    omega
  exact ⟨a,by simpa only [sq_abs] using pow_le_pow_left₀ (le_max_left 0 _) a 2⟩

/--
id: F3412
from: [I0505, F0672, F3411, E03566, E03567]
keywords: [remaining energy, unmarked coordinate, integer square root, strict upper bound]

Every untested coordinate shares the remaining integer radius.
-/
theorem untested (x h : Row) (a : Finset (Fin 1024)) (s k : ℤ)
    (en : energy x = s) (checked : ∀ i ∈ a, tight (x i-65536*h i))
    (bound : covered a h s k) (j : Fin 1024) (outside : j ∉ a) :
    |x j| ≤ k := by
  have part : total a h ≤ ∑ i ∈ a, (x i)^2 :=
    sum_le_sum fun i hi => (marked _ _ (checked i hi)).2
  have both : x j ^ 2 + ∑ i ∈ a, x i ^ 2 ≤ energy x := by
    rw [← sum_insert (f := fun i => x i ^ 2) outside]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun i _ _ => sq_nonneg _
  have hlt : |x j|^2 < (k+1)^2 := by
    rw [sq_abs]
    unfold covered at bound
    omega
  by_contra! e
  have a := bound.1
  have b : k+1 ≤ |x j| := by omega
  exact (not_le.mpr hlt) (pow_le_pow_left₀ (by omega) b 2)

/--
id: F3413
from: [I0505, F0669, F0670, F3340, F3341, E03566, E03567]
keywords: [signed state, adjacent difference, marked row, high correction]

The ordinary high guards suffice at a tested pair of endpoints.
-/
theorem endpoints (x y h g : ℤ) (hx : tight (x-65536*h)) (hy : tight (y-65536*g))
    (hh : |h|≤127) (hg : |g|≤127) (change : |g-h|≤127) :
    |x| ≤ 2^23 ∧ |y| ≤ 2^23 ∧ |y-x| ≤ 8388607 := by
  let a := x-65536*h+32768
  let b := y-65536*g+32768
  have ha : 0 ≤ a ∧ a < 65536 := by unfold tight at hx; unfold a; omega
  have hb : 0 ≤ b ∧ b < 65536 := by unfold tight at hy; unfold b; omega
  have xx := Residue.signed a h ha hh
  have yy := Residue.signed b g hb hg
  have d := Residue.delta a b h g ha hb change
  simp only [value,a,b] at xx yy d
  rw [abs_le] at d
  simp only [abs_le]
  omega

/--
id: F3414
from: [I0505, F3410, F3412, F3413, E03566, E03567]
keywords: [sparse endpoint, exact residual, adjacent state, square roots, direct fallback]

A common checked set with a remaining-radius budget preserves all
original bounds. The full set works without a remaining-radius test.
-/
theorem edge (x y h g : Row) (a : Finset (Fin 1024)) (s t k l : ℤ)
    (ex : energy x = s) (ey : energy y = t)
    (hx : ∀ i ∈ a, tight (x i-65536*h i)) (hy : ∀ i ∈ a, tight (y i-65536*g i))
    (hi : ∀ i, |h i|≤127) (gi : ∀ i, |g i|≤127) (chg : ∀ i, |g i-h i|≤127)
    (budget : a=univ ∨ covered a h s k ∧ covered a g t l ∧ k+l≤8388607)
    (j : Fin 1024) : |x j| ≤ 2^23 ∧ |y j| ≤ 2^23 ∧ |y j-x j| ≤ 8388607 := by
  by_cases mem : j ∈ a
  · exact endpoints _ _ _ _ (hx j mem) (hy j mem) (hi j) (gi j) (chg j)
  rcases budget with e|⟨b,c,d⟩
  · exact (mem (by simp [e])).elim
  have u := untested x h a s k ex hx b j mem
  have v := untested y g a t l ey hy c j mem
  rw [abs_le] at u v
  simp only [abs_le]
  omega

end Akita.EnergyGuard
