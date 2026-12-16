import Akita.HeadCells

/-! I0477. Two lifts for head energies exceeding the base modulus. -/
namespace Akita.NormLattice
open Finset Readback
variable {I J : Type*} [Fintype I]
abbrev P := HeadCells.P
def len (z : I → ℤ) := ∑ i, (z i)^2
def col (w : J → I → ℤ) (y : J → ℤ) (s : Finset J) (i : I) := ∑ j ∈ s, y j * w j i

/--
id: F3264
from: [I0477, F3120, F3253, E03381, E03383, E03389]
keywords: [integer lattice, quadratic form, modular Gram, weight quantization, squared norm]

A column test at registration guarantees norm divisibility for all
integral linear combinations, independent of the workload. -/
theorem lattice (w : J → I → ℤ) (y : J → ℤ) (s : Finset J) (D : ℤ)
    (sq : ∀ j, D ∣ len (w j)) (cross : ∀ j k, D ∣ 2*dot (w j) (w k)) :
    D ∣ len (col w y s) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [len,col]
  | @insert a s hs ih =>
    have step : len (col w y (insert a s)) =
        (y a)^2 * len (w a) + len (col w y s) +
          ∑ j ∈ s, y a * y j * (2*dot (w a) (w j)) := by
      have pair : ∑ j ∈ s, y a*y j * (2*dot (w a) (w j)) =
          ∑ i, 2*y a*w a i * col w y s i := by
        simp only [dot,col,mul_sum]
        rw [sum_comm]
        exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
      rw [pair]
      simp only [len]
      rw [mul_sum]
      simp only [col,sum_insert hs,←sum_add_distrib]
      exact sum_congr rfl fun _ _ => by ring
    rw [step]
    exact dvd_add (dvd_add (dvd_mul_of_dvd_right (sq a) _) ih)
      (dvd_sum fun j _ => dvd_mul_of_dvd_right (cross a j) _)

/--
id: F3265
from: [I0477, F0049, F3253, F3264, E03381, E03386]
keywords: [energy quotient, unsigned lift, Q12, canonical field representative]

An invertible divisor extends the canonical energy interval by its
own value when the registration proof guarantees divisibility. -/
theorem divide (R D : ℤ) (v : ZMod P) (hd : 0 < D)
    (nz : (D:ZMod P) ≠ 0) (dv : D ∣ R) (range : 0 ≤ R ∧ R < D*P)
    (field : (D:ZMod P)*v = (R:ZMod P)) : D*(v.val:ℤ) = R := by
  letI : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩
  obtain ⟨t,rfl⟩ := dv
  have nn : 0 ≤ t := by
    by_contra! bad
    exact (mul_neg_of_pos_of_neg hd bad).not_ge range.1
  have lim : t < P := lt_of_mul_lt_mul_left range.2 hd.le
  have h : t.toNat < P := by omega
  have eqn : v = (t.toNat:ZMod P) := by
    rw [Int.cast_mul] at field
    rw [←Int.cast_natCast,Int.toNat_of_nonneg nn]
    exact mul_left_cancel₀ nz field
  rw [RawHead.recover _ h eqn,Int.toNat_of_nonneg nn]

/--
id: F3266
from: [I0477, F3251, F3252, E03382, E03388]
keywords: [low-bit correction, difference of squares, raw head, inner product]

The coarse energy and the discarded low projection recover the exact
Q12 energy including a common scaled epsilon. -/
theorem correction (x v e : I → ℤ) (a eps : ℤ)
    (split : ∀ i, x i = a*v i + e i) :
    len x + a^2*eps = a^2*(len v+eps) + dot e (fun i => 2*x i-e i) := by
  have h : len x = a^2*len v+dot e (fun i => 2*x i-e i) := by
    simp only [len,dot,mul_sum,←sum_add_distrib]
    exact sum_congr rfl fun i _ => by rw [split i]; ring
  rw [h]
  ring

/--
id: F3267
from: [I0477, F0058, F3259, F3266, E03386, E03390]
keywords: [integer lift, field wrap, interval distance, signed side projection]

Only the sum of the distances has to fit in one word. Neither endpoint
nor the actual argument must be below the characteristic. -/
theorem distances (R L U d e : ℤ) (gap : 0 ≤ U-L ∧ U-L < 2^61)
    (hd : 0 ≤ d ∧ d < 2^61) (he : 0 ≤ e ∧ e < 2^61)
    (a : ((R-L:ℤ):ZMod P) = (d:ZMod P)) (b : ((U-R:ℤ):ZMod P) = (e:ZMod P)) :
    L+d+e = U := by
  have f : ((U-L:ℤ):ZMod P) = ((d+e:ℤ):ZMod P) := by
    rw [show U-L = R-L+(U-R) by ring,Int.cast_add,a,b,Int.cast_add]
  have g := Parity.no_wrap (M:=2^62) (by rw [abs_le]; omega)
    (by rw [abs_le]; omega) (by decide) f
  omega

/--
id: F3268
from: [I0477, F3266, F3267, E03382, E03386, E03388, E03390]
keywords: [signed correction, coarse energy, auxiliary quotient, modular equality]

The short shifted coarse energy eliminates every spurious higher
multiple of P under the explicit D times P cap. -/
theorem restore (R T C D L U d e K : ℤ) (hd : 0 < D)
    (range : 0 ≤ R ∧ R < D*P) (label : 0 ≤ L ∧ U < D*P)
    (gap : 0 ≤ U-L ∧ U-L < 2^61)
    (lo : 0 ≤ d ∧ d < 2^61) (hi : 0 ≤ e ∧ e < 2^61)
    (eqn : R=D*T+C)
    (a : ((R-L:ℤ):ZMod P) = (d:ZMod P)) (b : ((U-R:ℤ):ZMod P) = (e:ZMod P))
    (shift : ((T-L/D:ℤ):ZMod P) = (K:ZMod P))
    (room : D*|K| + |C| + (U-L) + (D-1) < P) :
    L ≤ R ∧ R ≤ U := by
  have both := distances R L U d e gap lo hi a b
  have lp := Int.emod_nonneg L hd.ne'
  have hp := Int.emod_lt_of_pos L hd
  have decomp := Int.emod_add_mul_ediv L D
  have s : ((D*K+C:ℤ):ZMod P) = ((L%D+d:ℤ):ZMod P) := by
    rw [Int.cast_add,Int.cast_mul,←shift,Int.cast_add (L%D),←a,←Int.cast_mul,←Int.cast_add,←Int.cast_add]
    congr 1
    rw [eqn,mul_sub]
    linarith
  have diff := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ P).mp s
  have small : L%D+d-(D*K+C)=0 := by
    have ka := abs_le.mp (le_refl |D*K|)
    rw [abs_mul,abs_of_pos hd] at ka
    have cb := abs_le.mp (le_refl |C|)
    exact Int.eq_zero_of_dvd_of_natAbs_lt_natAbs diff (by omega)
  have clear := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ P).mp shift
  have pd : D*(P:ℤ) ∣ L+d-R := by
    rw [show L+d-R = D*(K-(T-L/D)) by rw [eqn]; linarith]
    exact mul_dvd_mul_left _ clear
  have done := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs pd (by omega)
  omega

end Akita.NormLattice
