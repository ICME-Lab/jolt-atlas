import Akita.JointColumn
import Akita.VirtualSwiGLU
import Akita.TileStars

/-! I0583. Unit-weight QKV remainders on the existing gap alphabet. -/
namespace Akita.QKVGuard
open Finset Polynomial RoundTie JointColumn
noncomputable section
variable {F : Type} [Field F] {I T J : Type*}

def key (m a y : ℤ) := m*(a+32768-65536*y)

/--
id: F3897
from: [I0078, I0523, I0583, E04098]
keywords: [Q10 projection, scaled remainder, signed tie, rounding]

The scaled key of the honest signed quotient is in the ordinary
gap interval for both alphabet sizes.
-/
theorem honest (a m : ℤ) (hm : m=1 ∨ m=2) :
    0 ≤ key m a ((a+32768)/65536) ∧ key m a ((a+32768)/65536) < m*65536 := by
  unfold key
  rcases hm with rfl|rfl <;> omega

/--
id: F3898
from: [I0078, I0523, I0583, F3897, E04098, E04099]
keywords: [scaled gap alphabet, independent lift, signed quotient, no wrap]

Given weak independent bounds on both inputs, a field member of the
shared interval is equivalent to the exact rounding relation.
-/
theorem quotient (a y m : ℤ) (hm : m=1 ∨ m=2) (ha : |a|≤2^44) (hy : |y|≤2^46) :
    (∃ k : ℤ, (0 ≤ k ∧ k < m*65536) ∧ (key m a y : ZMod P)=(k : ZMod P)) ↔
    y=(a+32768)/65536 := by
  constructor
  · rintro ⟨k,hk,e⟩
    have dv := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ P).mp e
    have h : k - key m a y = 0 := by
      refine Int.eq_zero_of_dvd_of_natAbs_lt_natAbs dv ?_
      rw [abs_le] at ha hy
      unfold key P
      rcases hm with rfl|rfl <;> omega
    unfold key at h
    rcases hm with rfl|rfl <;> omega
  · intro e
    subst y
    exact ⟨_, honest a m hm,rfl⟩

/--
id: F3899
from: [I0078, I0583, E04099]
keywords: [wraparound counterexample, zero key, false rounded value]

A large centered representative at zero input escapes either table
if no independent bound is imposed on the quotient.
-/
theorem aliasZero (m : ℤ) :
    let y : ℤ := -9223372036854775778
    (key m 0 y : ZMod P)=0 ∧ y ≠ (0+32768)/65536 := by
  dsimp
  refine ⟨?_, by decide⟩
  rw [←Int.cast_zero (R:=ZMod P),ZMod.intCast_eq_intCast_iff_dvd_sub]
  exact ⟨-32768*m, by unfold key P; ring⟩

/--
id: F3900
from: [I0580, I0583, F3882, E04098]
keywords: [unit occurrence, weighted collision, ordinary label, missing coefficient]

A unit in a shared bin changes the submitted weight and can affect
both low coefficients. Its contribution to degree two is zero.
-/
theorem neutral (w : F[X]) (f e : F) :
    ((w+1)*line f e).coeff 2 = (w*line f e).coeff 2 := by
  rw [add_mul, coeff_add, (address 0 0 f e 0).2.2.2.2.2, add_zero]

/--
id: F3901
from: [I0443, I0523, I0583, F3023, E04098, E04101]
keywords: [QKV, row weight, time contraction, restored shift, projected quotient]

The raw QKV address contributes a projected matrix product, a
known active mass, and the exact read of the early output Y.
-/
theorem terminal [Fintype I] [Fintype T] [Fintype J] (p : T → F) (h : I → F)
    (x : T → J → F) (w : I → J → F) (d : J → F) (y : T → I → F) (m : F) :
    (∑ t, ∑ i, p t*h i * (m*((∑ j, (x t j*d j)*w i j)+32768-65536*y t i))) =
    m*((∑ j, d j*(∑ t, p t*x t j)*(∑ i, h i*w i j))+
      32768*(∑ t, p t)*(∑ i, h i) - 65536 * ∑ t, ∑ i, p t*h i*y t i) := by
  have e := VirtualSwiGLU.read (fun t j => x t j*d j) w (fun _ => 1) p (fun _ => 1) h 32768
  simp only [one_mul,mul_one] at e
  have c (j : J) : (∑ t, p t*(x t j*d j)) = d j*(∑ t,p t*x t j) := by
    rw [mul_sum]
    exact sum_congr rfl fun t _ => by ring
  simp only [c] at e
  rw [←e]
  simp only [mul_sum,mul_sub,sum_sub_distrib]
  apply congrArg₂ (· - ·) <;> exact sum_congr rfl fun t _ => sum_congr rfl fun i _ => by ring

/--
id: F3902
from: [I0119, I0523, I0583, E04101]
keywords: [input shift, changed query, off-grid point, counterexample]

Even a single doubling can distinguish two sources whose unshifted
evaluations agree at the same non-Boolean coordinate.
-/
theorem notFromOne (x : F) (a : x≠0) (b : x≠1) :
    WordFold.mix x x (x-1)=WordFold.mix x 0 0 ∧
    WordFold.mix x (2*x) (x-1) ≠ WordFold.mix x 0 0 := by
  have nz : x*(1-x)≠0 := mul_ne_zero a (sub_ne_zero.mpr b.symm)
  unfold WordFold.mix
  constructor
  · ring
  · intro e
    apply nz
    linear_combination e

/--
id: F3903
from: [I0119, I0581, I0583, F3885, E04102]
keywords: [shifted code, channel round, sparse correction, cubic coefficient]

The cubic coefficient of an entry depends on its change of scale.
Constant scales need no cubic product on this line.
-/
theorem diagonal (x a b c d e f : F) (same : a=b) :
    DeferredUpdates.nextClaim (a*c*e+b*d*f) (a*c*e) (a*(d-c)*(f-e)) x =
      a*WordFold.mix x c d*WordFold.mix x e f := by
  subst b
  simpa [TileStars.step, WordFold.mix] using TileStars.cubic a a c d e f x

end
end Akita.QKVGuard
