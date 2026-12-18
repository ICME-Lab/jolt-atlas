import Akita.CenteredLift
import Akita.DirectionalCover
import Akita.FFNGram

/-! I0660. Use setup information about the columns to register an
interval for a quadratic projection before seeing any particular row. -/
namespace Akita.RegisteredQuadratic
open Finset
open HeadCover (dot diff)
open FFNGram (pair)
variable {I J : Type*} [Fintype I] [Fintype J]

def turn (x u : I → ℤ) (B : ℤ) := diff (2*dot x u) B x u

/--
id: F4514
from: [I0660, F0563, F3098, E04702]
keywords: [reflection deficit, upper radius, contraction, squared energy]

The exact loss on substituting a public upper bound for the true
energy has the favorable sign, including at the zero vector.
-/
theorem deficit (x u : I → ℤ) (B : ℤ) :
    HeadCover.sq (turn x u B) + 4*(B-HeadCover.sq x)*(dot x u)^2 =
      B^2*HeadCover.sq u := by
  have comm : dot u x = dot x u := sum_congr rfl fun i _ => mul_comm _ _
  rw [turn,HeadThreshold.distance,comm]
  ring

/--
id: F4515
from: [I0660, F0543, F3099, F3100, F4507, F4514]
keywords: [bilinear activation, fixed center, signed correlation, registered norm]

The center B times the column correlation works for all rows in
the closed ball. No observed input norm is needed in the center.
-/
theorem center (x u g : I → ℤ) (B : ℤ) (hx : HeadCover.sq x ≤ B) :
    (2*(dot x u * dot x g)-B*dot u g)^2 ≤ B^2*HeadCover.sq u*HeadCover.sq g := by
  have contract : HeadCover.sq (turn x u B) ≤ B^2*HeadCover.sq u :=
    (le_add_of_nonneg_right (mul_nonneg (mul_nonneg (by decide : (0:ℤ) ≤ 4)
      (sub_nonneg.mpr hx)) (sq_nonneg _))).trans_eq (deficit x u B)
  have comm (a b : I → ℤ) : dot a b = dot b a := sum_congr rfl fun i _ => mul_comm _ _
  refine CenteredLift.project univ (turn x u B) g _ 2 _ _ _ ?_ contract le_rfl
  change _ = dot (turn x u B) g
  rw [comm (turn x u B) g,turn,HeadCover.error,comm g x,comm g u]
  ring

/--
id: F4516
from: [I0660, F4515]
keywords: [weighted gate, signed center, projection budget, absolute residual]

The correlations add with their actual signs. Only the residual
budgets must be added with absolute output weights.
-/
theorem combine (x : I → ℤ) (u g : J → I → ℤ) (d m : J → ℤ) (B : ℤ)
    (hx : HeadCover.sq x ≤ B) (hm : ∀ j, 0 ≤ m j)
    (bound : ∀ j, B^2*HeadCover.sq (u j)*HeadCover.sq (g j) < (m j+1)^2) :
    |2*(∑ j, d j*(dot x (u j)*dot x (g j)))-B*(∑ j, d j*dot (u j) (g j))| ≤
      ∑ j, |d j| *m j := by
  rw [mul_sum,mul_sum,← sum_sub_distrib]
  apply (abs_sum_le_sum_abs ..).trans
  apply sum_le_sum
  intro j _
  have h := center x (u j) (g j) B hx
  have k := sq_lt_sq.mp (h.trans_lt (bound j))
  rw [abs_of_pos (by have := hm j; omega : 0 < m j+1)] at k
  rw [show 2*(d j*(dot x (u j)*dot x (g j)))-B*(d j*dot (u j) (g j)) =
      d j*(2*(dot x (u j)*dot x (g j))-B*dot (u j) (g j)) by ring,abs_mul]
  exact mul_le_mul_of_nonneg_left (Int.lt_add_one_iff.mp k) (abs_nonneg _)

def axis [DecidableEq I] (p : I × I) : ℤ := if p.1=p.2 then 1 else 0
def trace (W : I × I → ℤ) := ∑ i, W (i,i)
def value (x : I → ℤ) (W : I × I → ℤ) := dot (pair x x) W

/--
id: F4517
from: [I0660, F3119, F3307, E04706]
keywords: [identity matrix, rank one tensor, squared norm, trace]

The identity direction has squared norm n. Its read of x⊗x
is exactly the squared input norm.
-/
theorem moments [DecidableEq I] (x : I → ℤ) (W : I × I → ℤ) :
    HeadCover.sq (axis (I:=I)) = Fintype.card I ∧
    dot axis W = trace W ∧ dot axis (pair x x) = HeadCover.sq x ∧
    HeadCover.sq (pair x x) = (HeadCover.sq x)^2 := by
  refine ⟨?_,?_,?_,?_⟩
  · rw [HeadCover.sq,Fintype.sum_prod_type]
    simp [axis,apply_ite (fun z : ℤ => z^2)]
  · simp [dot,axis,trace,Fintype.sum_prod_type,ite_mul]
  · simp [dot,axis,HeadCover.sq,pair,Fintype.sum_prod_type,ite_mul,pow_two]
  · simpa only [HeadCover.sq,AffineChannels.dot,pow_two] using FFNGram.tensor x x x x

/--
id: F4518
from: [I0660, F3136, F3307, F4517, E04706]
keywords: [trace removal, centered Frobenius norm, Gram determinant, quadratic output]

Apply the vocabulary residual inequality along the identity matrix.
Only the part orthogonal to that direction contributes to the error.
-/
theorem centeredForm (x : I → ℤ) (W : I × I → ℤ) (n : ℤ)
    (size : (Fintype.card I : ℤ) = n) (positive : 0 < n) :
    (n*value x W-trace W*HeadCover.sq x)^2 ≤
      (n-1)*(HeadCover.sq x)^2*(n*HeadCover.sq W-(trace W)^2) := by
  classical
  obtain ⟨a,b,c,d⟩ := moments x W
  have t := DirectionalCover.gram axis (pair x x) W (by rw [a,size];exact positive)
  rw [a,size,b,c,d,mul_comm (HeadCover.sq x) (trace W),
    show n*(HeadCover.sq x)^2-(HeadCover.sq x)^2=(n-1)*(HeadCover.sq x)^2 by ring] at t
  exact t

/--
id: F4519
from: [I0660, F4517, F4518, E04703]
keywords: [normalization shell, static trace, interval radius, matrix projection]

Use only a registered interval for the input energy. At exact
energy the second charge disappears, including for large trace.
-/
theorem shell (x : I → ℤ) (W : I × I → ℤ) (n A D B m : ℤ)
    (size : (Fintype.card I : ℤ) = n) (positive : 0 < n)
    (band : |HeadCover.sq x-A| ≤ D) (budget : HeadCover.sq x ≤ B) (hm : 0 ≤ m)
    (bound : (n-1)*B^2*(n*HeadCover.sq W-(trace W)^2) < (m+1)^2) :
    |n*value x W-trace W*A| ≤ m+|trace W| *D := by
  have h := centeredForm x W n size positive
  have cs : 0 ≤ n*HeadCover.sq W-(trace W)^2 := by
    classical
    obtain ⟨a,b,_,_⟩ := moments x W
    have z : dot axis W ^ 2 ≤ HeadCover.sq axis*HeadCover.sq W :=
      sum_mul_sq_le_sq_mul_sq univ axis W
    rw [a,size,b] at z
    exact sub_nonneg.mpr z
  have k := h.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (show 0 ≤ HeadCover.sq x from sum_nonneg fun _ _ => sq_nonneg _)
      budget 2) (by omega : 0 ≤ n-1)) cs)
  have le := sq_lt_sq.mp (k.trans_lt bound)
  rw [abs_of_pos (by omega : 0 < m+1)] at le
  rw [show n*value x W-trace W*A =
    (n*value x W-trace W*HeadCover.sq x)+trace W*(HeadCover.sq x-A) by ring]
  apply (abs_add_le ..).trans
  rw [abs_mul]
  exact add_le_add (Int.lt_add_one_iff.mp le) (mul_le_mul_of_nonneg_left band (abs_nonneg _))

/--
id: F4520
from: [I0660, F4510, F4519]
keywords: [hidden norm, centered integer lift, quadratic aggregate, common origin]

Two bounds on the scaled difference to the same registered center
suffice even if the raw quadratic output crosses the characteristic.
-/
theorem integer {p : ℕ} (x : I → ℤ) (W : I × I → ℤ) (n A D B m r K : ℤ)
    (size : (Fintype.card I : ℤ) = n) (positive : 0 < n)
    (band : |HeadCover.sq x-A| ≤ D) (budget : HeadCover.sq x ≤ B) (hm : 0 ≤ m)
    (bound : (n-1)*B^2*(n*HeadCover.sq W-(trace W)^2) < (m+1)^2)
    (near : |n*r-trace W*A| ≤ K) (space : m+|trace W| *D+K < n*p)
    (eq : (value x W : ZMod p) = (r : ZMod p)) : value x W = r := by
  exact CenteredLift.distance _ _ n (trace W*A) positive eq
    ((add_le_add (shell x W n A D B m size positive band budget hm bound) near).trans_lt space)

end Akita.RegisteredQuadratic
