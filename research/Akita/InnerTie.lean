import Akita.InnerOrder
import Mathlib.NumberTheory.SumFourSquares

/-! I0698. At the inner threshold a short cell can miss a true
upper tie. The example works even at a large odd scale. -/
namespace Akita.InnerTie
open NearComparison InnerScore
open RatioDirection (num den cert)
open RadiusCrossing (rn)
open Finset
variable {n : ℕ}

def a (k : ℤ) := 2*k+1
def q (R : ℤ) := 2*R-1
def p (R k : ℤ) := q R*a k-1
def pair (u v : ℤ) (t : Fin n → ℤ) : Fin (n+2) → ℤ := Fin.cons u (Fin.cons v t)
def src (R k : ℤ) (t : Fin n → ℤ) := pair (a k*(R-1)+k) (a k+k) (fun i => a k*t i)
def row (R j : ℤ) (t : Fin n → ℤ) := pair (R-1+j) 1 t

/--
id: F4982
from: [I0684, I0696, I0698, F4758, F4899, F4980, E04944, E04947, E04948]
keywords: [two candidate rows, equal scale, signed error, adjacent tie]

The two candidates have the same ratio. Their unreduced
denominators and their signed errors differ by one unit of scale.
-/
theorem moments (R k j : ℤ) (t : Fin n → ℤ) (ht : RatioDirection.norm t=R-2)
    (bit : j=0 ∨ j=1) :
    num (src R k t) (row R j t)=(R+j)*p R k ∧
    den R (row R j t)=(R+j)*q R ∧
    num (src R k t) (row R j t)-a k*den R (row R j t)=-(R+j) := by
  have sum : (∑ i, a k*t i*t i)=a k*(R-2) := by
    rw [← ht,RatioDirection.norm,mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  have b : num (src R k t) (row R j t)=(R+j)*p R k ∧
      den R (row R j t)=(R+j)*q R := by
    simp only [src,row,pair,num,den,RatioDirection.norm,Fin.sum_univ_succ,Fin.cons_zero,
      Fin.cons_succ,sum,show (∑ i, (t i)^2)=R-2 from ht]
    unfold p q a
    rcases bit with rfl|rfl <;> constructor <;> ring
  exact ⟨b.1,b.2,by rw [b.1,b.2]; unfold p; ring⟩

/--
id: F4983
from: [I0696, I0698, F4894, F4977, F4982, E04944, E04947]
keywords: [strict short cell, upward tie, two adjacent directions, one-unit gap]

Every short residual is strictly interior for the smaller
candidate. The first coordinate excludes the larger one.
-/
theorem short (R k : ℤ) (t : Fin n → ℤ) (hk : 0 ≤ k) :
    cells (src R k t) (row R 0 t) (a k) 1 (-R) ∧
    ¬cells (src R k t) (row R 1 t) (a k) 1 (-(R+1)) := by
  have test (x h : ℤ) (hit : x-a k*h=k ∨ x-a k*h=0) :
      edges (a k) (-R) h (1*x-a k*h) := by
    rw [one_mul,edges]
    unfold a at hit ⊢
    omega
  constructor
  · intro i
    apply test
    refine Fin.cases ?_ (fun j => Fin.cases ?_ (fun l => ?_) j) i
    · left; simp [src,row,pair]
    · left; simp [src,row,pair]
    · right; simp [src,row,pair]
  · intro u
    have l := (u 0).1
    simp only [src,row,pair,Fin.cons_zero,one_mul,sub_add_cancel] at l
    rw [show a k*(R-1)+k-a k*R= -k-1 by unfold a; ring] at l
    unfold a at l
    omega

/--
id: F4984
from: [I0446, I0684, I0698, F3039, F4758, F4899, F4982, F4983, E04947, E04948]
keywords: [inner cut, exact half tie, wrong direction, candidate ratio]

The first coordinate must round up even at the scale computed
from the smaller candidate. No alternative fraction can save it.
-/
theorem missed (R k : ℤ) (t : Fin n → ℤ) (hr : 2≤R)
    (ht : RatioDirection.norm t=R-2) :
    ¬∃ u v, cert (src R k t) (row R 0 t) R u v := by
  rintro ⟨u,v,ok⟩
  have full := NearRatio.full _ _ _ _ _ (by omega) ok
  have cut := ((RadiusCrossing.nearest _ _ _ full.1).mp (congrFun full.2.2.2 0)).2
  have b := moments R k 0 t ht (Or.inl rfl)
  rw [b.1,b.2.1] at cut
  simp only [src,row,pair,Fin.cons_zero,add_zero] at cut
  unfold p q a at cut
  linarith only [cut]

/--
id: F4985
from: [I0684, I0698, F4980, F4982, F4983, F4984, E04944, E04947, E04948]
keywords: [strict comparison order, all radii, four squares, six coordinates]

Every R≥2 admits a counterexample in six coordinates at any
positive odd representative. Equality in the guard is insufficient.
-/
theorem equality (R k : ℤ) (hr : 2≤R) (hk : 0≤k) :
    ∃ x h : Fin 6 → ℤ, 0<num x h ∧ num x h-a k*den R h= -R ∧
      (2*R-1)*|-R|=den R h ∧ cells x h (a k) 1 (-R) ∧ ¬∃ u v, cert x h R u v := by
  obtain ⟨w,y,z,d,sol⟩ := Nat.sum_four_squares (R-2).toNat
  let t : Fin 4 → ℤ := ![(w:ℤ),(y:ℤ),(z:ℤ),(d:ℤ)]
  have ht : RatioDirection.norm t=R-2 := by
    have cast := congrArg (fun u : ℕ => (u:ℤ)) sol
    simp only [Nat.cast_add,Nat.cast_pow,Int.toNat_of_nonneg (show 0 ≤ R-2 by omega)] at cast
    simp [RatioDirection.norm,t,Fin.sum_univ_succ]
    linarith only [cast]
  obtain ⟨hn,hd,he⟩ := moments R k 0 t ht (Or.inl rfl)
  refine ⟨src R k t,row R 0 t,?_,he.trans (by ring),?_,(short R k t hk).1,
    missed R k t hr ht⟩
  · rw [hn]
    have hp : 0 < p R k := by
      unfold p q a
      nlinarith only [hr,hk,mul_nonneg (show 0≤R by omega) hk]
    exact mul_pos (by omega) hp
  · rw [hd,abs_neg,abs_of_pos (by omega)]
    unfold q
    ring

end Akita.InnerTie
