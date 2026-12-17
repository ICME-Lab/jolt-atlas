import Akita.TileStars
import Akita.WeightedRound

/-! I0582. Absorb a common equality vector even on the Boolean faces. -/
namespace Akita.ComplementRows
open Finset Polynomial WeightedRound
noncomputable section
variable {F : Type} [Field F] {I K B : Type*}

def w (x : F) (b : Bool) := if b then x else 1-x
def good (x : F) := x ≠ 0 ∧ x ≠ 1

section
open Classical
def g (x : F) (b : Bool) := if good x then w x b else 1
def u (x : F) (b : Bool) := if good x then w x (!b) else 1
def d (x : F) (b : Bool) := if good x then 1 else w x b
def scale (x : F) := if good x then x*(1-x) else 1

/--
id: F3891
from: [I0582, E04088, E04089]
keywords: [complementary weight, equality coordinate, Boolean fallback, nonzero scale]

At every bit the complement gives a nonzero constant product.
Only a Boolean bit needs a separate selector.
-/
theorem bit (x : F) (b : Bool) :
    g x b * u x b = scale x ∧ g x b * d x b = w x b ∧ scale x ≠ 0 := by
  by_cases h : good x
  · have a := mul_ne_zero h.1 (sub_ne_zero.mpr h.2.symm)
    cases b <;> simp [g,u,d,h,w,scale,a,mul_comm]
  · simp [g,u,d,h,scale]

/--
id: F3892
from: [I0582, F3891, E04089]
keywords: [tensor product, equality weights, complementary selector, unnormalized bit]

Mixed Boolean and off-grid coordinates preserve both row identities.
-/
theorem tensor [Fintype K] (x : K → F) (b : K → Bool) :
    (∏ k, g (x k) (b k)) * (∏ k, u (x k) (b k)) = (∏ k, scale (x k)) ∧
    (∏ k, g (x k) (b k)) * (∏ k, d (x k) (b k)) = (∏ k, w (x k) (b k)) ∧
    (∏ k, scale (x k)) ≠ 0 := by
  rw [←prod_mul_distrib, ←prod_mul_distrib]
  exact ⟨prod_congr rfl fun k _ => (bit (x k) (b k)).1,
    prod_congr rfl fun k _ => (bit (x k) (b k)).2.1,
    prod_ne_zero_iff.mpr fun k _ => (bit (x k) (b k)).2.2⟩
end

/--
id: F3893
from: [I0581, I0582, E04087]
keywords: [change of weights, sumcheck, common selector, nonzero scale]

A weighted row claim with a complemented ordinary selector is
equivalent to the original mixed claim, even when a hidden row vanishes.
-/
theorem reweight [Fintype I] (s a : F) (ha : a ≠ 0) (g u d h L H : I → F)
    (p : ∀ i, g i * u i = a) (q : ∀ i, g i * d i = h i) :
    s = (∑ i, (L i + h i * H i)) ↔
    a*s = ∑ i, g i * (u i * L i + a * d i * H i) := by
  have e : a * (∑ i, (L i + h i * H i)) =
      ∑ i, g i * (u i * L i + a * d i * H i) := by
    rw [mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [mul_add, mul_add (g i), ←mul_assoc (g i), p i, ←q i]
    ring
  rw [←e, mul_right_inj' ha]

/--
id: F3894
from: [I0581, I0582, E04087, E04089]
keywords: [cross terms, early tile reduction, left weighting, right projection]

After tile mixing, one right vector may multiply both kinds of left
operand. Scale only the corresponding left sides.
-/
theorem across [Fintype B] (s U V D : B → F) (g u d h a : F)
    (p : g*u = a) (q : g*d = h) :
    a*((∑ b, s b*(V b+h*U b))*(∑ b, s b*D b)) =
    g*((∑ b, s b*(u*V b+a*d*U b))*(∑ b, s b*D b)) := by
  rw [←mul_assoc, ←mul_assoc g]
  apply congrArg (fun z => z * ∑ b, s b * D b)
  rw [mul_sum, mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [←p, ←q]
  ring

def higher (x s m k l t : F) := WeightedRound.update x s m k t + t*(t^2-1)*l

/--
id: F3895
from: [I0154, I0582, E04089]
keywords: [weighted cubic, leading coefficient, grouped moment, endpoint difference]

A varying quadratic coefficient in the grouped moment needs its
cubic term even when the hidden contribution is quadratic.
-/
theorem full (x t : F) (p : F[X]) (hp : p.natDegree ≤ 3) :
    higher x ((1-x)*p.eval 0+x*p.eval 1) (p.eval 1-p.eval 0)
      (p.coeff 2) (p.coeff 3) t = p.eval t := by
  have h : p.natDegree < 4 := Nat.lt_succ_of_le hp
  simp only [higher, WeightedRound.update, eval_eq_sum_range' h, sum_range_succ, sum_range_zero]
  ring

/--
id: F3896
from: [I0154, I0581, I0582, E04089]
keywords: [weighted cubic, soundness, discrepancy, equality functional, three roots]

At most three challenges can repair a false weighted cubic total.
-/
theorem danger [DecidableEq F] (x s m k l : F) (p : F[X]) (hp : p.natDegree ≤ 3)
    (bad : s ≠ (1-x)*p.eval 0+x*p.eval 1) (accept : Finset F)
    (ok : ∀ t ∈ accept, higher x s m k l t=p.eval t) : accept.card ≤ 3 := by
  let f : F[X] := C s + (X-C x)*C m + X*(X-1)*C k + X*(X^2-1)*C l
  have hd : f.natDegree ≤ 3 := by unfold f; compute_degree!
  have ev (t : F) : f.eval t=higher x s m k l t := by
    simp only [f,eval_add,eval_mul,eval_sub,eval_pow,eval_one,eval_X,eval_C,higher,WeightedRound.update]
  by_contra! big
  have eq : f=p := eq_of_natDegree_lt_card_of_eval_eq' _ _ accept
    (fun t ht => (ev t).trans (ok t ht)) (lt_of_le_of_lt (max_le hd hp) big)
  apply bad
  rw [←eq,ev,ev]
  unfold higher WeightedRound.update
  ring

end
end Akita.ComplementRows
