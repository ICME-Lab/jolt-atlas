import Akita.TiedTerminal
import Akita.PrefixTerminal
import Akita.StarOpening
import Akita.CommonSquares

/-! I0575. Check a weighted sum of updates alongside exact scores.
All numerical sources and weights are binding hypotheses. -/
namespace Akita.DeferredUpdates
open Finset PrefixTerminal
variable {F B I J T : Type} [Field F]

def nextClaim (g a k x : F) := a + x * (g - 2*a + (x - 1)*k)

/--
id: F3852
from: [I0575, F0202, E04041]
keywords: [quadratic sumcheck, delayed summand, omitted endpoint, active term]

Send just the zero endpoint and the curvature of the active product.
The pending value needs no scalar message.
-/
theorem pair (a b u v x z d : F) :
    nextClaim (a*u + b*v + z*d) (a*u) ((b-a)*(v-u)) x =
    WordFold.mix x a b * WordFold.mix x u v + (x*z)*d := by
  rw [WordFold.quadratic]
  unfold nextClaim WordFold.mix
  ring

/--
id: F3853
from: [I0575, F3852, E04041]
keywords: [deferred summand, zero challenge, linear coefficient, sumcheck]

Any sequence of these updates carries the untouched term at the
product of the challenges. No inverse or rejection is used.
-/
theorem carry (steps : List (F × F × F)) (g z d : F) :
    steps.foldl (fun w t => nextClaim w t.2.1 t.2.2 t.1) (g + z*d) =
      steps.foldl (fun w t => nextClaim w t.2.1 t.2.2 t.1) g +
        ((steps.map Prod.fst).prod*z)*d := by
  induction steps generalizing g z with
  | nil => simp
  | cons head tail ih =>
    simp only [List.foldl_cons,List.map_cons,List.prod_cons]
    rw [show nextClaim (g+z*d) head.2.1 head.2.2 head.1 =
         nextClaim g head.2.1 head.2.2 head.1 + head.1*z*d by unfold nextClaim; ring]
    rw [ih]
    ring

/--
id: F3854
from: [I0575, F2495, F3852, E04041]
keywords: [conditional soundness, delayed summand, quadratic interpolation, discrepancy]

For a wrong current total, any fixed zero endpoint and curvature
can restore the correct value on at most two field challenges.
-/
theorem risk [Fintype F] [DecidableEq F] (g a b k z d u v : F)
    (bad : g ≠ a+b+z*d) (s : Finset F)
    (eq : ∀ x ∈ s, nextClaim g u v x =
      (1-x)*a + x*b + x*(x-1)*k + x*z*d) :
    Suffix.bound (Suffix.Q F) 2 s := by
  apply CommonSquares.quadratic (u-a) (g-u-b-z*d) (v-k)
  · by_contra! h
    apply bad
    linear_combination h.1 + h.2
  intro x hx
  have e := eq x hx
  unfold nextClaim at e
  linear_combination e

section
variable [Fintype B] [Fintype T] [Fintype I] [Fintype J]

/--
id: F3855
from: [I0529, I0575, F3561, F3562, E04041]
keywords: [whole residual, exact prefix, transposed Down, output projection, attention output]

Project each product with the common time and channel vectors.
Use the original Boolean input to each output matrix.
-/
theorem residual (X E : T → J → F) (p : T → F) (c : J → F)
    (U : B → T → I → F) (W : B → I → J → F) (scale : F)
    (h : ∀ t j, X t j = scale * E t j + ∑ b, ∑ i, U b t i * W b i j) :
    cell p c X = scale * cell p c E +
      ∑ b, ∑ i, (∑ t, p t * U b t i) * (∑ j, c j * W b i j) := by
  have r (b : B) := PrefixTerminal.project p c (U b) (fun j i => W b i j)
  simp_rw [←r]
  simp only [cell,update,h,mul_add,sum_add_distrib]
  congr 1
  · simp only [mul_sum]
    refine sum_congr rfl fun t _ => sum_congr rfl fun j _ => ?_
    ring
  simp only [mul_sum]
  conv_lhs =>
    arg 2
    ext t
    rw [sum_comm (s := (univ : Finset J))]
  rw [sum_comm (s := (univ : Finset T))]

/--
id: F3856
from: [I0099, I0575, F0253, F3821, F3855, E04041]
keywords: [common row challenge, projected input, transposed weight, channel sumcheck]

Fold both factors through the same rows before mixing channels.
-/
theorem rows (W : B → I → J → F) (P : B → I → F)
    (c : J → F) (r : I → F) (z : F) :
    z * (∑ b, (∑ i, r i * P b i) * (∑ i, r i * ∑ j, W b i j * c j)) =
      ∑ b, ∑ j, (∑ i, r i * W b i j) * (z * (∑ i, r i * P b i) * c j) := by
  rw [mul_sum]
  refine sum_congr rfl fun b _ => ?_
  rw [SharedRows.middle (W b) r c, mul_sum, mul_sum]
  exact sum_congr rfl fun j _ => by ring

/--
id: F3857
from: [I0575, F3822, F3855, F3856, E04041]
keywords: [one upstream query, shared opening, channel overlap, division free]

After the channel reduction all input queries have one time and
row point. Keep the entire scalar even for a vanishing overlap.
-/
theorem sources (W : B → I → J → F) (U : B → T → I → F)
    (p : T → F) (c q : J → F) (r : I → F) (z : F) :
    (∑ b, (∑ j, q j * ∑ i, r i * W b i j) *
      (∑ j, q j * (z * (∑ i, r i * ∑ t, p t * U b t i) * c j))) =
    (z * ∑ j, q j * c j) *
      ∑ b, (∑ i, ∑ j, (r i*q j) * W b i j) *
        ∑ t, ∑ i, (p t*r i)*U b t i := by
  rw [mul_sum]
  refine sum_congr rfl fun b _ => ?_
  rw [VocabularyProof.address (W b) r q]
  have swap : (∑ i, r i * ∑ t, p t * U b t i) = ∑ t, ∑ i, (p t*r i)*U b t i := by
    simp only [mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun t _ => sum_congr rfl fun i _ => by ring
  rw [swap]
  generalize (∑ i, ∑ j, r i * q j * W b i j) = w
  generalize (∑ t, ∑ i, p t * r i * U b t i) = u
  simp only [mul_sum,sum_mul]
  exact sum_congr rfl fun j _ => by ring

end

/--
id: F3858
from: [I0523, I0575, F3522, F3843, E04044]
keywords: [integer lift, accumulated cap, exact updates, independent bounds]

Bound the sum by a collection of registered absolute envelopes.
A congruence on the whole sum suffices on each Boolean site.
-/
theorem whole (e x E X m : ℤ) (A : Finset B) (u cap : B → ℤ)
    (he : |e| ≤ E) (hx : |x| ≤ X) (hu : ∀ b ∈ A, |u b| ≤ cap b)
    (room : X + E + (∑ b ∈ A, cap b) < m)
    (eq : x ≡ e + ∑ b ∈ A, u b [ZMOD m]) :
    x = e + ∑ b ∈ A, u b := by
  have h : |∑ b ∈ A, u b| ≤ ∑ b ∈ A, cap b :=
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum hu)
  have r := (abs_sub x (e+∑ b ∈ A, u b)).trans
    (add_le_add hx ((abs_add_le e _).trans (add_le_add he h)))
  by_contra ne
  have s := Int.le_of_dvd (abs_pos.mpr (sub_ne_zero.mpr ne))
    ((dvd_abs _ _).mpr (Int.modEq_iff_dvd.mp eq.symm))
  omega

/--
id: F3859
from: [I0522, I0523, I0575, F3509, F3522, F3858, E04044]
keywords: [rounded direction, prefix, field margin, quotient, uniform bound]

Even the maximal registered ladder divisor fits the proposed lift
if the true prefix and the integer direction are bounded separately.
-/
theorem margin (h d r x : ℤ) (hh : |h| ≤ 32786) (hd : |d| ≤ 2^48)
    (hr : |r| ≤ 2^47) (hx : |x| < 2^59) (eq : x ≡ d*h+r [ZMOD 2^64-59]) :
    x = d*h+r := by
  have t : |d*h| ≤ 2^48*32786 := by
    rw [abs_mul]
    exact mul_le_mul hd hh (abs_nonneg _) (by positivity)
  have l := (abs_sub x (d*h+r)).trans (add_le_add hx.le
    ((abs_add_le _ _).trans (add_le_add t hr)))
  by_contra ne
  have s := Int.le_of_dvd (abs_pos.mpr (sub_ne_zero.mpr ne))
    ((dvd_abs _ _).mpr (Int.modEq_iff_dvd.mp eq.symm))
  omega

end Akita.DeferredUpdates
