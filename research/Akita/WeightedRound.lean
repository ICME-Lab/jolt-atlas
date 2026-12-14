import Akita.TreeEndpoints
import Mathlib.Algebra.Polynomial.Eval.Degree

/-! I0154. An unmasked equality round in the basis 1, t−x, t(t−1).
The external check in UseRounds.lean instantiates FlashProve's RoundFormat. -/
namespace Akita.WeightedRound

open Finset Polynomial TreeEndpoints LowProjection

variable {F I : Type*} [Field F]

def update (x s d k t : F) := s + (t-x)*d + t*(t-1)*k

noncomputable def wire (x s d k : F) : F[X] :=
  C s + (X - C x)*C d + X*(X-1)*C k

/--
id: F0729
from: [I0154]
keywords: [sumcheck, quadratic, polynomial evaluation, difference basis]

Evaluation of the transmitted polynomial gives the verifier update in the difference basis.
-/
theorem evalWire (x s d k t : F) : (wire x s d k).eval t = update x s d k t := by
  simp [wire, update]

/--
id: F0730
from: [I0154]
keywords: [degree bound, quadratic, weighted sumcheck, polynomial]

For every claim and every pair of messages the verifier polynomial has degree at most two.
-/
theorem degreeBound (x s d k : F) : (wire x s d k).natDegree ≤ 2 := by
  have h (u : F) : (X - C u).natDegree ≤ 1 :=
    (natDegree_sub_le ..).trans (max_le (by simp) (by simp))
  have h1 : (X - 1 : F[X]).natDegree ≤ 1 := by simpa using h 1
  apply (natDegree_add_le ..).trans
  refine max_le ((natDegree_add_le ..).trans (max_le (by simp) ?_)) ?_
  · exact natDegree_mul_le.trans (by simp)
  · apply natDegree_mul_le.trans
    rw [natDegree_C, add_zero]
    exact natDegree_mul_le.trans (Nat.add_le_add (by simp : (X : F[X]).natDegree ≤ 1) h1)

/--
id: F0731
from: [I0154, F0729]
keywords: [weighted sum, equality polynomial, sumcheck, completeness]

The equality functional applied to any message returns the incoming claim, even at a Boolean coordinate.
-/
theorem functional (x s d k : F) :
    (1-x)*(wire x s d k).eval 0 + x*(wire x s d k).eval 1 = s := by
  rw [evalWire, evalWire]
  unfold update
  ring

/--
id: F0732
from: [I0154]
keywords: [sumcheck, interpolation, monomial coefficients, equality round]

The endpoint difference and quadratic coefficient reconstruct every degree-at-most-two polynomial from its weighted sum.
-/
theorem complete (x t : F) (p : F[X]) (hp : p.natDegree ≤ 2) :
    update x ((1-x)*p.eval 0+x*p.eval 1) (p.eval 1-p.eval 0) (p.coeff 2) t = p.eval t := by
  have h : p.natDegree < 3 := Nat.lt_succ_of_le hp
  simp only [update, eval_eq_sum_range' h, sum_range_succ, sum_range_zero]
  ring

/--
id: F0733
from: [I0154]
keywords: [GKR, endpoint reuse, equality round, curvature]

Two known endpoints determine the first difference in a weighted round, leaving only the curvature to transmit.
-/
theorem carry (x a b k t : F) :
    update x ((1-x)*a+x*b) (b-a) k t = quad t a b k := by
  unfold update quad
  ring

/--
id: F0734
from: [I0154, F0722, F0733]
keywords: [product tree, GKR, one scalar, equality round]

A common suffix evaluation of two scalar products determines the next first-round message up to the weighted product of differences.
-/
theorem scalarRound (s : Finset I) (w a b c d : I → F)
    (p q x t : F) (ha : p = ∑ i ∈ s, w i * (a i * b i))
    (hb : q = ∑ i ∈ s, w i * (c i * d i)) :
    update x ((1-x)*p+x*q) (q-p) (∑ i ∈ s, w i * ((c i-a i)*(d i-b i))) t =
    ∑ i ∈ s, w i * (mix t (a i) (c i) * mix t (b i) (d i)) := by
  rw [carry, TreeEndpoints.scalar _ _ _ _ _ _ _ _ ha hb]

/--
id: F0735
from: [I0154, F0721, F0733]
keywords: [LogUp-GKR, fraction tree, projection, one scalar]

A fresh projection of two known fraction pairs and one projected difference sum suffice at a shared suffix.
-/
theorem fractionRound (s : Finset I) (w : I → F) (a b c d : I → F × F)
    (p q : F × F) (ha : p = endpoint s w a b) (hb : q = endpoint s w c d) (r x t : F) :
    update x ((1-x)*proj r p+x*proj r q) (proj r q-proj r p)
      (∑ i ∈ s, w i * proj r (join (c i-a i) (d i-b i))) t =
    ∑ i ∈ s, w i * proj r (join (line t (a i) (c i)) (line t (b i) (d i))) := by
  rw [carry, TreeEndpoints.fractions _ _ _ _ _ _ _ _ ha hb]

/--
id: F0736
from: [I0154, F0733]
keywords: [sumcheck, curvature, bad challenge, endpoint reuse]

With correct endpoints and incorrect curvature the only accepting challenges are zero and one.
-/
theorem curvature (x a b k l t : F) (diff : k ≠ l) :
    update x ((1-x)*a+x*b) (b-a) k t = quad t a b l ↔ t = 0 ∨ t = 1 := by
  rw [carry]
  unfold quad
  rw [add_right_inj, ← sub_eq_zero, ← mul_sub]
  simp [sub_eq_zero, diff]

/--
id: F0737
from: [I0154, F0731]
keywords: [sumcheck, soundness error, nonzero polynomial, weighted sum]

A false incoming weighted sum makes the difference polynomial nonzero for every fixed message.
-/
theorem discrepancy (x s d k : F) (p : F[X]) (bad : s ≠ (1-x)*p.eval 0+x*p.eval 1) :
    wire x s d k - p ≠ 0 := by
  intro h
  rw [← sub_eq_zero.mp h, functional] at bad
  exact bad rfl

/--
id: F0738
from: [I0154, F0729, F0730, F0737]
keywords: [sumcheck, bad challenge, polynomial roots, soundness error]

With a false incoming weighted sum and a fixed message, at most two challenges agree with the true quadratic.
-/
theorem roots [DecidableEq F] (x s d k : F) (p : F[X]) (hp : p.natDegree ≤ 2)
    (bad : s ≠ (1-x)*p.eval 0+x*p.eval 1) (accept : Finset F)
    (ok : ∀ t ∈ accept, update x s d k t = p.eval t) : accept.card ≤ 2 := by
  refine (card_le_card (t := (wire x s d k - p).roots.toFinset) ?_).trans
    ((Multiset.toFinset_card_le _).trans ((card_roots' _).trans
      ((natDegree_sub_le _ _).trans (max_le (degreeBound ..) hp))))
  intro t ht
  apply Multiset.mem_toFinset.mpr
  apply (mem_roots (discrepancy x s d k p bad)).mpr
  change (wire x s d k - p).eval t = 0
  rw [eval_sub, evalWire, ok t ht, sub_self]

/--
id: F0739
from: [I0154]
keywords: [communication cost, sumcheck, endpoint reuse, product tree]

Across the n nonempty layers of a tree on 2^(n+1) leaves, replacing three scalars per round by one then two saves n(n+1)/2 + n scalars.
-/
theorem savings (n : ℕ) :
    2 * (∑ i ∈ range n, (3*(i+1) - (1+2*i))) = n*(n+1) + 2*n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, mul_add, ih]
    have h : 3*(n+1) - (1+2*n) = n+2 := by omega
    rw [h]
    ring

end Akita.WeightedRound
