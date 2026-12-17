import Akita.TileStars
import Akita.FinalRead
import Akita.QuotientReads

/-! I0640. Contract two terminals at the already registered points.
The trace and the physical tiles must be fixed for the linear checks. -/
namespace Akita.MatrixTerminal
open Finset Polynomial DeferredUpdates
noncomputable section
variable {F I J : Type} [Field F]

/--
id: F4378
from: [I0640, I0581, F0202, F3852, E04596]
keywords: [term axis, quadratic sumcheck, deferred row, active pair]

A partial dot product uses only active pairs. Supply the left value
and curvature of this part. The extra linear claim acquires factor r.
-/
theorem term (s : Finset I) (a b u v : I → F) (r w : F) :
    nextClaim ((∑ i ∈ s, (a i*u i + b i*v i))+w)
      (∑ i ∈ s, a i*u i) (∑ i ∈ s, (b i-a i)*(v i-u i)) r =
    (∑ i ∈ s, WordFold.mix r (a i) (b i)*WordFold.mix r (u i) (v i)) + r*w := by
  simp_rw [WordFold.quadratic]
  unfold nextClaim WordFold.mix
  simp only [sum_add_distrib, sum_sub_distrib, ← sum_mul]
  have h : (∑ i ∈ s, r*(r-1)*(b i-a i)*(v i-u i)) =
      r*(r-1)*∑ i ∈ s, (b i-a i)*(v i-u i) := by
    rw [mul_sum]
    exact sum_congr rfl (fun _ _ => by ring)
  rw [h]
  ring

/--
id: F4379
from: [I0640, F0784, F3853, E04596]
keywords: [equality table, all ones, product of challenges, deferred summand]

The final weight is available even when some coordinates vanish.
-/
theorem corner (x : List F) :
    QuotientReads.weight x (2^x.length-1) = x.prod := by
  induction x with
  | nil => simp [QuotientReads.weight]
  | cons a x ih =>
    have pos : 0 < (2:ℕ)^x.length := by positivity
    rw [List.length_cons,pow_succ,QuotientReads.weight,
      if_neg (show ¬ (2^x.length*2-1)%2=0 by omega),
      show (2^x.length*2-1)/2=2^x.length-1 by omega,ih,List.prod_cons]

/--
id: F4380
from: [I0640, F3853, F4379]
keywords: [linear rows, omitted endpoint, quadratic reduction, equality weight]

The 643 linear contributions require no separate field at the end
of the term reduction. One common weight applies to all of them.
-/
theorem linearRows (xs : List (F × F × F)) (g l : F) :
    let pts := xs.map Prod.fst
    xs.foldl (fun w e => nextClaim w e.2.1 e.2.2 e.1) (g+l) =
    xs.foldl (fun w e => nextClaim w e.2.1 e.2.2 e.1) g +
      QuotientReads.weight pts (2^pts.length-1)*l := by
  dsimp only
  rw [corner]
  simpa using DeferredUpdates.carry xs g 1 l

/--
id: F4381
from: [I0640, F3113, F3888, E04596]
keywords: [projected right endpoint, late challenge, error event, direct Value]

The right endpoint must be bound before the column mixer. At most one
choice can fix a false claim or a false right endpoint. No division by d.
-/
theorem projected (g d theta l x y z a b : F)
    (bad : g ≠ theta*l+(x+y)*z ∨ d ≠ z)
    (p : g+a*d = theta*l+d*x+a*z+d*y)
    (q : g+b*d = theta*l+d*x+b*z+d*y) : a=b := by
  apply RoutedFFN.bindDown g d (theta*l) (x+y) z a b bad
  · linear_combination p
  · linear_combination q

/--
id: F4382
from: [I0640, F4381]
keywords: [challenge order, affine equation, omitted endpoint, counterexample]

The order condition matters even if both true factors are zero.
With a known nonzero mixer one can solve for d for a false unit goal.
-/
theorem early (a : F) (ha : a ≠ 0) :
    1+a*(-a⁻¹) = (0:F) ∧ (1:F) ≠ 0 := by
  simp [ha]

/--
id: F4383
from: [I0640, F3885, F3852, E04595]
keywords: [cubic column, active triple, delayed Value, interpolation]

The device can omit the trace-only term in a cubic step. The
unchanged two high coefficients still represent the active triple.
-/
theorem column (a b c d e f x y : F) :
    TileStars.step (a*c*e+b*d*f+y) (a*c*e)
      ((b-a)*(d-c)*e+(b-a)*c*(f-e)+a*(d-c)*(f-e))
      ((b-a)*(d-c)*(f-e)) x =
      WordFold.mix x a b * WordFold.mix x c d * WordFold.mix x e f + x*y := by
  rw [← TileStars.cubic]
  unfold TileStars.step nextClaim
  ring

/--
id: F4384
from: [I0640, F3886, F4383]
keywords: [column challenge, cubic discrepancy, false claim, projection]

A previously fixed summand times the challenge is still a cubic
target. The old local error bound applies even to dishonest messages.
-/
theorem columnRisk [DecidableEq F] (s a k h d : F) (p : F[X]) (hp : p.natDegree ≤ 3)
    (bad : s ≠ p.eval 0+p.eval 1+d) (accept : Finset F)
    (ok : ∀ r ∈ accept, TileStars.step s a k h r=p.eval r+r*d) : accept.card ≤ 3 := by
  refine TileStars.risk s a k h (p+X*C d) ?_ ?_ accept ?_
  · exact (natDegree_add_le _ _).trans (max_le hp (by compute_degree!))
  · simpa [add_assoc] using bad
  · simpa [mul_comm d] using ok

/--
id: F4385
from: [I0640, F4379, F4383, F3853]
keywords: [column reduction, delayed Value, cubic updates, all ones]

The Value part of the left factor reaches the scalar check with
weight d times the last column selector, even at Boolean challenges.
-/
theorem values (xs : List (F × F × F × F)) (g d y : F) :
    let pts := xs.map Prod.fst
    let applyStep := fun (w : F) (t : F × F × F × F) =>
      TileStars.step w t.2.1 t.2.2.1 t.2.2.2 t.1
    xs.foldl applyStep (g+d*y) = xs.foldl applyStep g +
      (QuotientReads.weight pts (2^pts.length-1)*d)*y := by
  dsimp only
  rw [corner]
  induction xs generalizing g d with
  | nil => simp
  | cons t xs ih =>
    simp only [List.map_cons,List.prod_cons,List.foldl_cons]
    have h (a k u r : F) : TileStars.step (g+d*y) a k u r =
        TileStars.step g a k u r + (r*d)*y := by
      unfold TileStars.step nextClaim
      ring
    rw [h,ih]
    ring

/--
id: F4386
from: [I0640, F3887, F3888, E04596]
keywords: [linear row, shared tag, column expansion, Value coefficient]

Gather the two coefficient families separately. The Value factor is
held aside for the previous carry. The right coefficient never gains d.
-/
theorem tags (s t : Finset I) (l u v z w b : I → F) (theta d a : F) :
    theta*(∑ i ∈ s, b i*l i) + d*(∑ i ∈ t, w i*(b i*u i)) +
      a*(∑ i ∈ t, w i*z i) + d*(∑ i ∈ t, w i*(b i*v i)) =
    (∑ i ∈ s, (theta*b i)*l i) +
      (∑ i ∈ t, ((d*w i*b i)*u i+(a*w i)*z i)) +
      ∑ i ∈ t, (d*w i*b i)*v i := by
  simp only [mul_sum,sum_add_distrib,mul_assoc]
  ring

/--
id: F4387
from: [I0640, F4174, F3889]
keywords: [corrected matrix, shift selector, physical tiles, common channel]

Apply edits to each component before mixing. The shift mask belongs
to a third factor evaluated independently at the same column point.
-/
theorem corrected (s : Finset I) (q v k m n e f : I → F) (a z : F) :
    (∑ i ∈ s, q i*((m i+e i)+z*(n i+f i))) *
    (∑ i ∈ s, q i*v i) * (∑ i ∈ s, q i*(a*k i)) =
    (((∑ i ∈ s, q i*m i)+(∑ i ∈ s, q i*e i))+
      z*((∑ i ∈ s, q i*n i)+(∑ i ∈ s, q i*f i))) *
    (a*(∑ i ∈ s, q i*k i)) * (∑ i ∈ s, q i*v i) := by
  simp only [mul_add,sum_add_distrib]
  have scale (x : I → F) (r : F) :
      (∑ i ∈ s, q i*(r*x i)) = r*(∑ i ∈ s, q i*x i) := by
    rw [mul_sum]
    exact sum_congr rfl (fun _ _ => by ring)
  rw [scale n z,scale f z,scale k a]
  ring

/--
id: F4388
from: [I0640, F4174, F4386, F4387]
keywords: [residual, shared trace, public projection, matrix terminal]

Move the known channels to the target and both private families
to the trace. The delayed read has the same final fresh multiplier.
-/
theorem residual (s : Finset I) (m x : I → F) (g t c k h v a : F) :
    g+a*(c-k) - (t+(∑ i ∈ s, (a*m i)*x i)+(a*h)*v) =
    (g-t)+a*(c-(k+(∑ i ∈ s, m i*x i)+h*v)) := by
  simp only [mul_sub, mul_add, mul_sum, mul_assoc]
  ring

/--
id: F4389
from: [I0640, F4388, F3113]
keywords: [trace residual, late scalar, fixed openings, bad challenge]

After binding the physical values a fresh scalar suffices to merge
two fixed errors. A false joint equation passes at most once.
-/
theorem late (r c a b : F) (bad : r ≠ 0 ∨ c ≠ 0)
    (p : r+a*c=0) (q : r+b*c=0) : a=b := by
  by_cases h : c=0
  · simp [h] at bad p
    exact (bad p).elim
  apply mul_right_cancel₀ h
  linear_combination p-q

/--
id: F4390
from: [I0640, O0346, E04596]
keywords: [matrix layout, read slots, term axis, proof length]

The linear rows are four attention reads per layer, three
vocabulary groups and the 84 Gate keys. Each nonlinear term has a right tile, and
only the 84 Up terms also consume a left tile in the column batch.
-/
theorem size :
    let l := 4*28+3*149+84
    let p := 84+2*28
    let reads := l+84+p
    let old := 16*(1+30+3*(l+p)+30+3*reads+737)
    let new := 16*(1+30+2*8+1+30+737)
    l=643 ∧ p=140 ∧ l+p=783 ∧ reads=867 ∧
    2^7<p ∧ p≤2^8 ∧ old=91968 ∧ new=13040 ∧ old-new=78928 := by decide

end
end Akita.MatrixTerminal
