import Akita.PrimeKeys
import Akita.LevelModel

/-! I0551. One common evaluation after a transpose of two planes and
one stationary bit, with a linear-message obstruction. -/
namespace Akita.TripleLayout
open Finset Polynomial LevelModel
noncomputable section
variable {F I : Type*} [Field F]

def swap (x : Fin 3 × Fin 2) : Fin 3 × Fin 2 :=
  if h : x.1.val < 2 then (x.2.castSucc,⟨x.1.val,by omega⟩) else x

/--
id: F3712
from: [I0551, F0381, F3257, E03866, E03867]
keywords: [bit transpose, involution, stationary position, common block]

The first two planes sharing a logical bit go to one physical
column. The third plane keeps both bit values.
-/
theorem pair :
    Function.Involutive swap ∧
    (∀ i : Fin 2, swap (0,i)=(i.castSucc,0) ∧ swap (1,i)=(i.castSucc,1) ∧
      swap (2,i)=(2,i)) := by
  unfold Function.Involutive
  decide

/--
id: F3713
from: [I0551, F3712, E03867]
keywords: [projection weights, paired plane, mixed column, transpose]

Take arbitrary weights at each logical bit without imposing a ratio
between the three digit projections.
-/
theorem transpose (X W : Fin 3 × Fin 2 → F) :
    (∑ i, W i * X i) = ∑ i, W (swap i) * X (swap i) := by
  exact (Equiv.sum_comp (Equiv.ofBijective swap pair.1.bijective)
    (fun i => W i*X i)).symm

def face (x y t : F) := (1-t)*x+t*y

/--
id: F3714
from: [I0551, F3594, F3596, F3713, E03867]
keywords: [two messages, arbitrary functional, common point, affine restriction]

Two side coefficients suffice for one linear functional on all
columns, including zero endpoint weights.
-/
theorem project (u v x y : I → F) (s : Finset I) (t : F) :
    (poly (∑ i ∈ s, v i*x i) (∑ i ∈ s, (u i*x i+v i*y i))
      (∑ i ∈ s, (u i+v i)*(y i-x i))).eval t =
    ∑ i ∈ s, (v i+t*(u i+v i))*face (x i) (y i) t := by
  simp only [poly,eval_add,eval_mul,eval_C,eval_X,eval_pow,sum_mul,←sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  unfold face
  ring

private theorem bound (u v w : F) : (poly u v w).natDegree ≤ 2 := by
  unfold poly
  refine natDegree_add_le_of_degree_le (natDegree_add_le_of_degree_le (by simp) ?_) ?_
  · exact (natDegree_C_mul_le _ _).trans (by simp)
  · exact (natDegree_C_mul_le _ _).trans (by simp)

private theorem same (a b c u v w : F) (D : Finset F) (size : 2<D.card)
    (ok : ∀ t ∈ D, (poly a b c).eval t = (poly u v w).eval t) :
    a=u ∧ b=v ∧ c=w := by
  have h := eq_of_natDegree_lt_card_of_eval_eq' (poly a b c) (poly u v w) D ok
    (lt_of_le_of_lt (max_le (bound ..) (bound ..)) size)
  have eq (i : ℕ) := congrArg (fun f : F[X] => f.coeff i) h
  have k := And.intro (eq 0) (And.intro (eq 1) (eq 2))
  simpa [poly,coeff_add,coeff_C,coeff_C_mul,coeff_X_pow,coeff_X] using k

/--
id: F3715
from: [I0551, F1806, F3597, F3714, E03867]
keywords: [degree two, independent challenge, conditional error, scalar functional]

Given genuine column evaluations a false middle coefficient can
pass at most two points.
-/
theorem risk (u v x y : I → F) (s : Finset I) (a b c : F)
    (bad : b ≠ ∑ i ∈ s, (u i*x i+v i*y i)) (D : Finset F)
    (ok : ∀ t ∈ D, (poly a b c).eval t =
      ∑ i ∈ s, (v i+t*(u i+v i))*face (x i) (y i) t) :
    D.card ≤ 2 := by
  by_contra! h
  apply bad
  exact (same _ _ _ _ _ _ D h (fun t ht =>
    (ok t ht).trans (project u v x y s t).symm)).2.1

def possible (a b c d t : F) : Prop :=
  ∃ x y z w : F, x+w=1 ∧ a*x+b*y+c*z+d*w=a ∧ face x z t=0 ∧ face y w t=0

/--
id: F3716
from: [I0551, F3592, F3714, E03870]
keywords: [one auxiliary scalar, endpoint ambiguity, independent directions, determinant]

The zero evaluation at both coordinates can agree with target one
and fixed auxiliary a whenever the kernel determinant is nonzero.
-/
theorem impersonate (a b c d t : F)
    (h : t*(t*b+(t-1)*d)-(t-1)*(t*a+(t-1)*c) ≠ 0) :
    possible a b c d t := by
  let p := t*a+(t-1)*c
  let q := t*b+(t-1)*d
  let D := t*q-(t-1)*p
  let r := (q-(t-1)*a)/D
  let s := (t*a-p)/D
  have det : D≠0 := h
  have dr : r*D=q-(t-1)*a := div_mul_cancel₀ _ det
  have ds : s*D=t*a-p := div_mul_cancel₀ _ det
  refine ⟨t*r,t*s,(t-1)*r,(t-1)*s,?_,?_,?_,?_⟩
  · apply mul_right_cancel₀ det
    rw [add_mul,mul_assoc,mul_assoc (t-1),dr,ds]
    unfold D
    ring
  · apply mul_right_cancel₀ det
    rw [show a*(t*r)+b*(t*s)+c*((t-1)*r)+d*((t-1)*s)=p*r+q*s by
      unfold p q
      ring, add_mul,mul_assoc,mul_assoc q,dr,ds]
    unfold D
    ring
  · unfold face
    ring
  · unfold face
    ring

/--
id: F3717
from: [I0551, F3597, F3715, F3716, E03870]
keywords: [one message obstruction, indistinguishable observations, perfect completeness, linear auxiliary]

For the target X₀+Y₁ on unrestricted arrays and any one linear
auxiliary, a false pair on zero arrays lacks an honest explanation
at no more than two points. The explanation may vary with the point.
-/
theorem obstruction (a b c d : F) (D : Finset F)
    (miss : ∀ t ∈ D, ¬possible a b c d t) : D.card ≤ 2 := by
  by_contra! h
  have eq (t : F) (ht : t ∈ D) :
      (poly (-c) (a+2*c-d) (b+d-a-c)).eval t = (poly 0 0 0).eval t := by
    have e : t*(t*b+(t-1)*d)-(t-1)*(t*a+(t-1)*c)=0 :=
      Classical.byContradiction fun g => miss t ht (impersonate a b c d t g)
    simp only [poly,eval_add,eval_mul,eval_C,eval_pow,eval_X]
    linear_combination e
  obtain ⟨l,r,s⟩ := same _ _ _ _ _ _ D h eq
  have z : c=0 := neg_eq_zero.mp l
  have y : d=a := by linear_combination -r + 2*z
  have x : b=0 := by linear_combination s-y+z
  obtain ⟨t,ht⟩ := card_pos.mp (by omega : 0 < D.card)
  refine miss t ht ⟨t,-t,t-1,-(t-1),by ring,?_,?_,?_⟩
  · rw [x,y,z]
    ring
  · unfold face
    ring
  · unfold face
    ring

end
end Akita.TripleLayout
