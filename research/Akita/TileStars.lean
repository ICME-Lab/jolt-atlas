import Akita.RoutedFFN
import Akita.DeferredUpdates
import Akita.ProbeRound

/-! I0581. Fold tiles in the same quadratic rounds as score stars,
then expand each occurrence weight at the row and channel boundaries. -/
namespace Akita.TileStars
open Finset WordFold Polynomial DeferredUpdates RoutedFFN
noncomputable section
variable {F : Type} [Field F] {B I J T L : Type*}

/--
id: F3884
from: [I0568, I0575, I0581, E04084]
keywords: [tile sum, owner point, joint quadratic, product, delayed term]

A star product, a linear Gate term, a tile product and a pending
contribution can share two field elements in one round.
-/
theorem together (a b u v p q g h l m z d x : F) :
    nextClaim (a*u+b*v + (p+q) + g*l+h*m + z*d)
      (a*u+p+g*l) ((b-a)*(v-u)+(h-g)*(m-l)) x =
      mix x a b * mix x u v + mix x p q +
      mix x g h * mix x l m + x*z*d := by
  unfold nextClaim mix
  ring

def step (s a k h x : F) := nextClaim s a k x + x*(x^2-1)*h

/--
id: F3885
from: [I0154, I0542, I0581, E04074, E04084]
keywords: [row round, occurrence direction, independent interpolation, cubic product]

The two higher coefficients of a weighted pair can be computed
without division, even at zero left, right or occurrence weight.
-/
theorem cubic (a b c d e f x : F) :
    step (a*c*e+b*d*f) (a*c*e)
      ((b-a)*(d-c)*e+(b-a)*c*(f-e)+a*(d-c)*(f-e))
      ((b-a)*(d-c)*(f-e)) x =
      mix x a b * mix x c d * mix x e f := by
  unfold step nextClaim mix
  ring

/--
id: F3886
from: [I0542, I0575, I0581, E04084]
keywords: [cubic soundness, omitted endpoint, false sum, three roots]

With an unweighted sum of endpoints, an arbitrary fixed cubic
message repairs a false incoming value at most three times.
-/
theorem risk [DecidableEq F] (s a k h : F) (p : F[X]) (hp : p.natDegree ≤ 3)
    (bad : s ≠ p.eval 0+p.eval 1) (accept : Finset F)
    (ok : ∀ x ∈ accept, step s a k h x=p.eval x) : accept.card ≤ 3 := by
  let m : F[X] := C a + X*(C s - C 2 * C a + (X-1)*C k) + X*(X^2-1)*C h
  have d : m.natDegree ≤ 3 := by unfold m; compute_degree!
  have eval (x : F) : m.eval x=step s a k h x := by
    simp only [m, eval_add, eval_mul, eval_sub, eval_pow, eval_C, eval_one, eval_X,
      step, nextClaim]
  by_contra! big
  have eq : m=p := eq_of_natDegree_lt_card_of_eval_eq' _ _ accept
    (fun x hx => (eval x).trans (ok x hx)) (lt_of_le_of_lt (max_le d hp) big)
  apply bad
  rw [←eq,eval,eval]
  unfold step nextClaim
  ring

section
variable [Fintype I] [Fintype J] [Fintype L] [Fintype B]

def gatherTerms (r : I → F) (h : B → L → I → F) (a : B → L → J → F) (b : B) (j : J) :=
  ∑ l, (∑ i, r i*h b l i)*a b l j

def lifted (s : B → F) (r : I → F) (h : B → L → I → F)
    (a : B → L → J → F) (g : B → I → J → F) :=
  ∑ b, s b * ∑ l, (∑ i, r i*h b l i) *
    ∑ i, r i*(∑ j, a b l j*g b i j)

/--
id: F3887
from: [I0456, I0581, E04074, E04084]
keywords: [weighted occurrence, common feature, separate points, transpose, grouped projection]

After the tile and row draws, contract each independent row weight
into the input coefficients. Reuse the original matrix at one row point.
-/
theorem collect (s : B → F) (r : I → F) (h : B → L → I → F)
    (a : B → L → J → F) (g : B → I → J → F) :
    lifted s r h a g = weighted s r (small (gatherTerms r h a) g) := by
  refine sum_congr rfl fun b _ => congrArg (fun x => s b*x) ?_
  have swap (w : L → F) :
      (∑ l, w l * ∑ i, r i*(∑ j, a b l j * g b i j)) =
      ∑ i, r i * ∑ j, (∑ l, w l * a b l j) * g b i j := by
    simp only [sum_mul, mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  exact swap (fun l => ∑ i, r i * h b l i)

/--
id: F3888
from: [I0456, I0575, I0581, F3112, F3887, E04084]
keywords: [single scalar, shared channel, attention, Gate, mixed Up, transposed Down]

Delay the V read and expand the remaining Gate, Up and output
parts at the original tiles. The masks can include inactive tiles.
-/
theorem contract (s : B → F) (r : I → F) (h k : B → L → I → F)
    (a c : B → L → J → F) (v : B → J → F)
    (g u d : B → I → J → F) (value t noise : F) :
    lifted s r h a g + t*(value+lifted s r k c u) + noise*weighted s r (small v d) =
    t*value + ∑ b, ∑ j, ((s b*gatherTerms r h a b j)*column r g b j+
      (t*s b*gatherTerms r k c b j)*column r u b j+(noise*s b*v b j)*column r d b j) := by
  rw [collect,collect,←RoutedFFN.triple]
  ring

omit [Fintype B] in
/--
id: F3889
from: [I0456, I0529, I0581, E04074, E04084]
keywords: [common channel, time query, reused normalization, different occurrence directions]

A projected coefficient at the last channel requires a linear time
query on H, evaluated at that channel across the whole live input.
-/
theorem early [Fintype T] (r : I → F) (q : J → F) (h : B → L → I → F)
    (a : B → L → T → F) (x : B → T → J → F) (b : B) :
    (∑ j, q j * gatherTerms r h
      (fun y l k => ∑ t, a y l t * x y t k) b j) =
    ∑ t, (∑ l, (∑ i, r i*h b l i)*a b l t) * ∑ j, q j*x b t j := by
  have swap (w : L → F) :
      (∑ j, q j * ∑ l, w l * ∑ t, a b l t * x b t j) =
      ∑ t, (∑ l, w l * a b l t) * ∑ j, q j * x b t j := by
    have move (t : T) :
        (∑ l, w l * a b l t) * (∑ j, q j * x b t j) =
        ∑ l, ∑ j, (w l * a b l t) * (q j * x b t j) := by
      rw [sum_mul]
      simp only [mul_sum]
    simp only [move, mul_sum]
    rw [sum_comm]
    conv_rhs => rw [sum_comm]
    refine sum_congr rfl fun l _ => ?_
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  exact swap (fun l => ∑ i, r i * h b l i)

end

/--
id: F3890
from: [I0581, E04074, E04084]
keywords: [off-grid product, Boolean product, row interpolation, counterexample]

Two complementary vectors have zero product at both endpoints.
Their separate evaluations can have nonzero product away from both.
-/
theorem separate (x : F) (a : x ≠ 0) (b : x ≠ 1) :
    mix x (0*1) (1*0) ≠ mix x 0 1 * mix x 1 0 := by
  simp [mix,a]
  simpa only [sub_eq_add_neg] using (sub_ne_zero.mpr b.symm)

end
end Akita.TileStars
