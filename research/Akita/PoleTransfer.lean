import Akita.WeightedRound

/-! I0465. Reduce the two upper projections to a single fresh pole at a
node of four leaves. The old test can be any function of both tuples. -/
namespace Akita.PoleTransfer
open Finset Polynomial TreeEndpoints
noncomputable section
variable {F I J A : Type*} [Field F]

def value (m h k r s z : F) := (((m*z+h)*z+k)*z+r)*z+s

/--
id: F3180
from: [I0465, E03299]
keywords: [LogUp, fraction tree, signed keys, quartic denominator, weighted numerator]

Write each key as an additive shift. The two top unknown coefficients of each component
of a quartet use only pair sums, products and the two first weighted moments.
-/
theorem quartet (a b c d u v w y z : F) :
    join (join (u,z+a) (v,z+b)) (join (w,z+c) (y,z+d)) =
    (value 0 (u+v+w+y)
      ((u+v)*(c+d)+(w+y)*(a+b)+(u*b+v*a)+(w*d+y*c))
      ((u+v)*(c*d)+(w+y)*(a*b)+(u*b+v*a)*(c+d)+(w*d+y*c)*(a+b))
      ((u*b+v*a)*(c*d)+(w*d+y*c)*(a*b)) z,
     value 1 (a+b+c+d) (a*b+c*d+(a+b)*(c+d))
       ((a+b)*(c*d)+(c+d)*(a*b)) (a*b*c*d) z) := by
  simp only [join, value, Prod.mk.injEq]
  constructor <;> ring

/--
id: F3181
from: [I0465, E03302]
keywords: [multilinear projection, pole, coefficient extraction, implicit padding]

A common suffix projection preserves the quartic shape. It sends the common leading
term to its product with the sum of all projection weights.
-/
theorem project (t : Finset J) (l h k r s : J → F) (m z : F) :
    (∑ i ∈ t, l i * value m (h i) (k i) (r i) (s i) z) =
    value ((∑ i ∈ t, l i)*m) (∑ i ∈ t, l i*h i) (∑ i ∈ t, l i*k i)
      (∑ i ∈ t, l i*r i) (∑ i ∈ t, l i*s i) z := by
  simp only [value, sum_mul, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

def low (h k r s : F) : F[X] := ((C h * X + C k) * X + C r) * X + C s
def read (m : F) (p : F[X]) (z : F) := m*z^4 + p.eval z

/--
id: F3182
from: [I0465]
keywords: [cubic polynomial, pole evaluation, leading coefficient]

The residual polynomial and the public fourth degree coefficient recover the complete value.
-/
theorem evaluate (m h k r s z : F) :
    read m (low h k r s) z = value m h k r s z := by
  simp only [read, low, value, eval_add, eval_mul, eval_C, eval_X]
  ring

/--
id: F3183
from: [I0465]
keywords: [degree bound, cubic polynomial, Horner form]

Every residual sent in the four-leaf format has degree at most three.
-/
theorem degree (h k r s : F) : (low h k r s).natDegree ≤ 3 := by
  have step (p : F[X]) (b : F) (d : ℕ) (hp : p.natDegree ≤ d) :
      (p*X+C b).natDegree ≤ d+1 :=
    (natDegree_add_le ..).trans (max_le (natDegree_mul_le.trans
      (Nat.add_le_add hp (by simp))) (by simp))
  exact step _ _ 2 (step _ _ 1 (step _ _ 0 (by simp)))

def slope (a b m h k u v : F) :=
  ((v-value m h k 0 0 b) - (u-value m h k 0 0 a)) / (b-a)

def cut (a b m h k u v : F) : F[X] :=
  let r := slope a b m h k u v
  low h k r (u-value m h k 0 0 a-r*a)

/--
id: F3184
from: [I0465, F3182]
keywords: [interpolation, old poles, binding, quartic]

Arbitrary endpoints, public leading coefficient and two transmitted coefficients
determine a wire polynomial that passes through both endpoints at distinct old poles.
-/
theorem endpoints (a b m h k u v : F) (diff : b ≠ a) :
    read m (cut a b m h k u v) a = u ∧ read m (cut a b m h k u v) b = v := by
  simp only [cut, evaluate]
  have hs : slope a b m h k u v * (b-a) =
      (v-value m h k 0 0 b) - (u-value m h k 0 0 a) :=
    div_mul_cancel₀ _ (sub_ne_zero.mpr diff)
  unfold value at hs ⊢
  constructor
  · ring
  · linear_combination hs

/--
id: F3185
from: [I0465]
keywords: [interpolation, completeness, fraction tree, distinct poles]

Honest coefficients recover the actual polynomial for every fresh evaluation.
-/
theorem recover (a b m h k r s : F) (diff : b ≠ a) :
    cut a b m h k (value m h k r s a) (value m h k r s b) = low h k r s := by
  have hs : slope a b m h k (value m h k r s a) (value m h k r s b) = r := by
    apply (div_eq_iff (sub_ne_zero.mpr diff)).mpr
    unfold value
    ring
  simp only [cut, hs]
  congr 1
  unfold value
  ring

/--
id: F3186
from: [I0465, F0738, E03302]
keywords: [vector polynomial, degree bound, common challenge, soundness error]

If a fixed functional differs, find one false component before the common draw.
Agreement of all continued claims requires a root of this component difference.
-/
theorem transfer [DecidableEq F] (p q : I → F[X]) (d : ℕ)
    (hp : ∀ i, (p i).natDegree ≤ d) (hq : ∀ i, (q i).natDegree ≤ d)
    (test : (I → F[X]) → A) (bad : test p ≠ test q)
    (accept : Finset F) (ok : ∀ z ∈ accept, ∀ i, (p i).eval z = (q i).eval z) :
    accept.card ≤ d := by
  obtain ⟨i,hi⟩ := Function.ne_iff.mp (fun e : p = q => bad (congrArg test e))
  refine (card_le_card (t := (p i - q i).roots.toFinset) ?_).trans
    ((Multiset.toFinset_card_le _).trans ((card_roots' _).trans
      ((natDegree_sub_le ..).trans (max_le (hp i) (hq i)))))
  intro z hz
  apply Multiset.mem_toFinset.mpr
  apply (mem_roots (sub_ne_zero.mpr hi)).mpr
  change (p i - q i).eval z = 0
  rw [eval_sub, ok z hz, sub_self]

/--
id: F3187
from: [I0465, F3183, F3184, F3186]
keywords: [LogUp, GKR, sibling endpoints, pole transfer, three roots]

For any incorrect functional of the two old tuples the four-leaf format has
at most three good continuations, regardless of the number of sibling slots.
-/
theorem bind [DecidableEq F] (a b : F) (diff : b ≠ a) (m h k u v : I → F)
    (p : I → F[X]) (hp : ∀ i, (p i).natDegree ≤ 3)
    (test : (I → F) → (I → F) → A)
    (bad : test u v ≠ test (fun i => read (m i) (p i) a) (fun i => read (m i) (p i) b))
    (accept : Finset F)
    (ok : ∀ z ∈ accept, ∀ i, read (m i) (cut a b (m i) (h i) (k i) (u i) (v i)) z =
      read (m i) (p i) z) :
    accept.card ≤ 3 := by
  let q := fun i => cut a b (m i) (h i) (k i) (u i) (v i)
  refine transfer q p 3 (fun i => degree ..) hp
    (fun w => test (fun i => read (m i) (w i) a) (fun i => read (m i) (w i) b))
    ?_ accept ?_
  · have h₀ : (fun i => read (m i) (q i) a) = u :=
      funext fun i => (endpoints _ _ _ _ _ _ _ diff).1
    have h₁ : (fun i => read (m i) (q i) b) = v :=
      funext fun i => (endpoints _ _ _ _ _ _ _ diff).2
    simp only [h₀, h₁]
    exact bad
  · exact fun z hz i => add_left_cancel (ok z hz i)

end
end Akita.PoleTransfer
