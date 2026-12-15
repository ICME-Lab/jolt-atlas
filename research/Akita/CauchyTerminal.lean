import Akita.DeficitLookup
import Akita.HalfTree

/-! I0294. Evaluate a reciprocal column at a binary terminal
using a short numerator and public multipoint evaluation. -/
namespace Akita.CauchyTerminal
open Finset Polynomial
noncomputable section
variable {F I J : Type*} [Field F]

def den (s : Finset F) : F[X] := ∏ j ∈ s, (X-C j)

variable [DecidableEq F]

omit [DecidableEq F] in
/--
id: F2045
from: [I0294, F0663, F0665, E02387]
keywords: [Cauchy kernel, pole exclusion, public denominator, empty set]

A zero at any occupied pole is observable in the denominator
irrespective of whether its evaluation weight is zero. -/
theorem safe (s : Finset F) (x : F) :
    (den s).eval x ≠ 0 ↔ x ∉ s := by
  rw [den,eval_prod,prod_ne_zero_iff]
  simp only [eval_sub,eval_X,eval_C,sub_ne_zero]
  exact ⟨fun h hx => h x hx rfl,fun h _ hi e => h (e ▸ hi)⟩

/--
id: F2046
from: [I0294, F0663, F0665, F2045, E02387, E02389]
keywords: [partial fractions, low mask, numerator degree, rational evaluation]

The same degree-bounded numerator works at every pole and
every high coordinate. Only the low weights are needed. -/
theorem rational (s : Finset F) (v : F → F) (x : F) (ok : x ∉ s) :
    (Poles.clear s v).natDegree ≤ #s-1 ∧
    (Poles.clear s v).eval x / (den s).eval x = ∑ j ∈ s, v j/(x-j) := by
  refine ⟨Poles.degree s v, (div_eq_iff ((safe s x).mpr ok)).mpr ?_⟩
  rw [Poles.denominator _ _ _ ok,den,eval_prod]
  simp

/--
id: F2047
from: [I0294, F1502, F2046, E02387]
keywords: [multilinear terminal, split key, weighted reciprocal, Cauchy matrix]

For an additive key and product mask the dense two-dimensional
terminal equals a short list of univariate evaluations. -/
theorem contract (h : Finset I) (s : Finset F) (a u : I → F) (v : F → F)
    (z : F) (ok : ∀ i ∈ h, z-a i ∉ s) :
    (∑ i ∈ h, ∑ j ∈ s, (u i*v j)/(z-(a i+j))) =
      ∑ i ∈ h, u i*((Poles.clear s v).eval (z-a i)/(den s).eval (z-a i)) := by
  refine sum_congr rfl fun i hi => ?_
  rw [(rational s v (z-a i) (ok i hi)).2,mul_sum]
  exact sum_congr rfl fun j _ => by rw [mul_div_assoc,sub_add_eq_sub_sub]

omit [DecidableEq F] in
/--
id: F2048
from: [I0294, F0114, I0149, E02390]
keywords: [equality weights, product mask, binary coordinate split, multiplicative tensor]

Binary equality weights on disjoint axes already have the
product form needed in the rational terminal. -/
theorem mask [Fintype I] [Fintype J] (x : I ⊕ J → F) (b : I ⊕ J → Bool) :
    (∏ i, if b i then x i else 1-x i) =
      (∏ i, if b (.inl i) then x (.inl i) else 1-x (.inl i))*
      (∏ j, if b (.inr j) then x (.inr j) else 1-x (.inr j)) :=
  Fintype.prod_sum_type _

/--
id: F2049
from: [I0294, F2045, F2047, E02390]
keywords: [Taylor shift, fixed tree, negative axis, pole translation]

Move the pole into both polynomials once. The subproduct
tree for evaluating the shifted polynomials uses fixed points. -/
theorem shift (s : Finset F) (v : F → F) (z x : F) :
    ((Poles.clear s v).comp (X+C z)).eval (-x) = (Poles.clear s v).eval (z-x) ∧
    ((den s).comp (X+C z)).eval (-x) = (den s).eval (z-x) := by
  simp only [eval_comp,eval_add,eval_X,eval_C,neg_add_eq_sub,true_and]

omit [DecidableEq F] in
/--
id: F2050
from: [I0294, F0111, E02389, E02390]
keywords: [subproduct tree, remainder descent, evaluation at root]

Taking a remainder at any ancestor leaves every descendant
value unchanged, including a zero denominator. -/
theorem descend (p : F[X]) (s : Finset I) (a : I → F) (i : I) (hi : i ∈ s) :
    (p %ₘ (∏ j ∈ s, (X-C (a j)))).eval (a i) = p.eval (a i) := by
  let d := ∏ j ∈ s, (X-C (a j))
  have z : d.eval (a i) = 0 := by
    rw [show d=∏ j ∈ s, (X-C (a j)) by rfl,eval_prod]
    exact prod_eq_zero hi (by simp)
  have h := congrArg (fun q : F[X] => q.eval (a i)) (modByMonic_add_div p d)
  simpa only [eval_add,eval_mul,z,zero_mul,add_zero] using h

/-- Build one shared rational function on a list of independent low bits.
An empty list has one entry at the origin with unit weight. -/
def pair : List (F × F) → F[X] × F[X]
  | [] => (1,X)
  | (d,x)::tail =>
    let (n,b) := pair tail
    (C (1-x)*n*b.comp (X-C d) + C x*n.comp (X-C d)*b, b*b.comp (X-C d))

def valid : List (F × F) → F → Prop
  | [], z => z ≠ 0
  | (d,_)::tail, z => valid tail z ∧ valid tail (z-d)

def low : List (F × F) → F → F
  | [], z => 1/z
  | (d,x)::tail, z => (1-x)*low tail z+x*low tail (z-d)

omit [DecidableEq F] in
/--
id: F2051
from: [I0294, F1505, F2045, E02390]
keywords: [shifted numerator, product mask, reused subtree, pole rejection]

A single shifted copy per bit suffices to represent the low
contraction. All denominator hits remain visible. -/
theorem build (l : List (F × F)) (z : F) :
    ((pair l).2.eval z ≠ 0 ↔ valid l z) ∧
    (valid l z → (pair l).1.eval z/(pair l).2.eval z=low l z) := by
  induction l generalizing z with
  | nil => simp [pair,valid,low]
  | cons dx l ih =>
    rcases dx with ⟨d,x⟩
    have l0 := ih z
    have l1 := ih (z-d)
    simp only [pair,eval_add,eval_mul,eval_comp,eval_sub,eval_C,eval_X,valid,low]
    constructor
    · rw [mul_ne_zero_iff,l0.1,l1.1]
    rintro ⟨h₀,h₁⟩
    rw [← l0.2 h₀,← l1.2 h₁]
    have n₀ := l0.1.mpr h₀
    have n₁ := l1.1.mpr h₁
    field_simp

omit [DecidableEq F] in
/--
id: F2052
from: [I0294, F2048, F2051, E02390]
keywords: [multilinear mask, arbitrary key shift, low bit expansion]

An extra binary coordinate is a translated copy with a scalar
weight. Its two parts can be indexed by the same type. -/
theorem bit (s : Finset I) (a v : I → F) (x z d : F) :
    (∑ i ∈ s, (((1-x)*v i)/(z-a i)+ (x*v i)/(z-(a i+d)))) =
      (1-x)*(∑ i ∈ s, v i/(z-a i))+x*(∑ i ∈ s, v i/(z-d-a i)) := by
  rw [mul_sum,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun i _ => by
    rw [mul_div_assoc,mul_div_assoc,show z-(a i+d)=z-d-a i by ring]

omit [DecidableEq F] in
/--
id: F2053
from: [I0294, F2047, E02391]
keywords: [fractional linear key, rational kernel, nonzero slope, row adjustment]

A fractional linear key in the low coordinate needs only one
Cauchy evaluation and a common low mass for each row. -/
theorem mobius (a b c d z y : F) (key : c*y+d ≠ 0)
    (u : z*c-a ≠ 0) (live : z-(a*y+b)/(c*y+d) ≠ 0) :
    let p := z*c-a
    let v := z*d-b
    z-(a*y+b)/(c*y+d) ≠ 0 ∧ -v/p-y ≠ 0 ∧
    1/(z-(a*y+b)/(c*y+d))=c/p+(c*v-d*p)/p^2*(1/(-v/p-y)) := by
  dsimp only
  have h : (z*c-a)*y+(z*d-b) ≠ 0 := by
    have prod := mul_ne_zero live key
    rw [sub_mul,div_mul_cancel₀ _ key] at prod
    convert prod using 1
    ring
  have k : -(z*d-b)/(z*c-a)-y ≠ 0 := by
    intro bad
    apply h
    have e := (div_eq_iff u).mp (sub_eq_zero.mp bad)
    linear_combination -e
  refine ⟨live,k,?_⟩
  have lhs := (div_eq_div_iff live h).mpr (show
      1*((z*c-a)*y+(z*d-b))=(c*y+d)*(z-(a*y+b)/(c*y+d)) by
    rw [mul_comm (c*y+d),sub_mul _ _ (c*y+d),div_mul_cancel₀ _ key]
    ring)
  have rhs := (div_eq_div_iff k h).mpr (show
      1*((z*c-a)*y+(z*d-b))= -(z*c-a)*(-(z*d-b)/(z*c-a)-y) by
    rw [neg_mul,mul_sub,mul_div_cancel₀ _ u]
    ring)
  rw [lhs,rhs]
  have basic (p v : F) (nz : p ≠ 0) (ok : p*y+v ≠ 0) :
      (c*y+d)/(p*y+v) = c/p+(c*v-d*p)/p^2*(-p/(p*y+v)) := by
    apply (div_eq_iff ok).mpr
    rw [add_mul _ _ (p*y+v),mul_assoc _ (-p/(p*y+v)),div_mul_cancel₀ _ ok]
    field_simp
    ring
  exact basic _ _ u h

omit [DecidableEq F] in
/--
id: F2054
from: [I0294, F2053, E02391]
keywords: [zero slope, first moment, exceptional point, Mobius]

When the slope vanishes, the first two low moments suffice
instead. A zero remaining denominator is an actual pole. -/
theorem flat (a b c d z y : F) (key : c*y+d ≠ 0)
    (u : z*c-a=0) :
    (z-(a*y+b)/(c*y+d)=0 ↔ z*d-b=0) ∧
    (z*d-b≠0 → 1/(z-(a*y+b)/(c*y+d))=(c*y+d)/(z*d-b)) := by
  have eq : (z-(a*y+b)/(c*y+d))*(c*y+d) = z*d-b := by
    rw [sub_mul,div_mul_cancel₀ _ key]
    linear_combination y*u
  rw [← eq]
  constructor
  · simp [key]
  intro h
  have nz := (mul_ne_zero_iff.mp h).1
  exact (div_eq_div_iff nz h).mpr (by ring)

/--
id: F2055
from: [I0294, F2030, F2043, F2047, E02391]
keywords: [quantized additive grid, low bit split, residual table dimensions, clipped tail]

Split the Q10 and clipped residual alphabets into public
rectangles, treating the incomplete clipped run separately. -/
theorem sizes :
    (4:ℕ)*2^20=2048*2048 ∧ 4686*128=585*1024+768 ∧
    (∀ t h r : ℤ, t*(192*2^20)+(h*2048+r)=t*(192*2^20)+h*2048+r) ∧
    (∀ t y u : ℤ, (8*t+y)*(1788*128)+u=t*(8*1788*128)+(y*(1788*128)+u)) := by
  refine ⟨by decide,by decide,?_,?_⟩ <;> intros <;> ring

end
end Akita.CauchyTerminal
