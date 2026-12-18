import Akita.PowerTags
import Akita.WeightProjection

/-! I0761. Certify the same-tile diagonal with complementary monomials.
A literal off-diagonal pair need not be rejected individually. -/
namespace Akita.TileTags
open MvPolynomial Finset PowerTags
noncomputable section
variable {T J F : Type*} [Field F] {n : ℕ}
variable (m : Fin n → ℕ) (a : T → Fin n → ℕ)

def code (g h : T) (i : Fin n) := a g i + (m i - a h i)
def value (r : Fin n → F) (w : Fin n → ℕ) := ∏ i, r i ^ w i

/--
id: F5642
from: [I0761, F5251, E05376]
keywords: [complementary monomial, diagonal support, distinct tile tags]

A pair produces the central exponent if and only if the two
tiles agree. No condition on the characteristic is needed.
-/
theorem center (small : ∀ g i, a g i ≤ m i) (inj : Function.Injective a) (g h : T) :
    code m a g h = m ↔ g = h := by
  constructor
  · intro eq
    apply inj
    funext i
    have e := congrFun eq i
    unfold code at e
    have := small h i
    omega
  · rintro rfl
    funext i
    exact Nat.add_sub_of_le (small g i)

variable (s : Finset J) (g h : J → T) (v : J → F) (t : F)

def residual :=
  (∑ j ∈ s, C (v j) * tag F (code m a (g j) (h j))) - C t * tag F m

def check (r : Fin n → F) :=
  (∑ j ∈ s, v j * value r (a (g j)) * value r (fun i => m i - a (h j) i))
    - t * value r m

/--
id: F5643
from: [I0761, F5251, F5642]
keywords: [multivariate coefficient, tile equality, repeated keys, residual]

The middle coefficient sees precisely the matching tiles,
with signs and repeated pairs intact.
-/
theorem diagonal [DecidableEq T] (small : ∀ k i, a k i ≤ m i)
    (inj : Function.Injective a) :
    coeff (Finsupp.equivFunOnFinite.symm m) (residual m a s g h v t) =
      (∑ j ∈ s, if g j = h j then v j else 0) - t := by
  classical
  simp only [residual,coeff_sub,coeff_sum,coeff_C_mul,power,
    coeff_monomial,Equiv.apply_eq_iff_eq]
  simp [center m a small inj,mul_ite]

/--
id: F5644
from: [I0761, F5642]
keywords: [two dictionary factors, product weights, opposite powers]

The residual evaluates by scaling the two tables separately.
Zero coordinates require no special convention.
-/
theorem evaluate (r : Fin n → F) :
    eval r (residual m a s g h v t) = check m a s g h v t r := by
  simp only [residual,check,tag,value,map_sub,map_mul,map_sum,map_prod,
    map_pow,eval_X,eval_C,code,pow_add,prod_mul_distrib,mul_assoc]

/--
id: F5645
from: [I0761, F5642, F5644]
keywords: [honest support, same tile, no division, completeness]

An honest list with only matching nonzero terms passes at every point.
-/
theorem honest (small : ∀ k i, a k i ≤ m i) (inj : Function.Injective a)
    (same : ∀ j ∈ s, v j ≠ 0 → g j = h j) (r : Fin n → F) :
    check m a s g h v (∑ j ∈ s, v j) r = 0 := by
  rw [← evaluate,residual,map_sum,sum_mul]
  suffices (∑ j ∈ s, C (v j) * tag F (code m a (g j) (h j))) =
      ∑ j ∈ s, C (v j) * tag F m by rw [this,sub_self,map_zero]
  refine sum_congr rfl fun j hj => ?_
  by_cases z : v j = 0
  · simp [z]
  rw [(center m a small inj _ _).mpr (same j hj z)]

/--
id: F5646
from: [I0761, F5252, E05376]
keywords: [total degree, constant weight, binary mask, code spread]

The degree costs only the mass of the center and the spread of
the two code weights, even when every address is a witness.
-/
theorem degree (small : ∀ k i, a k i ≤ m i) (d : ℕ)
    (spread : ∀ k l, (∑ i, a k i) ≤ (∑ i, a l i) + d) :
    (residual m a s g h v t).totalDegree ≤ (∑ i, m i) + d := by
  have scalar (w : Fin n → ℕ) (x : F) :
      (C x * tag F w).totalDegree ≤ ∑ i, w i :=
    (totalDegree_mul _ _).trans (by simp [PowerTags.degree])
  refine (totalDegree_sub _ _).trans (max_le
    (totalDegree_finsetSum_le fun j _ => (scalar _ _).trans ?_)
    ((scalar _ _).trans (Nat.le_add_right _ _)))
  have eq : (∑ i, a (h j) i) + (∑ i, (m i - a (h j) i)) = ∑ i, m i := by
    rw [← sum_add_distrib]
    exact sum_congr rfl fun i _ => Nat.add_sub_of_le (small _ _)
  simp only [code,sum_add_distrib]
  have := spread (g j) (h j)
  omega

/--
id: F5647
from: [I0761, F5266, F5643, F5644, F5646]
keywords: [Schwartz-Zippel, tile projection, untrusted record, fixed discrepancy]

Given fixed contributions and a wrong diagonal total, a uniform
product-grid test pays the center mass plus the weight spread.
Interpret the fraction on nonempty grids.
-/
theorem risk [DecidableEq F] [DecidableEq T] (small : ∀ k i, a k i ≤ m i)
    (inj : Function.Injective a) (d : ℕ)
    (spread : ∀ k l, (∑ i, a k i) ≤ (∑ i, a l i) + d)
    (bad : (∑ j ∈ s, if g j = h j then v j else 0) ≠ t) (S : Finset F) :
    #{r ∈ Fintype.piFinset (fun _ : Fin n => S) | check m a s g h v t r = 0} /
      (#S^n : ℚ≥0) ≤ (((∑ i, m i)+d : ℕ) : ℚ≥0) / #S := by
  have ne : residual m a s g h v t ≠ 0 := by
    intro z
    have eq := diagonal m a s g h v t small inj
    rw [z,coeff_zero] at eq
    exact bad (sub_eq_zero.mp eq.symm)
  have bound := schwartz_zippel_totalDegree ne S
  simp only [evaluate] at bound
  exact bound.trans (div_le_div_of_nonneg_right
    (Nat.cast_le.mpr (degree m a s g h v t small d spread)) (by positivity))

end
end Akita.TileTags
