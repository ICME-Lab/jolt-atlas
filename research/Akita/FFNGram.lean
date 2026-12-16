import Akita.BilinearUnits

/-! I0457. Simultaneous bounds on a whole Down channel.
The model supplies the Gram data. No occurrence certificates are needed. -/
namespace Akita.FFNGram
open Finset AffineChannels
variable {I J T : Type*} [Fintype I] [Fintype J] [Fintype T]

def pair (x : I → ℤ) (z : T → ℤ) (p : I × T) := x p.1 * z p.2
def combo (a : J → ℤ) (u : J → I → ℤ) (i : I) := ∑ j, a j * u j i
def cost (d : J → ℤ) (u : J → I → ℤ) :=
  ∑ j, ∑ k, d j * d k * |dot (u j) (u k)|
def energy (d v : J → ℤ) := ∑ j, d j * (v j)^2

/--
id: F3119
from: [I0457, F0811, F2739, E03226]
keywords: [outer product, integer dot, squared Gram matrix, tensor lift]

Products of inner products remain a single dot, including when both
factors are the same. -/
theorem tensor (x y : I → ℤ) (u v : T → ℤ) :
    dot (pair x u) (pair y v) = dot x y * dot u v := by
  simp only [dot,pair,Fintype.sum_prod_type]
  rw [sum_mul]
  simp only [mul_sum]
  exact sum_congr rfl fun i _ => sum_congr rfl fun t _ => by ring

private theorem distribute (x : I → ℤ) (a : J → ℤ) (u : J → I → ℤ) :
    dot x (combo a u) = ∑ j, a j * dot x (u j) := by
  simp only [dot,combo,mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring

/--
id: F3120
from: [I0457, F0811, F0813, E03223, E03226]
keywords: [signed Gram bound, weighted columns, cancellation, squared length]

The squared length of a signed sum is bounded by the entrywise
absolute Gram form for all choices of signs. -/
theorem majorize (d a : J → ℤ) (u : J → I → ℤ)
    (ha : ∀ j, |a j| = d j) : dot (combo a u) (combo a u) ≤ cost d u := by
  rw [distribute]
  apply sum_le_sum
  intro j _
  have swap : dot (combo a u) (u j) = dot (u j) (combo a u) :=
    sum_congr rfl fun _ _ => mul_comm _ _
  rw [swap,distribute,mul_sum]
  apply sum_le_sum
  intro k _
  apply (le_abs_self _).trans
  rw [abs_mul,abs_mul,ha,ha,mul_assoc]

/--
id: F3121
from: [I0457, F1114, F3019, F3021, F3120, E03223, E03226]
keywords: [weighted absolute sum, Up projection, integer ball, capped SwiGLU]

Use one input radius for the whole weighted absolute sum of projections. -/
theorem absolute (x : I → ℤ) (u : J → I → ℤ) (d : J → ℤ)
    (hd : ∀ j, 0 ≤ d j) (R : ℤ) (row : dot x x ≤ R^2) :
    (∑ j, d j * |dot x (u j)|)^2 ≤ R^2 * cost d u := by
  let a := fun j => if dot x (u j) < 0 then -d j else d j
  have h (j : J) : |a j| = d j := by
    unfold a
    split <;> simp [abs_of_nonneg (hd j)]
  have e : (∑ j, d j * |dot x (u j)|) = dot x (combo a u) := by
    rw [distribute]
    apply sum_congr rfl
    intro j _
    unfold a
    split
    · rename_i lt
      rw [abs_of_neg lt]
      ring
    · rename_i lt
      rw [abs_of_nonneg (le_of_not_gt lt)]
  rw [e]
  have cs : dot x (combo a u) ^ 2 ≤ dot x x * dot (combo a u) (combo a u) := by
    simpa only [dot,pow_two] using sum_mul_sq_le_sq_mul_sq univ x (combo a u)
  exact cs.trans (mul_le_mul row (majorize d a u h)
    (sum_nonneg fun _ _ => mul_self_nonneg _) (sq_nonneg _))

/--
id: F3122
from: [I0457, F3119, F3121, E03223, E03225, E03226]
keywords: [weighted energy, Hadamard square, Frobenius norm, joint envelope]

The weighted square sum uses exactly the squared Gram entries of
the original model. No four-index tensor remains in the bound. -/
theorem squares (x : I → ℤ) (u : J → I → ℤ) (d : J → ℤ)
    (hd : ∀ j, 0 ≤ d j) (R : ℤ) (row : dot x x ≤ R^2) :
    (energy d (fun j => dot x (u j)))^2 ≤
      (R^2)^2 * ∑ j, ∑ k, d j*d k * dot (u j) (u k)^2 := by
  have h : dot (pair x x) (pair x x) ≤ (R^2)^2 := by
    rw [tensor,← pow_two]
    exact pow_le_pow_left₀ (sum_nonneg fun _ _ => mul_self_nonneg _) row _
  have e := absolute (pair x x) (fun j => pair (u j) (u j)) d hd (R^2) h
  simpa only [cost,energy,tensor,← pow_two,abs_pow,sq_abs] using e


/--
id: F3123
from: [I0457, F3122, E03225, E03235]
keywords: [weighted Cauchy, absolute product, simultaneous projections, integer energy]

Both terms of Cauchy use the same unsigned Down weights. -/
theorem product (d u g : J → ℤ) (hd : ∀ j, 0 ≤ d j) :
    (∑ j, d j * |u j| * |g j|)^2 ≤ energy d u * energy d g := by
  apply sum_sq_le_sum_mul_sum_of_sq_eq_mul
  · exact fun j _ => mul_nonneg (hd j) (sq_nonneg _)
  · exact fun j _ => mul_nonneg (hd j) (sq_nonneg _)
  · intro j _
    simp only [mul_pow,sq_abs]
    ring

/--
id: F3124
from: [I0457, E03224, E03225]
keywords: [SwiGLU, SiLU label, nearest grid, integer rescale, saturation]

This applies to the full table and to identity tails as long as
the label magnitude does not exceed its signed input magnitude. -/
theorem grid (g f : ℤ) (h : |f| ≤ |(g+32)/64|) : 64*|f| ≤ |g|+32 := by
  simp only [abs_eq_max_neg] at *
  omega

/--
id: F3125
from: [I0457, F3021, F3121, E03223]
keywords: [capped activation, absolute sum, Down channel, static bound]

Consume a single bound on the whole row in the capped case. -/
theorem capped (d u f : J → ℤ) (A : ℤ) (h : ∀ j, |f j| ≤ A) :
    |∑ j, d j * (f j * u j)| ≤ A * ∑ j, |d j| * |u j| := by
  apply (abs_sum_le_sum_abs _ _).trans
  rw [mul_sum]
  apply sum_le_sum
  intro j _
  simp only [abs_mul]
  calc
    _ = |f j| * (|d j| * |u j|) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (h j) (by positivity)

/--
id: F3126
from: [I0457, F3021, F3121, F3124, E03225, E03235]
keywords: [uncapped SwiGLU, Down envelope, exact floor, joint integer bound]

Choose any upper bound P on the absolute mixed sum at
registration. No intermediate rounding occurs in the sum. -/
theorem uncapped (d u g f : J → ℤ) (P : ℤ)
    (h : ∀ j, |f j| ≤ |(g j+32)/64|)
    (p : (∑ j, |d j| * |u j| * |g j|) ≤ P) :
    64 * |∑ j, d j * (f j * u j)| ≤ P + 32 * ∑ j, |d j| * |u j| := by
  apply (mul_le_mul_of_nonneg_left (abs_sum_le_sum_abs _ _) (by norm_num : (0:ℤ) ≤ 64)).trans
  apply le_trans _ (add_le_add_left p _)
  rw [mul_sum,mul_sum,← sum_add_distrib]
  apply sum_le_sum
  intro j _
  simp only [abs_mul]
  have hh := mul_le_mul_of_nonneg_left (grid (g j) (f j) (h j))
    (mul_nonneg (abs_nonneg (d j)) (abs_nonneg (u j)))
  linarith only [hh]

/--
id: F3127
from: [I0457, I0456, F3125, F3126, E03223]
keywords: [mixture of experts, integer coefficients, weighted output, joint bound]

Use total mass instead of the number of selected experts times
an individual maximum coefficient. Include a separate branch. -/
theorem routed (m y : T → ℤ) (s C M : ℤ)
    (hm : ∀ t, 0 ≤ m t) (sum : ∑ t, m t = M) (hy : ∀ t, |y t| ≤ C) :
    |s + ∑ t, m t*y t| ≤ |s| + M*C := by
  apply (abs_add_le _ _).trans
  gcongr
  apply (abs_sum_le_sum_abs _ _).trans
  rw [← sum, sum_mul]
  apply sum_le_sum
  intro t _
  rw [abs_mul,abs_of_nonneg (hm t)]
  exact mul_le_mul_of_nonneg_left (hy t) (hm t)

def cross (u g : I → ℤ) (p : I × I) := pair u g p + pair g u p

private theorem dotSum (x y z : I → ℤ) :
    dot x (fun i => y i+z i) = dot x y+dot x z := by
  simp only [dot,mul_add,sum_add_distrib]

private theorem sumDot (x y z : I → ℤ) :
    dot (fun i => x i+y i) z = dot x z+dot y z := by
  simp only [dot,add_mul,sum_add_distrib]

/--
id: F3128
from: [I0457, F3119, F3121, F3122, E03236]
keywords: [product Gram, absolute products, weighted projections, joint bound]

A tensor of unequal projections gives the mixed Gram kernel. -/
theorem mixed (x : I → ℤ) (u g : J → I → ℤ) (d : J → ℤ)
    (hd : ∀ j, 0 ≤ d j) (R : ℤ) (row : dot x x ≤ R^2) :
    (∑ j, d j*|dot x (u j) * dot x (g j)|)^2 ≤
      (R^2)^2 * ∑ j, ∑ k, d j*d k * |dot (u j) (u k)*dot (g j) (g k)| := by
  have h : dot (pair x x) (pair x x) ≤ (R^2)^2 := by
    rw [tensor,← pow_two]
    exact pow_le_pow_left₀ (sum_nonneg fun _ _ => mul_self_nonneg _) row _
  simpa only [cost,tensor] using
    absolute (pair x x) (fun j => pair (u j) (g j)) d hd (R^2) h

private theorem same (x u g : I → ℤ) :
    dot (pair x x) (cross u g) = 2 * (dot x u * dot x g) := by
  unfold cross
  rw [dotSum,tensor,tensor]
  ring

/--
id: F3129
from: [I0457, F3119, F3128, E03236]
keywords: [symmetric tensor, mixed Gram, Up and Gate, bilinear form]

An integer symmetrization contracts with a symmetric tensor
twice as strongly and discards the antisymmetric component. -/
theorem kernel (u g a b : I → ℤ) :
    dot (cross u g) (cross a b) =
    2 * (dot u a * dot g b + dot u b * dot g a) := by
  unfold cross
  rw [sumDot,dotSum,dotSum,tensor,tensor,tensor,tensor]
  ring

/--
id: F3130
from: [I0457, F3119, F3121, F3128, F3129, E03236]
keywords: [symmetric Gram, integer tensor, common feature, projected products]

The unscaled absolute mixed sum squared is bounded by half
the quadratic form times the fourth power of the radius. -/
theorem symmetric (x : I → ℤ) (u g : J → I → ℤ) (d : J → ℤ)
    (hd : ∀ j, 0 ≤ d j) (R : ℤ) (row : dot x x ≤ R^2) :
    2*(∑ j, d j*|dot x (u j)*dot x (g j)|)^2 ≤
    (R^2)^2 * ∑ j, ∑ k, d j*d k *
      |dot (u j) (u k)*dot (g j) (g k)+dot (u j) (g k)*dot (g j) (u k)| := by
  have h : dot (pair x x) (pair x x) ≤ (R^2)^2 := by
    rw [tensor,← pow_two]
    exact pow_le_pow_left₀ (sum_nonneg fun _ _ => mul_self_nonneg _) row _
  have abs2 (a : ℤ) : |2*a| = 2*|a| := by rw [abs_mul,abs_of_pos (by norm_num : (0:ℤ)<2)]
  have shift (a b : ℤ) : a*(2*b)=2*(a*b) := by ring
  have e := absolute (pair x x) (fun j => cross (u j) (g j)) d hd (R^2) h
  simp only [cost,same,kernel,abs2,shift,← mul_sum] at e
  linarith only [e]

/--
id: F3131
from: [I0457, F3021, F3121, F3122, F3123, F3124, F3126, E03225, E03235]
keywords: [SwiGLU energy, Down envelope, exact floor, joint integer bound]

Choose P at registration with the product of the energy bounds
strictly below (P+1)². No intermediate rounding occurs in the sum. -/
theorem byEnergy (d u g f : J → ℤ) (P : ℤ)
    (h : ∀ j, |f j| ≤ |(g j+32)/64|) (hp : 0 ≤ P)
    (bound : energy (fun j => |d j|) u * energy (fun j => |d j|) g < (P+1)^2) :
    64 * |∑ j, d j * (f j * u j)| ≤ P + 32 * ∑ j, |d j| * |u j| := by
  have cs := (product (fun j => |d j|) u g (fun _ => abs_nonneg _)).trans_lt bound
  have p : (∑ j, |d j| * |u j| * |g j|) ≤ P := by
    by_contra! ne
    exact cs.not_ge (pow_le_pow_left₀ (by omega : 0 ≤ P+1) (by omega) 2)
  exact uncapped d u g f P h p

end Akita.FFNGram
