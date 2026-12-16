import Akita.VirtualSwiGLU

/-! I0453. Keep an affine part of the expanded FFN in an ordinary
linear contraction. Only a smaller static gate set needs a lookup. -/
namespace Akita.AffineChannels
open Finset
variable {I J K L A : Type*} [Fintype I] [Fintype J] [Fintype K] [Fintype L] [Fintype A]
variable {F : Type*} [CommRing F]

def dot (x y : L → F) : F := ∑ l, x l*y l
def affine (x u g : L → F) (c b d : F) := c*dot x u+b*dot x g+d
def mix (p : A → F) (C : A → J → F) (j : J) := ∑ a, p a*C a j
def tap (w : I → F) (x : I → L → F) (l : L) := ∑ i, w i*x i l

/--
id: F3088
from: [I0453, F3023, E03188, E03198]
keywords: [affine, SwiGLU, hidden product, public coefficients, projection]

Any affine predictor of the original product can consume a single
time contraction of H. A constant offset uses the mass of active rows. -/
theorem linear (w : I → F) (x : I → L → F) (u g : L → F) (c b d : F) :
    (∑ i, w i * affine (x i) u g c b d) =
      affine (tap w x) u g c b (d*∑ i, w i) := by
  have e (v : L → F) : (∑ i, w i * dot (x i) v) = dot (tap w x) v := by
    simp only [dot,tap,mul_sum,sum_mul,mul_assoc]
    rw [sum_comm]
  simp only [affine,mul_add,sum_add_distrib]
  simp_rw [mul_left_comm (w _) c, mul_left_comm (w _) b]
  rw [← mul_sum,← mul_sum,e,e,← sum_mul,mul_comm _ d]

/--
id: F3089
from: [I0453, F3022, F3088, E03188, E03198]
keywords: [registered linear path, Down, activation replacement, delayed rounding]

After the active output projection there is no product indexed by
both a time row and a hidden unit in the affine contribution. -/
theorem total (w : I → F) (x : I → L → F) (u g : J → L → F) (c b d v : J → F) :
    (∑ i, w i * ∑ j, v j * affine (x i) (u j) (g j) (c j) (b j) (d j)) =
    ∑ j, v j * affine (tap w x) (u j) (g j) (c j) (b j) (d j*∑ i, w i) := by
  conv_lhs => simp only [mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  rw [← linear]
  simp only [mul_sum,mul_left_comm]

/--
id: F3090
from: [I0453, F3022, F3024, F3025, E03199]
keywords: [shared activation, hidden projection, weighted histogram, virtual SwiGLU]

A static linear combination of surviving nonlinear gates costs one
weighted occurrence per surviving gate. The extra unit is on that set. -/
theorem smaller (w : I → F) (u : I → J → F) (p : I → A → F)
    (C : A → J → F) (v : J → F) (r : F) :
    (∑ i, w i * ∑ j, mix (p i) C j*u i j*v j) + r*(∑ i, ∑ a, p i a) =
    ∑ i, ∑ a, (w i * (∑ j, C a j * u i j * v j)+r)*p i a := by
  rw [mul_sum,← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  simp only [mix,mul_sum,sum_mul,add_mul,sum_add_distrib]
  rw [sum_comm (f:=fun j a => w i*(p i a*C a j*u i j*v j))]
  apply congrArg₂ (· + ·) _ rfl
  exact sum_congr rfl fun a _ => sum_congr rfl fun j _ => by ring

/--
id: F3091
from: [I0453, F3023, F3090, E03199]
keywords: [matrix transpose, static sharing, weighted support, hidden endpoint]

At the weighted lookup terminal, map the short hidden direction
through the mixing matrix before the original Up contraction. -/
theorem read (x : I → L → F) (u : J → L → F) (w p : I → F) (v : J → F)
    (q : A → F) (C : A → J → F) (r : F) :
    (∑ i, ∑ a, p i*q a*(w i*(∑ j, C a j*dot (x i) (u j)*v j)+r)) =
      (∑ l, tap (fun i => p i*w i) x l * (∑ j, mix q C j*v j*u j l)) +
        r*(∑ i, p i)*(∑ a, q a) := by
  have e (i : I) :
      (∑ a, p i*q a*(w i*(∑ j, C a j*dot (x i) (u j)*v j)+r)) =
      (∑ j, p i*mix q C j*(w i*dot (x i) (u j)*v j+(0:F))) + r*p i*(∑ a, q a) := by
    simp only [mix,mul_add,add_zero,sum_add_distrib,mul_sum,sum_mul]
    congr 1
    · rw [sum_comm]
      exact sum_congr rfl fun j _ => sum_congr rfl fun a _ => by ring
    · exact sum_congr rfl fun a _ => by ring
  simp_rw [e]
  rw [sum_add_distrib]
  have h := VirtualSwiGLU.read x u w p v (mix q C) 0
  simp only [zero_mul,add_zero] at h
  simp only [add_zero,dot,tap,← sum_mul,← mul_sum]
  rw [h]

/--
id: F3092
from: [I0453, F3020, F3021, F3089, F3090, E03198, E03199]
keywords: [integer envelope, static bounds, affine approximation, signed gate]

A deterministic per-channel test including all coefficients suffices
for a common product bound, even for signed mixtures and offsets. -/
theorem box (u g c b d U G limit : ℤ) (p w : A → ℤ)
    (hu : |u| ≤ U) (hg : |g| ≤ G) (hp : ∀ a, |p a| ≤ 32768)
    (safe : |c| * U+|b| * G+|d|+U*(∑ a, |w a| * 32768) ≤ limit) :
    |c*u+b*g+d+u*(∑ a, p a*w a)| ≤ limit := by
  have sh : |∑ a, p a*w a| ≤ ∑ a, |w a| * 32768 := by
    apply (abs_sum_le_sum_abs _ _).trans
    apply sum_le_sum
    intro a _
    rw [abs_mul,mul_comm]
    exact mul_le_mul_of_nonneg_left (hp a) (abs_nonneg _)
  apply le_trans _ safe
  apply (abs_add_le ..).trans
  apply add_le_add
  · apply (abs_add_le ..).trans
    apply add_le_add _ le_rfl
    apply (abs_add_le ..).trans
    rw [abs_mul,abs_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left hu (abs_nonneg _))
      (mul_le_mul_of_nonneg_left hg (abs_nonneg _))
  · rw [abs_mul]
    exact mul_le_mul hu sh (abs_nonneg _) ((abs_nonneg _).trans hu)

/--
id: F3093
from: [I0453, E03188, E03198]
keywords: [weighted least squares, static gate, Up, calibration, rounding]

After fitting a real constant label the excess squared hidden
residual at any other label is exactly its weighted distance. -/
theorem regression (u f : I → ℝ) (c b : ℝ)
    (fit : (∑ i, (u i)^2*f i) = (∑ i, (u i)^2)*c) :
    (∑ i, (u i*(f i-b))^2) = (∑ i, (u i*(f i-c))^2) +
      (∑ i, (u i)^2)*(b-c)^2 := by
  have e : (∑ i, (u i)^2*(f i-c)) = 0 := by
    simp only [mul_sub,sum_sub_distrib,← sum_mul]
    exact sub_eq_zero.mpr fit
  calc
    _ = (∑ i, (u i*(f i-c))^2) + (∑ i, (u i)^2)*(b-c)^2 +
        (∑ i, (u i)^2*(f i-c))*(2*(c-b)) := by
      simp only [sum_mul,← sum_add_distrib]
      exact sum_congr rfl fun i _ => by ring
    _ = _ := by rw [e,zero_mul,add_zero]

/--
id: F3094
from: [I0453, F1114, F3093, E03188, E03198]
keywords: [Down column, calibration score, joint residual, Cauchy-Schwarz]

The sum of isolated output losses bounds the joint error up to
the number of replaced units. Correlations can change the ranking. -/
theorem score (e : I → J → ℝ) (d : J → K → ℝ) :
    (∑ i, ∑ k, (∑ j, e i j*d j k)^2) ≤
      (Fintype.card J:ℝ)*∑ j, (∑ i, (e i j)^2)*(∑ k, (d j k)^2) := by
  calc
    _ ≤ ∑ i, ∑ k, (Fintype.card J:ℝ)*(∑ j, (e i j)^2*(d j k)^2) := by
      refine sum_le_sum fun i _ => sum_le_sum fun k _ => ?_
      simpa [mul_pow] using sum_mul_sq_le_sq_mul_sq univ
        (fun _ : J => (1:ℝ)) (fun j => e i j*d j k)
    _ = _ := by
      simp only [← mul_sum]
      congr 1
      rw [sum_comm (f:=fun i k => ∑ j, (e i j)^2*(d j k)^2)]
      simp only [sum_mul,mul_sum]
      have inner (k : K) : (∑ i, ∑ j, (e i j)^2*(d j k)^2) =
          ∑ j, ∑ i, (e i j)^2*(d j k)^2 := sum_comm
      simp_rw [inner]
      rw [sum_comm]

end Akita.AffineChannels
