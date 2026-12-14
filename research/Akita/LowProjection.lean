import Akita.PairedLimbs
import Akita.WordFold

/-! Fubini and linearity for the numerical part of the low-limb tables. -/
namespace Akita.LowProjection
open Finset

variable {F I K : Type*} [Field F]

def mix (r x y : F) := x + r*(y-x)
def project (s : Finset I) (l d : I → F) := ∑ i ∈ s, l i*d i

/--
id: F0406
from: [I0117, F0399]
keywords: [numerical projection, column fold, affine commutation]

Projecting along planes commutes with every affine column fold.
-/
theorem commute (s : Finset I) (l x y : I → F) (r : F) :
    project s l (fun i => mix r (x i) (y i)) = mix r (project s l x) (project s l y) := by
  unfold project mix
  rw [← sum_sub_distrib, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F0407
from: [I0117, F0406]
keywords: [numerical projection, column fold, weighted contraction]

Exchanging the initial weighted contraction preserves the numerical contribution.
-/
theorem cross (s : Finset I) (t : Finset K) (l a : I → F) (b : K → F) (d : I → K → F) :
    ∑ i ∈ s, (l i * (∑ k ∈ t, b k * d i k) + a i) =
      (∑ k ∈ t, b k * project s l (fun i => d i k)) + ∑ i ∈ s, a i := by
  simp only [project, mul_sum, sum_add_distrib]
  rw [sum_comm (s:=s) (t:=t)]
  refine congrArg (· + ∑ i ∈ s, a i) ?_
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F0408
from: [I0117]
keywords: [numerical projection, column fold, zero padding]

A zero plane stays zero through every column challenge.
-/
theorem padding (q x y r : F) (h : q=0 ∨ x=0 ∧ y=0) :
    q=0 ∨ mix r x y=0 := by
  rcases h with h|⟨hx,hy⟩
  · exact Or.inl h
  · right
    simp [mix,hx,hy]

/--
id: F0409
from: [I0117, F0406, F0408]
keywords: [numerical projection, column fold, quadratic form]

The quadratic form reduces to one scalar product when quadratic rows are zero and offsets are absent.
-/
theorem numeric (s : Finset I) (l q x y : I → F) (a b t : F)
    (pad : ∀ i ∈ s, q i = 0 ∨ x i=0 ∧ y i=0) :
    ∑ i ∈ s, mix t (x i) (y i) *
      (mix t a b * l i + q i * mix t (x i) (y i)) =
      mix t (project s l x) (project s l y) * mix t a b := by
  rw [← commute, project, sum_mul]
  apply sum_congr rfl
  intro i hi
  rcases padding _ _ _ t (pad i hi) with h|h <;> rw [h] <;> ring

/--
id: F0410
from: [I0117, F0409, F0202]
keywords: [numerical projection, column fold, bilinear statistics]

Three bilinear statistics suffice for all requested samples.
-/
theorem samples (x y a b t : F) :
    mix t x y * mix t a b =
    x*a + (y*b-x*a)*t + (y-x)*(b-a)*t*(t-1) := by
  have q := WordFold.quadratic t x y a b
  unfold WordFold.mix at q
  unfold mix
  linear_combination q

/--
id: F0411
from: [I0117, F0407]
keywords: [numerical projection, column fold, four-symbol prefix]

Recover each coefficient of the four-symbol prefix matrix from the projected columns.
-/
theorem four (s : Finset I) (t : Finset K) (l : I → F)
    (d : I → K → Fin 4 → F) (h : K → F) (v : Fin 4 → F) (a b : Fin 4) :
    ∑ i ∈ s, ((∑ k ∈ t, h k * d i k a) * l i * v b) =
    (∑ k ∈ t, h k * project s l (fun i => d i k a)) * v b := by
  rw [← sum_mul]
  have f := cross s t l (fun _ => 0) h (fun i k => d i k a)
  simp only [add_zero, sum_const_zero] at f
  rw [← f]
  exact congrArg (· * v b) (sum_congr rfl fun _ _ => mul_comm _ _)

/--
id: F0412
from: [I0117, F0409, F0202]
keywords: [numerical projection, column fold, sparse winner]

An independently selected winner term is still required.
-/
theorem sparse (a b t c x y : F) :
    mix t x y * (mix t a b + c) =
      mix t x y * mix t a b + c * mix t x y := by ring

/--
id: F0413
from: [I0115, I0117]
keywords: [numerical projection, column fold, binary interpolation]

A binary constraint vanishes at both legal ends but need not vanish at an intermediate point.
-/
theorem oldTop :
    let x := mix (1/2:ℚ) (-1) 0
    (-1:ℚ) * (-1+1)=0 ∧ (0:ℚ)*(0+1)=0 ∧ x*(x+1) ≠ 0 := by norm_num [mix]

/--
id: F0414
from: [I0117, F0408]
keywords: [numerical projection, column fold, plane mixing]

Mixing a live plane with a zero padding plane invalidates the column-only shortcut.
-/
theorem rowMix :
    let d := mix (1/2:ℚ) 1 0
    let q := mix (1/2:ℚ) 0 1
    (0:ℚ)*1^2=0 ∧ (1:ℚ)*0^2=0 ∧ q * d^2 ≠ 0 := by norm_num [mix]

/--
id: F0415
from: [I0117, F0403]
keywords: [numerical projection, column fold, round cost]

Numerical pair counts for the third through tenth rounds and extra space for three projections.
-/
theorem counts :
    (∑ j ∈ range 8, 2^(7-j) : ℕ) = 255 ∧
    (∑ j ∈ range 8, 16384 * 2^(7-j) : ℕ) = 4177920 ∧
    (3 * (4177920-255):ℕ) = 12532995 ∧ (3*1024*16:ℕ) = 49152 := by decide

end Akita.LowProjection
