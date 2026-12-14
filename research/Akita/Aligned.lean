import Akita.SharedRows

/-! Align root subring packing with the intermediate values of
a row-first proof. No algebra is changed inside Akita. -/
namespace Akita.Aligned
open Finset WordFold
variable {A B J P U R : Type*} [Field A]
  [Fintype B] [Fintype J] [Fintype P] [Fintype U] [Fintype R]

def partialAt (f : B → J → P → U → A) (p : P → A) (u : U → A) (b : B) (j : J) :=
  ∑ i, p i * ∑ k, u k * f b j i k

omit [Fintype B] [Fintype J] in
/--
id: F0288
from: [I0103, F0252]
keywords: [multilinear opening, retained axes, axis exchange]

The two axes may be interchanged before retaining each of
the subring coordinates separately.
-/
theorem exchange (f : B → J → P → U → A) (p : P → A) (u : U → A) (b : B) (j : J) :
    partialAt f p u b j = ∑ k, u k * ∑ i, p i * f b j i k := by
  simp only [partialAt,mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F0289
from: [I0103, F0288]
keywords: [multilinear opening, retained axes, partial evaluation]

The remaining two axes give exactly the original multilinear
opening when the point is permuted with the data.
-/
theorem consume (f : B → J → P → U → A) (p : P → A) (u : U → A)
    (d : B → A) (h : J → A) :
    (∑ b, d b * ∑ j, h j * partialAt f p u b j) =
    ∑ b, ∑ i, ∑ j, ∑ k, d b * p i * h j * u k * f b j i k := by
  simp only [partialAt,mul_sum]
  refine sum_congr rfl fun b _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F0290
from: [I0103, F0252, F0289]
keywords: [multilinear opening, retained axes, embedding challenge]

High and low row weights have already been sampled in the
embedding proof. One column round is exactly the remaining axis.
-/
theorem first (w : P → R → Bool → A) (p : P → A) (r : R → A) (t : A) :
    let z := fun x => ∑ i, ∑ k, (p i * r k) * w i k x
    mix t (z false) (z true) =
    ∑ i, p i * ∑ k, r k * ((1-t)*w i k false + t*w i k true) := by
  simp only [mix,mul_sum,sum_mul,← sum_sub_distrib,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

omit [Fintype B] [Fintype J] in
/--
id: F0291
from: [I0103, F0243, F0288]
keywords: [multilinear opening, retained axes, affine translation]

H is evaluated with an affine shift. Unshift a retained
partial once, provided the axes are normalized.
-/
theorem translated (f : B → J → P → U → A) (p : P → A) (u : U → A) (b : B) (j : J)
    (hp : ∑ i, p i = 1) (hu : ∑ i, u i = 1) :
    partialAt (fun b j i k => f b j i k + 4) p u b j - 4 = partialAt f p u b j := by
  simp only [partialAt,mul_add,sum_add_distrib,← sum_mul,hu,hp,one_mul,add_sub_cancel_right]

/--
id: F0292
from: [I0103, F0255, F0289]
keywords: [multilinear opening, retained axes, scalar counterexample]

A final scalar without the retained axes is insufficient.
Two short tables agreeing at the current read can have different
responses to a future signed fold.
-/
theorem lost :
    mix (2:ℚ) 0 0 = mix 2 2 1 ∧ mix (2:ℚ) 0 0 ≠ mix 2 1 2 ∧
    (0:ℚ)-0 ≠ 2-1 := by norm_num [mix]

/--
id: F0293
from: [I0103, F0289, F0290]
keywords: [multilinear opening, retained axes, packed layout]

With one packed bit of the column, six retained bits and
one high block index per 128 columns, there are 8192 coordinates
per weight group. The final online group has different geometry.
-/
theorem sizes :
    (1024/64:ℕ)*128 = 2^11 ∧ (1024/64:ℕ)*256 = 2^12 ∧
    (256/64:ℕ)*2048 = 2^13 ∧
    (38*2^13 + 6*2^12 + 2^11:ℕ) = 337920 ∧
    (16*337920:ℕ) = 5406720 ∧ (45*2^24:ℕ) = 754974720 ∧
    (38*128*1024*16:ℕ) = 76*2^20 := by decide

end Akita.Aligned
