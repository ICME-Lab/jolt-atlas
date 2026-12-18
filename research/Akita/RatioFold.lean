import Akita.CenteredRatio
import Akita.SwapFold

/-! I0693. Use short factors up to the cross matrices, then apply
the actual row weights. Keep the residual linked to the prefix. -/
namespace Akita.RatioFold
open Finset EnergyWindow PrefixTerminal
local notation "ev" => QuotientReads.bind
variable {I J S F : Type} [Field F]

/--
id: F4857
from: [I0518, I0529, I0658, I0693, F0810, F3481, F3558, E04891, E04893]
keywords: [time Gram, many factors, row coefficient, arbitrary prefix, diagonal]

Extend the square and first mixed term by any finite family of
further mixed terms. Evaluate each row weight after contraction.
-/
theorem family (s : Finset I) (t : Finset J) (h u : I → ℕ → F)
    (x : J → I → ℕ → F) (a b : ℕ → F) (v : J → ℕ → F) (rs : List F) (k : ℕ) :
    (∑ i ∈ s, ev rs (h i) k * (ev rs a k * ev rs (h i) k + ev rs b k * ev rs (u i) k +
      ∑ j ∈ t, ev rs (v j) k * ev rs (x j i) k)) =
    ev rs a k * collapse rs (cross s (fun _ => 1) h h) k k +
    ev rs b k * collapse rs (cross s (fun _ => 1) h u) k k +
      ∑ j ∈ t, ev rs (v j) k * collapse rs (cross s (fun _ => 1) h (x j)) k k := by
  rw [← moments s h u a b rs k]
  simp only [mul_add,sum_add_distrib,add_right_inj]
  simp only [mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [many,cross,mul_sum]
  exact sum_congr rfl fun i _ => by ring

/--
id: F4858
from: [I0529, I0657, I0691, I0693, F4503, F4833, E04887, E04891]
keywords: [short quadratic factors, virtual low, centered scale, weighted row equations]

At a Boolean position combine the low demand, the short moment
and the exact ratio relation. Their row constants are separate.
-/
theorem localFold (x h u l c B K p q a b r : F) (rep : x=c*h+B*u+l) :
    r*l+h*((a*K+b*(2*c*q-p))*h+(a+2*b*q*B)*u+2*b*q*l) =
      r*l+a*h*(K*h+u)+b*h*(2*q*x-p*h) := by
  have eq := SwapFold.fold x h c 0 (B*u) l l 1 r (2*c*q-p) (2*q)
    one_ne_zero (one_mul l).symm (by simpa using rep)
  simp only [div_one,sub_zero] at eq
  linear_combination b*eq

/--
id: F4859
from: [I0529, I0657, I0691, I0693, F3562, F4504, E04891, E04893]
keywords: [virtual low, chronological suffix, implicit input, varying center, terminal]

A low-word terminal can use the chronological prefix without
multiplying any two evaluations in place of an array product.
-/
theorem lowTerminal [Fintype S] [Fintype I] [Fintype J] [LinearOrder S]
    (p : I → F) (c : J → F) (e : I → J → F) (n h u l : S → I → J → F)
    (center B : S → I → F) (z : S → F)
    (ok : ∀ s i j, state e n s i j=center s i*h s i j+B s i*u s i j+l s i j) :
    ∑ s, z s*cell p c (l s) =
      (∑ s, z s)*cell p c e + ∑ t, suffix z t*cell p c (n t) -
        ∑ s, z s*cell p c (fun i j => center s i*h s i j+B s i*u s i j) := by
  refine SwapFold.terminal p c e n l (fun s i j => center s i*h s i j+B s i*u s i j) z ?_
  intro s i j
  rw [ok]
  ring

/--
id: F4860
from: [I0691, I0693, F4833, E04891]
keywords: [whole row, centered equation, short mixed inputs, additive constants]

The exact residual including both row constants uses only
the short moment, energy and low cross.
-/
theorem row [Fintype I] (x h u l : I → ℤ) (A c B K p q : ℤ)
    (rep : CoarseMoment.cells x h u l c B) :
    q*RatioDirection.num x h-p*CoarseMoment.D h A =
      2*q*B*CoarseMoment.moment h u K A+
      (q*(c-2*B*K)-(p-c*q))*(RatioDirection.norm h-A)+2*q*(∑ i, l i*h i)-2*(p-c*q)*A := by
  have eq := CoarseMoment.identity x h u l A c B K rep
  unfold CoarseMoment.D at eq ⊢
  linear_combination q*eq

end Akita.RatioFold
