import Akita.SwapFold

/-! I0724. One product for both direction moments, the virtual range
and the sparse change of representative at the previous denominator. -/
namespace Akita.PrefixProduct

open Finset PrefixTerminal
variable {F I J S : Type} [Field F]

/--
id: F5482
from: [I0724, F4503, E05204]
keywords: [virtual digit, shared energy challenge, cross, predecessor, single product]

The sparse predecessor correction does not need a second product.
Only the public scale of the virtual digit has to be a unit.
-/
theorem one (X H d a q A V β w b z g j : F)
    (nz : β ≠ 0) (input : X=d*H-q+A+β*V) :
    (X+(z-d)*H)*(w/β+b*H+2*g*j)+w/β*(q-A-z*H)+g*(2*j*(d-a-z)*H-a*j^2) =
      w*V+b*(H*(X-d*H)+z*H^2)+g*(2*j*(X-a*H)-a*j^2) := by
  have e := SwapFold.fold X H d q A (β*V) V β w (b*z) b nz rfl input
  rw [input] at e ⊢
  linear_combination e

/--
id: F5483
from: [I0724, F5482]
keywords: [row sum, direction norm, sparse predecessor, weighted improvement]

A common z separates the signed cross and the energy after the
virtual reads are fixed. Each jump can have its own public value.
-/
theorem row (s : Finset I) (X H A V w j : I → F) (d a q β b z g : F)
    (nz : β ≠ 0) (input : ∀ i ∈ s, X i=d*H i-q+A i+β*V i) :
    (∑ i ∈ s, ((X i+(z-d)*H i)*(w i/β+b*H i+2*g*j i)+
      w i/β*(q-A i-z*H i)+g*(2*j i*(d-a-z)*H i-a*(j i)^2))) =
    (∑ i ∈ s, w i*V i) + b*((∑ i ∈ s, H i*(X i-d*H i))+z*(∑ i ∈ s, (H i)^2)) +
      g*(∑ i ∈ s, (2*j i*(X i-a*H i)-a*(j i)^2)) := by
  simp only [mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun i hi => one _ _ _ _ _ _ _ _ _ _ _ _ _ nz (input i hi)

/--
id: F5484
from: [I0724, F5483]
keywords: [linear polynomial, independent mixture, fixed discrepancies, energy and cross]

A nonzero pair of projected discrepancies can pass at most one
mixing value. Both discrepancies must be fixed before that draw.
-/
theorem separate (h x u v : F) (diff : h ≠ 0 ∨ x ≠ 0)
    (first : x+u*h=0) (second : x+v*h=0) : u=v := by
  have e : (u-v)*h=0 := by linear_combination first-second
  rcases mul_eq_zero.mp e with e|e
  · exact sub_eq_zero.mp e
  · simp [e] at first
    simp [first,e] at diff

/--
id: F5485
from: [I0724, F4504, F5482]
keywords: [chronological prefix, suffix transpose, stage weight, common energy shift]

After the product reduction the first factor contains exactly one
read of the shared prefix. The affine term uses the original d array.
-/
theorem terminal [Fintype I] [Fintype J] [Fintype S] [LinearOrder S]
    (p : I → F) (c : J → F) (e : I → J → F) (n h : S → I → J → F)
    (d : S → I → F) (z : F) (w : S → F) :
    ∑ s, w s*cell p c (fun i j => state e n s i j+(z-d s i)*h s i j) =
      (∑ s, w s)*cell p c e + ∑ l, suffix w l*cell p c (n l) -
        ∑ s, w s*cell p c (fun i j => (d s i-z)*h s i j) := by
  refine SwapFold.terminal p c e n _ _ w ?_
  intros
  dsimp
  ring

end Akita.PrefixProduct
