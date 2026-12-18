import Akita.TwoRotary
import Akita.ProjectedFractions

/-! I0726. Overlay the causal and seven scalar products on the energy
planes, including the vacancies along the key axis. -/
namespace Akita.RotaryMixed
open Finset Suffix
variable {F I : Type*} [Field F]

/--
id: F5489
from: [I0726, F2005, F4496]
keywords: [query contraction, energy coefficient, overlay, nuisance product]

Only the middle total is needed by the earlier check. Either endpoint
of the secondary product may be zero on unused coordinates.
-/
theorem middle (s : Finset I) (y p q a : I → F) (z : F) :
    (∑ i ∈ s, (y i+z*p i)*(q i+z*(a i*y i))) =
    (∑ i ∈ s, y i*q i)+z*(∑ i ∈ s, (p i*q i+a i*y i^2))+
    z^2*∑ i ∈ s, p i*(a i*y i) := by
  have e := ProjectedFractions.combine s (fun _ => 1) y q p (fun i => a i*y i) z
  simp only [one_mul] at e
  rw [e]
  have w : (∑ i ∈ s, (y i*(a i*y i)+q i*p i)) = ∑ i ∈ s, (p i*q i+a i*y i^2) :=
    sum_congr rfl fun i _ => by ring
  rw [w]

/--
id: F5490
from: [I0726, F5489, F2006]
keywords: [mixed coefficient, conditional risk, adaptive nuisance, scalar projection]

Fix all three reports before the projection. Even if both outer
coefficients are arbitrary, an incorrect middle coefficient passes at
most twice. This is conditional on correct sumcheck endpoints.
-/
theorem risk [Fintype F] [DecidableEq F] (s : Finset I) (y p q a : I → F)
    (b c d : F) (bad : c ≠ ∑ i ∈ s, (p i*q i+a i*y i^2))
    (u : Finset F) (accept : ∀ z ∈ u,
      b+z*c+z^2*d = ∑ i ∈ s, (y i+z*p i)*(q i+z*(a i*y i))) :
    bound (Q F) 2 u := by
  refine ProjectedFractions.project
    (b-∑ i ∈ s, y i*q i,c-∑ i ∈ s, (p i*q i+a i*y i^2),d-∑ i ∈ s, p i*(a i*y i))
    (Or.inr (sub_ne_zero.mpr bad)) u ?_
  intro z hz
  have h := accept z hz
  rw [middle] at h
  simp only [ProjectedFractions.form]
  linear_combination h

/--
id: F5491
from: [I0726, F4495, F4496, F4219]
keywords: [two range terminals, independent lanes, hidden rotation, factor transpose]

Use unrelated lane weights u for the low word and v for the upper
word. Include the linear terms exactly once. The four right endpoint
weights g, h, i and l can be selected independently of every lane.
-/
theorem lanes (j k u v x a o g h i l : F) (radix : 65536*k=1) :
    u*(x-j)+(v+65536*k*u)*a +
    g*(u*(j+65536-65536*k*a)+v*(x-a)) +
    h*(u*(j-o-k*a)) + i*(-u*k*a) + l*(u*(k*a-1)+v*(j-o)) =
    (u+g*v)*x + ((1-g)*(u+v)+k*u*(l-h-i))*a - (h*u+l*v)*o +
    u*(-j+g*(j+65536)+h*j-l)+l*v*j := by
  linear_combination (1-g)*u*a*radix

/--
id: F5492
from: [I0726, F4496, F4220, F5491]
keywords: [head moments, transpose, hidden row, direct case, fixed coefficient]

The seven scalar left tags and seven right tags return to the
physical words with all constants present, before the lane contraction.
-/
theorem row (H q s b r z A V f g i l t₀ t₁ t₂ t₃ t₄ t₅ t₆ : F)
    (a₀ a₁ a₂ a₃ a₄ a₅ a₆ e₀ e₁ e₂ e₃ e₄ e₅ e₆ : F) :
    let d := 64*H+r
    let c := 2*b+1-s
    let m := a₄-e₁*t₆
    a₀*H + e₀*(t₀*H) + a₁*(q+1) + e₁*(t₁*V-t₆*c+t₃*s) +
      a₂*s + e₂*(f+t₂*(s-1)-t₃+t₄*b-64*t₅*H+65536*t₆) +
      a₃*d + e₃*(g+t₆) + a₄*c + e₄*(i+t₆) +
      a₅*z + e₅*(l+t₅-t₆) + a₆*(A-4295) + e₆*(4*t₀) =
      (a₀+e₀*t₀-64*e₂*t₅+64*a₃)*H + a₆*A + a₁*q + e₁*t₁*V +
      (a₂+e₁*t₃+e₂*t₂-m)*s + a₃*r + a₅*z + (2*m+e₂*t₄)*b +
      e₂*f+e₃*g+e₄*i+e₅*l +
      a₁+m-4295*a₆+e₂*(65536*t₆-t₂-t₃)+(e₃+e₄)*t₆+e₅*(t₅-t₆)+4*e₆*t₀ := by
  dsimp only
  ring

end Akita.RotaryMixed
