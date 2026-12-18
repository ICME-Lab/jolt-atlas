import Akita.TraceForms

/-! I0728. Two independent range projections and the two components
of each phase pair can share all head-dependent factors. -/
namespace Akita.HeadForms

/--
id: F5493
from: [I0728, F4000]
keywords: [component pair, rotary, row sharing, addressing, head width]

The lane pair at offsets k and k+64 has one head, including after
grouping whole adjacent heads into wider bands.
-/
theorem component (b k n : ℕ) (hk : k < 64) :
    (128*b+k) / (128*n) = (128*b+k+64) / (128*n) ∧
    (128*b+k) % 64 = (128*b+k+64) % 64 := by
  exact ⟨TraceForms.coarsen (by omega) n, by omega⟩

variable {F : Type*} [CommRing F]

/--
id: F5494
from: [I0728]
keywords: [direction, normalization, prefix, sparse jump, independent channels]

Collect both word coefficients of one direction row with arbitrary
channels x, y, c and an arbitrary final contribution. The fourth
channel j encodes a sparse signed change at just this position.
-/
theorem direction (a b u x y z h m t c v j d l η δ α extra : F) :
    (a*x-z*(u*y)+h*(m*t*c)*v+(l*j)*(d-z)+η*(m*t*c)*(δ-z)+extra,
     b*x-(u*y)*α) =
    (a*x-(z*u)*y+(m*t*(h*v+η*(δ-z)))*c+(l*(d-z))*j+extra,
     b*x-(α*u)*y) := by
  simp only [Prod.mk.injEq]
  exact ⟨by ring, by ring⟩

/--
id: F5495
from: [I0728]
keywords: [rotation, auxiliary word, residual, overlay, head test, channel separation]

The auxiliary and rotated weights are linear forms in independent
slab channels. The input of the phase test shares their row factors.
Here inv is arbitrary, so this rearrangement introduces no division.
-/
theorem overlay (a b x y s d w z inv r tail : F) :
    ((1-s)*(a*x+b*y)+a*x*(z-d-w)*inv,
     r*y-d*(a*x)-z*(b*y)+tail, a*x+s*(b*y)) =
    ((a*((1-s)+(z-d-w)*inv))*x+(b*(1-s))*y,
     (r-z*b)*y-(d*a)*x+tail, a*x+(s*b)*y) := by
  simp only [Prod.mk.injEq]
  exact ⟨by ring, by ring, by ring⟩

/--
id: F5496
from: [I0728]
keywords: [rotary, transpose, phase pair, paired gain, diagonal energy]

The components use opposite signs on the cross term. Their gains,
channels and all remaining linear terms can differ independently.
-/
theorem paired (x y u v a b c s g h e f : F) :
    ((a*x+b*y)*(g*c)+(a*u+b*v)*(g*s)+e,
     (a*u+b*v)*(h*c)+(a*x+b*y)*(h*(-s))+f) =
    (let i := a*x+b*y
     let j := a*u+b*v
     (g*(c*i+s*j)+e, h*(c*j-s*i)+f)) := by
  simp only [Prod.mk.injEq]
  exact ⟨by ring, by ring⟩

end Akita.HeadForms
