import Akita.DirectionSlack
import Akita.HeadFold

/-! I0620. Four affine readings of each direction reuse the live tail
of the head moment table. The rotations occupy the first 672 columns. -/
namespace Akita.SlackFold
open Finset
variable {F : Type*} [CommRing F]

/--
id: F4235
from: [I0620, F4231, E04433]
keywords: [independent row tests, affine shear, rank, shared time vector]

After contracting N and C in the original products, use the other
four coefficients on the slack digits. The last two tags can be masked
by the public predecessor and nonempty jump indicators.
-/
theorem combine (d a R L N C Q V W J z f g x y b c : F) :
    let u := x-d*y+(d-a)*b
    let K := x*L + y*(d*(R-L)-f-1) + b*((d-a)*(L+R)+g-f-1+z) + c*(z-1)
    x*N + 2*y*C + u*Q + (y+b)*V + (b+c)*W + c*J - K =
      x*(N+Q-L) + y*(2*C+V-d*(R-L+Q)+f+1) +
        b*(V+W-(d-a)*(L-Q+R)-g+f+1-z) + c*(W+J-z+1) := by
  dsimp
  ring

/--
id: F4236
from: [I0620, F4231, F4235]
keywords: [triangular system, direction, coefficient identities, exact energy]

Replacing N in the last two equations by the cap less Q leaves the
same simultaneous zero set. This identity also holds at a zero mask.
-/
theorem substitute (d a R L N C Q V W z f g b : F) (eq : N+Q-L=0) :
    2*C+V-d*(R-L+Q)+f+1 = 2*C+V-(d*(R-N)-f-1) ∧
    b*(V+W-(d-a)*(L-Q+R)-g+f+1-z) = b*(V+W-((d-a)*(N+R)+g-f-1+z)) := by
  constructor
  · linear_combination -d*eq
  · linear_combination b*(d-a)*eq

/--
id: F4237
from: [I0620, F4225, F4226, E04433]
keywords: [disjoint columns, 672 heads, time slice, short word address, shared product]

At any live time the two storage strips are disjoint, miss the
head channels, fit 1024 and each identify the original stage.
-/
theorem slots (s t : ℕ) (hs : s < 57) (ht : t < 57) :
    672 ≤ 672+s ∧ 672+s < 736 ∧ 736 ≤ 736+t ∧ 736+t < 1024 ∧
    672+s ≠ 736+t ∧ (672+s = 672+t ↔ s=t) ∧ (736+s = 736+t ↔ s=t) := by omega

def four (w : ℕ → F) (i : ℕ) :=
  w i + 65536*w (i+1) + 4294967296*w (i+2) + 17592186044416*w (i+3)

/--
id: F4238
from: [I0620, F4225, F4226, F4237]
keywords: [sparse transpose, high digit, shifted limb, jump column, moment terminal]

The first three left products read the first strip. The fourth uses
the same evaluation weight at the first strip but reads the second strip.
-/
theorem transpose (A B : ℕ → F) (u x y b c : F) :
    x*(A 0+u*A 1) + y*four A 2 + b*four A 6 + c*four B 0 =
      x*A 0 + (x*u)*A 1 +
      (y*A 2+(65536*y)*A 3+(4294967296*y)*A 4+(17592186044416*y)*A 5) +
      (b*A 6+(65536*b)*A 7+(4294967296*b)*A 8+(17592186044416*b)*A 9) +
      (c*B 0+(65536*c)*B 1+(4294967296*c)*B 2+(17592186044416*c)*B 3) := by
  norm_num [four]
  ring

/--
id: F4239
from: [I0620, F4235, F4238]
keywords: [known right terminal, stage weights, contraction, projected public constant]

The verifier contracts the four known right terminals without building
a full weight array. Time scaling is a common outer factor.
-/
theorem known (d a x y b c e f g h t r : F) :
    (t*r)*(e*(x-d*y+(d-a)*b)+f*(y+b)+g*(b+c)+h*c) =
      t*(r*e*x + r*(f-d*e)*y + r*(g+f+(d-a)*e)*b + r*(h+g)*c) := by
  ring

/--
id: F4240
from: [I0620, F4222, F4235, F4236]
keywords: [application charge, conditional soundness, disjoint equation labels, shifted matrix]

Append the affine differences to all other row differences before the
single common time projection. The fixed discrepancy is sampled earlier.
-/
theorem charge {K : Type} [Field K] [Fintype K] [DecidableEq K] {t n : ℕ}
    (old : Fin n → Fin t → K) (row : Fin (4*57) → Fin t → K) (delta : K)
    (bad : delta ≠ 0 ∨ (∃ i j, old i j ≠ 0) ∨ ∃ i j, row i j ≠ 0)
    (s : Finset (Suffix.V K t × Suffix.V K (n+4*57)))
    (hit : ∀ r ∈ s, delta+TwoOwners.matrix (Fin.append old row) r = 0) :
    Suffix.bound (Suffix.Q K) 2 s := HeadFold.charge old row delta bad s hit

end Akita.SlackFold
