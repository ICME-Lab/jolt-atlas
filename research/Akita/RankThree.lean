import Akita.BiasedAdd
import Mathlib.Data.ZMod.Basic

/-! I0766. Rank three with two unsigned pair reductions. Keep the
original basis at every serialized boundary. -/
namespace Akita.RankThree
open RoundTie
variable {F : Type*} [CommRing F]

def old (x y : F × F) : F × F :=
  (x.1*y.1+2*x.2*y.2, x.1*y.2+x.2*y.1)

def inside (x y : F × F) : F × F :=
  (x.1*y.1+x.2*y.2, x.1*y.2+x.2*y.1-x.2*y.2)

def encode (b : F) (x : F × F) : F × F :=
  (x.1+b*x.2, 2*(b*x.2))

def decode (h d : F) (x : F × F) : F × F :=
  (x.1-h*x.2,d*x.2)

/--
id: F5688
from: [I0766, F5509, E05411]
keywords: [quadratic extension, three products, two reductions, original coordinates]

In the original basis both outputs are sums of two products with
one shared wide term. No signed three-product accumulator is needed.
-/
theorem direct (a b c d : F) :
    let r := b-a
    let w := a*(c+d)
    old (a,b) (c,d) = (w+(b+r)*d,w+r*c) := by
  simp only [old,Prod.mk.injEq]
  constructor <;> ring

/--
id: F5689
from: [I0766, F5509, E05411]
keywords: [quadratic extension, three products, shared wide word, internal coordinates]

Only two input differences are needed for v²=1−v. All four
operands still use ordinary canonical field representatives.
-/
theorem three (a b c d : F) :
    let w := a*c
    inside (a,b) (c,d) = (w+b*d,w+(a-b)*(d-c)) := by
  simp only [inside,Prod.mk.injEq]
  exact ⟨trivial,by ring⟩

/--
id: F5690
from: [I0766, F0049, E05411]
keywords: [basis constants, field conversion, inverse, modular half]

The exact constants for the deployed modulus. No choice of a
square root or an inverse remains at proof generation time.
-/
theorem constants :
    let h : ZMod P := 9223372036854775779
    let b : ZMod P := 17856189548685137308
    let d : ZMod P := 3873492862146870078
    let t : ZMod P := 7746985724293740156
    2*h=1 ∧ 5*b^2=2 ∧ 2*b*d=1 ∧ 2*d=t ∧ 2*t^2=5 ∧
      2*b=17265635023660723059 := by decide

/--
id: F5691
from: [I0766, F5690]
keywords: [wire coordinates, basis change, round trip, canonical challenges]

The two maps are inverse on arbitrary field values, including
either zero component.
-/
theorem recover (b h d : F) (hh : 2*h=1) (hd : 2*b*d=1) (x : F × F) :
    decode h d (encode b x) = x ∧ encode b (decode h d x) = x := by
  obtain ⟨a,c⟩ := x
  simp only [encode,decode,Prod.mk.injEq]
  refine ⟨⟨?_,?_⟩,?_,?_⟩
  · linear_combination -(b*c)*hh
  · linear_combination c*hd
  · linear_combination h*c*hd - b*d*c*hh
  · linear_combination c*hd

/--
id: F5692
from: [I0766, F5689, F5690]
keywords: [basis multiplication, extension arithmetic, internal representation]

The entry map transports the original multiplication to the
internal one. All constants can be applied at the boundary.
-/
theorem product (b : F) (hb : 5*b^2=2) (x y : F × F) :
    inside (encode b x) (encode b y) = encode b (old x y) := by
  apply Prod.ext
  · simp only [inside,encode,old]
    linear_combination x.2*y.2*hb
  · simp only [inside,encode,old]
    ring

/--
id: F5693
from: [I0766, F5692]
keywords: [base scalar, coordinate sum, linear form, internal marker]

Additions, scalar weighting and the distinguished key marker all
have directly computable images in the same basis.
-/
theorem linear (b k : F) (x y : F × F) :
    encode b (x+y) = encode b x + encode b y ∧
    encode b (k*x.1,k*x.2) = (k*(encode b x).1,k*(encode b x).2) ∧
    encode b (k,0) = (k,0) ∧ encode b (0,1) = (b,2*b) := by
  simp only [encode,Prod.fst_add,Prod.snd_add,Prod.mk_add_mk,Prod.mk.injEq]
  repeat' first | constructor | ring

/--
id: F5694
from: [I0766, F5692]
keywords: [conjugate, norm, inverse, quadratic extension]

The norm can be computed in the new basis without converting
a pole or an internal reciprocal to a wire value.
-/
theorem norm (b : F) (hb : 5*b^2=2) (x : F × F) :
    let z := encode b x
    (z.1-z.2,-z.2) = encode b (x.1,-x.2) ∧
    z.1*(z.1-z.2)-z.2^2 = x.1^2-2*x.2^2 ∧
    inside z (z.1-z.2,-z.2) = (x.1^2-2*x.2^2,0) := by
  simp only [encode,inside,Prod.mk.injEq]
  refine ⟨⟨?_,?_⟩,?_,?_,?_⟩
  · ring
  · ring
  · linear_combination -(x.2^2)*hb
  · linear_combination -(x.2^2)*hb
  · ring

/--
id: F5695
from: [I0766, F5690, F5679]
keywords: [modular halving, conditional addition, canonical residue]

Halve a canonical word by a shift and one masked bias. The
conditional sum always fits and is already canonical.
-/
theorem half (x : ℕ) (hx : x<P) :
    let r := x/2 + (x%2)*9223372036854775779
    r<P ∧ 2*r=x+(x%2)*P := by
  dsimp only
  unfold P at *
  omega

end Akita.RankThree
