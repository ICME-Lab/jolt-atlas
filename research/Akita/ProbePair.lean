import Akita.ProbeKeys

/-! I0702. An affine representation on the two axes extends
to the full rectangle by an integer four-point identity. -/
namespace Akita.ProbePair
open AffineProbes ProbeForms ProbeUpper ProbeIntegral ProbeKeys OctalAffine
open OctalPair (dir top)
open OctalFrame (Plan)
open OctalAddress (L C)
open SharedDivisor (low)

variable {a b E : ℤ} {n m : ℕ} {D : Fin n → ℤ → ℤ} {G : Fin m → ℤ → ℤ}
variable {p : Fin n → ℤ} {q : Fin m → ℤ}

def value (r : Plan a b E) (α β u w : ℤ) := α*dir r u w+β*top r u w
def affine (D : Fin n → ℤ → ℤ) (G : Fin m → ℤ → ℤ) (f : ℤ → ℤ → ℤ) : Prop :=
  ∃ c d e : ℤ, ∃ x : Fin n → ℤ, ∃ y : Fin m → ℤ, ∀ u w, low 65536 u → low 65536 w →
    f u w=c+d*u+e*w+(∑ i, x i*D i u)+∑ j, y j*G j w

/--
id: F5092
from: [I0657, I0701, I0702, F5041, F5062, E04991]
keywords: [additive separability, mixed difference, two words, integer recovery]

The integer outputs have no mixed term even after removing the
public multiplier. Both addresses can vary at once.
-/
theorem rectangle (r : Plan a b E) (α β u w : ℤ) (hu : low 65536 u) (hw : low 65536 w) :
    value r α β u w=value r α β u 0+value r α β 0 w-value r α β 0 0 := by
  have eq (x y : ℤ) (hx : low 65536 x) (hy : low 65536 y) :
      L r.m*C r.m*b*value r α β x y=linear r α β x y := by
    simpa [value] using (request r α β x y 0 hx hy).symm
  have nz : 0<L r.m*C r.m*b := by
    obtain ⟨l,_,c,_⟩ := OctalAddress.sizes _ r.hi
    exact mul_pos (mul_pos l c) r.shape.pos
  have o : low 65536 0 := by unfold low; decide
  apply mul_left_cancel₀ nz.ne'
  rw [mul_sub,mul_add,eq u w hu hw,eq u 0 hu o,eq 0 w o hw,eq 0 0 o o]
  unfold linear delta exchanged
  ring

/--
id: F5093
from: [I0701, I0702, F5064, F5075, F5083, F5086, F5092, E04991]
keywords: [two address reader, integral affine form, no division, linear request]

A sample certificate on each axis gives integer coefficients
for any requested integer combination, for the very same plan.
-/
theorem combine (r : Plan a b E) (α β : ℤ)
    (s : Samples 65536 D p) (t : Samples 65536 G q)
    (u : First (table ℚ D) id) (w : Second (table ℚ G) id) :
    affine D G (value r α β) := by
  have z : (b:ℚ)≠0 := by exact_mod_cast r.shape.pos.ne'
  have o : low 65536 0 := by unfold low; decide
  obtain ⟨f,g⟩ := outputs r (by norm_num) z u
    (show Second (table ℚ D) (fun _ => 0) from
      ⟨fixed _,fun _ _ => fixed _,fixed _,fixed _,fixed _⟩) (fun _ h => ⟨h,o⟩)
  obtain ⟨j,k⟩ := outputs r (by norm_num) z
    (show First (table ℚ G) (fun _ => 0) from ⟨fixed _,fun _ _ => fixed _⟩)
    w (fun _ h => ⟨o,h⟩)
  obtain ⟨c,d,x,h⟩ := ProbeIntegral.lift s (mix α β g f)
  obtain ⟨l,e,y,v⟩ := ProbeIntegral.lift t (mix α β k j)
  refine ⟨c+l-value r α β 0 0,d,e,x,y,fun i m hi hm => ?_⟩
  have a : value r α β i 0=c+d*i+∑ z, x z*D z i := h i hi
  have b : value r α β 0 m=l+e*m+∑ z, y z*G z m := v m hm
  rw [rectangle r α β i m hi hm,a,b]
  ring

/--
id: F5094
from: [I0701, I0702, F5090, F5091, F5093, E04991]
keywords: [universal integer coefficients, arbitrary plan, separate words, shared dictionary]

These integer representations use four and five separate functions
or the same eight on both addresses. No characteristic is excluded.
-/
theorem universal (r : Plan a b E) (α β : ℤ) :
    affine U W (value r α β) ∧ affine UW UW (value r α β) := by
  obtain ⟨u,w,i,j⟩ := roles ℚ
  obtain ⟨s,t,v⟩ := samples
  exact ⟨combine r α β s t u w,combine r α β v v i j⟩

end Akita.ProbePair
