import Akita.Dense
import Akita.OrbitProjection

/-! I0361. Quadratic diagonal extraction from exact coordinate
lines. A submitted response need not be a global linear function. -/
namespace Akita.QuadraticForks
open Function Fold Finset
noncomputable section
variable {K C R X Y : Type*} [CommRing R]
  [AddCommGroup X] [Module R X] [AddCommGroup Y] [Module R Y]

/--
id: F2499
from: [I0361, F0034, F0040, E02652]
keywords: [three forks, density, coordinate line, extraction, flat challenges]

Above density two over the alphabet size each coordinate has
a line with three distinct accepted points. Lines may differ. -/
theorem triples [Fintype K] [DecidableEq K] [Fintype C]
    (ok : Finset (K → C)) (many : 2*Fintype.card (K → C) < ok.card*Fintype.card C) (i : K) :
    ∃ t ∈ ok, ∃ u ∈ ok, ∃ v ∈ ok,
      Neighbor i u t ∧ Neighbor i v t ∧ u i ≠ v i := by
  classical
  let pack : (K → C) × C → (K → C) := fun p => update p.1 i p.2
  let s := ok ×ˢ (univ : Finset C)
  obtain ⟨l,hl⟩ : ∃ l, 2 < (s.filter fun p => pack p=l).card := by
    by_contra! h
    have e := sum_le_sum (s:=univ) fun l _ => h l
    rw [sum_card_fiberwise_eq_card_filter] at e
    apply many.not_ge
    simpa [s,Nat.mul_comm] using e
  obtain ⟨a,ha,b,hb,c,hc,ab,ac,bc⟩ := two_lt_card.mp hl
  have good (x : (K → C) × C) (hx : x ∈ s.filter fun p => pack p=l) :
      x.1 ∈ ok := (mem_product.mp (mem_filter.mp hx).1).1
  have near (x y : (K → C) × C) (hx : x ∈ s.filter fun p => pack p=l)
      (hy : y ∈ s.filter fun p => pack p=l) (ne : y≠x) : Neighbor i x.1 y.1 := by
    have eq := (mem_filter.mp hx).2.trans (mem_filter.mp hy).2.symm
    have off (j) (hj : j≠i) : x.1 j=y.1 j := by
      simpa [pack,update_of_ne hj] using congrFun eq j
    refine ⟨off,fun same => ne (Prod.ext ?_ ?_)⟩
    · exact funext fun j => (if hj : j=i then hj ▸ same else off j hj).symm
    · simpa [pack] using congrFun eq.symm i
  exact ⟨_,good a ha,_,good b hb,_,good c hc,near b a hb ha ab,near c a hc ha ac,
    (near c b hc hb bc).2.symm⟩

abbrev Form (R X : Type*) [CommRing R] [AddCommGroup X] [Module R X] :=
  X →ₗ[R] X →ₗ[R] R

def quad (q l b t : R) := t^2*q+t*l+b

/--
id: F2500
from: [I0361, F0008, F0051, F2071, E02652]
keywords: [divided difference, commutative ring, bilinear form, unit gap]

The secant after removing its unit gap has a common offset.
No symmetry or inverse of two is needed. -/
theorem secant (B : Form R X) (x z : X) (a t q l b : R)
    (unit : IsUnit (t-a)) (zero : B z z=quad q l b a)
    (endpt : B (z+(t-a) • x) (z+(t-a) • x)=quad q l b t) :
    B z x+B x z+(t-a)*B x x=(t+a)*q+l := by
  apply unit.mul_left_cancel
  simp only [map_add,map_smul,LinearMap.add_apply,LinearMap.smul_apply,smul_eq_mul] at endpt
  unfold quad at zero endpt
  linear_combination endpt-zero

/--
id: F2501
from: [I0361, F0008, F2500, E02652]
keywords: [second difference, arbitrary offset, quadratic extraction, unit gaps]

When the two secants identify the same source, the prescribed
quadratic coefficient equals the actual diagonal evaluation. -/
theorem diagonal (B : Form R X) (x z u v : X) (a t r q l b : R)
    (ut : IsUnit (t-a)) (ur : IsUnit (r-a)) (pair : IsUnit (t-r))
    (du : u-z=(t-a) • x) (dv : v-z=(r-a) • x)
    (zero : B z z=quad q l b a) (eu : B u u=quad q l b t)
    (ev : B v v=quad q l b r) : B x x=q := by
  rw [show u=z+(t-a) • x from by rw [← du]; abel] at eu
  rw [show v=z+(r-a) • x from by rw [← dv]; abel] at ev
  apply pair.mul_left_cancel
  linear_combination secant B x z a t q l b ut zero eu - secant B x z a r q l b ur zero ev

/--
id: F2502
from: [I0361, F2501, E02652]
keywords: [two branches, interpolation obstruction, sharp density]

Two points do not force a quadratic coefficient. With zero
response the chosen coefficient can be arbitrary. -/
theorem two (a t q : R) :
    quad q (-(a+t)*q) (a*t*q) a=0 ∧ quad q (-(a+t)*q) (a*t*q) t=0 := by
  unfold quad
  constructor <;> ring

variable [Fintype K] [DecidableEq K] [Fintype C]

/-- Off a single coordinate both nuisance terms are fixed. -/
def Lines (a : C → R) (f : (K → C) → R) (q : K → R) :=
  ∀ (t : K → C) i, ∃ l b, ∀ u : K → C, (∀ j, j≠i → u j=t j) → f u=quad (q i) l b (a (u i))

/--
id: F2503
from: [I0361, F0008, F0036, F0038, F0041, F2499, F2501, E02652, E02654]
keywords: [weak opening, short kernel, coordinate extraction, quadratic response, arbitrary branches]

Dense exact transcripts supply all target images and diagonals
or a bounded nonzero vector in the kernel of the common map.
The two response differences are the bounded objects. -/
theorem extract (a : C → R) (units : ∀ u v, u≠v → IsUnit (a u-a v))
    (ok : Finset (K → C)) (many : 2*Fintype.card (K → C) < ok.card*Fintype.card C)
    (z : (K → C) → X) (H : X →ₗ[R] Y) (e : K → Y)
    (B : Form R X) (f : (K → C) → R) (q : K → R) (lines : Lines a f q)
    (test : ∀ t ∈ ok, H (z t)=response (a ∘ t) e ∧ B (z t) (z t)=f t)
    (size : X → ℕ) (sub : ∀ u v, size (u-v) ≤ size u + size v)
    (D M : ℕ) (op : ∀ u v x, size ((a u-a v) • x) ≤ D*size x)
    (small : ∀ t ∈ ok, size (z t) ≤ M) :
    (∃ x : K → X, ∀ i, H (x i)=e i ∧ B (x i) (x i)=q i ∧
      ∃ u v, u≠v ∧ size ((a u-a v) • x i) ≤ M+M) ∨
    (∃ h, H h=0 ∧ h≠0 ∧ size h ≤ D*(M+M)+D*(M+M)) := by
  classical
  by_cases no : ∃ h, H h=0 ∧ h≠0 ∧ size h ≤ D*(M+M)+D*(M+M)
  · exact .inr no
  left
  refine Classical.axiomOfChoice (α:=K) (β:=fun _ => X) (r:=fun i x =>
    H x=e i ∧ B x x=q i ∧ ∃ u v, u≠v ∧ size ((a u-a v) • x) ≤ M+M) ?_
  intro i
  obtain ⟨t,ht,u,hu,v,hv,ut,vt,uv⟩ := triples ok many i
  obtain ⟨l,b,eq⟩ := lines t i
  have get (w) (hw : w ∈ ok) (near : Neighbor i w t) :
      ∃ x, H x=e i ∧ z w-z t=(a (w i)-a (t i)) • x ∧ size ((a (w i)-a (t i)) • x) ≤ M+M := by
    have unit := units _ _ near.2
    let x := (↑unit.unit⁻¹ : R) • (z w-z t)
    have row : z w-z t=(a (w i)-a (t i)) • x := by
      unfold x
      rw [smul_smul,unit.mul_val_inv,one_smul]
    refine ⟨x,?_,row,?_⟩
    · exact fork_relation H (c:=a ∘ w) (d:=a ∘ t) (i:=i)
        (fun j hj => congrArg a (near.1 j hj)) unit row (test w hw).1 (test t ht).1
    rw [← row]
    exact (sub _ _).trans (Nat.add_le_add (small w hw) (small t ht))
  obtain ⟨x,hx,dx,sx⟩ := get u hu ut
  obtain ⟨y,hy,dy,sy⟩ := get v hv vt
  have same : x=y := by
    by_contra ne
    exact no (weak_collision H ne (hx.trans hy.symm) (units _ _ ut.2) (units _ _ vt.2)
      size sub (op _ _) (op _ _) sx sy)
  subst y
  refine ⟨x,hx,?_,u i,t i,ut.2,sx⟩
  exact diagonal B x (z t) (z u) (z v) _ _ _ _ l b
    (units _ _ ut.2) (units _ _ vt.2) (units _ _ uv) dx dy
    ((test t ht).2.trans (eq _ fun _ _ => rfl))
    ((test u hu).2.trans (eq _ ut.1)) ((test v hv).2.trans (eq _ vt.1))

end
end Akita.QuadraticForks
