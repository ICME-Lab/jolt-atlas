import Akita.ForkRectangle
import Akita.NestedGram

/-! I0378. A common short multiplier in a two-axis quadratic Fold. -/
namespace Akita.SharedSecant
open QuadraticForks
noncomputable section
variable {R X Y : Type*} [CommRing R] [AddCommGroup X] [Module R X]
  [AddCommGroup Y] [Module R Y]
variable (H : X →ₗ[R] Y) (B : Form R X) (size : X → ℕ)

def Clean (N : ℕ) := ∀ k, H k=0 → size k ≤ N → k=0

def Steps (D : ℕ) (a t r : R) :=
  IsUnit (t-a) ∧ IsUnit (r-a) ∧ IsUnit (t-r) ∧
  (∀ x, size ((t-a) • x) ≤ D*size x) ∧ (∀ x, size ((r-a) • x) ≤ D*size x) ∧
  (∀ x, size ((t-r) • x) ≤ D*size x)

def Triple (D M : ℕ) (E : Y) (q d : R) :=
  ∃ (z u v : X) (a t r l b : R), t-a=d ∧ Steps size D a t r ∧
    size z ≤ M ∧ size u ≤ M ∧ size v ≤ M ∧
    H (u-z)=(t-a) • E ∧ H (v-z)=(r-a) • E ∧
    B z z=quad q l b a ∧ B u u=quad q l b t ∧ B v v=quad q l b r

/--
id: F2592
from: [I0378, F0038, F2503, E02722]
keywords: [secant consistency, short kernel, common base, unit difference]

Collecting the shared response charges only three actual
alphabet differences. The source of the first secant need
not be short after division. -/
theorem align (sub : ∀ u v, size (u-v) ≤ size u+size v)
    {D M : ℕ} (no : Clean H size (3*D*M))
    {a t r : R} (steps : Steps size D a t r) {E : Y} {x z u v : X}
    (sz : size z ≤ M) (su : size u ≤ M) (sv : size v ≤ M)
    (hu : H (u-z)=(t-a) • E) (hv : H (v-z)=(r-a) • E)
    (xu : u-z=(t-a) • x) : v-z=(r-a) • x := by
  obtain ⟨unit,_,_,dt,dr,dp⟩ := steps
  let k := (r-a) • (u-z)-(t-a) • (v-z)
  have hz : H k = 0 := by
    unfold k
    rw [map_sub,map_smul,map_smul,hu,hv,smul_comm,sub_self]
  have sk : size k ≤ 3*D*M := by
    have c : k=(r-a) • u-((t-a) • v-(t-r) • z) := by
      simp only [k,smul_sub,sub_smul]
      abel
    rw [c]
    refine (sub _ _).trans ((Nat.add_le_add (dr u) ((sub _ _).trans
      (Nat.add_le_add (dt v) (dp z)))).trans ?_)
    calc
      _ ≤ D*M+(D*M+D*M) :=
        Nat.add_le_add (Nat.mul_le_mul_left D su)
          (Nat.add_le_add (Nat.mul_le_mul_left D sv) (Nat.mul_le_mul_left D sz))
      _ = _ := by ring
  have eq := sub_eq_zero.mp (no k hz sk)
  apply unit.smul_left_cancel.mp
  rw [← eq,xu,smul_comm]

/--
id: F2593
from: [I0378, F2501, F2592, E02722]
keywords: [quadratic response, three forks, weak extraction, secant]

One local triple forces the diagonal and the image whenever
the short-kernel alternative is excluded. -/
theorem one (sub : ∀ u v, size (u-v) ≤ size u+size v)
    {D M : ℕ} (no : Clean H size (3*D*M))
    {E : Y} {q d : R} (p : Triple H B size D M E q d) :
    IsUnit d ∧ ∃ x, H x=E ∧ B x x=q ∧ size (d • x) ≤ 2*M := by
  obtain ⟨z,u,v,a,t,r,l,b,rfl,steps,sz,su,sv,hu,hv,cz,cu,cv⟩ := p
  have g := steps.1
  let x := (↑g.unit⁻¹ : R) • (u-z)
  have xu : u-z=(t-a) • x := by
    unfold x
    rw [smul_smul,g.mul_val_inv,one_smul]
  have xv := align H size sub no steps sz su sv hu hv xu
  refine ⟨g,x,?_,diagonal B x z u v a t r q l b g steps.2.1 steps.2.2.1
    xu xv cz cu cv,?_⟩
  · apply g.smul_left_cancel.mp
    rw [← map_smul,← xu,hu]
  rw [← xu,two_mul]
  exact (sub u z).trans (Nat.add_le_add su sz)

/--
id: F2594
from: [I0378, F2592, E02722]
keywords: [scaled norm, unit clearing, short kernel, nested extraction]

A bound on the image under multiplication by one fixed unit
can be used throughout an outer line. -/
theorem clear (d : R) (unit : IsUnit d) {N : ℕ} (no : Clean H size N) :
    Clean H (fun x => size (d • x)) N := by
  intro k hk sk
  apply unit.smul_left_cancel.mp
  rw [smul_zero]
  exact no _ (by rw [map_smul,hk,smul_zero]) sk

/--
id: F2595
from: [I0378, F2584, F2591, F2593, F2594, E02719, E02722]
keywords: [two-axis Fold, shared denominator, short kernel, quadratic extraction]

Three outer rows with a common inner pair suffice. Neither
the third inner symbol nor the inner offsets are shared. -/
theorem two (sub : ∀ u v, size (u-v) ≤ size u+size v)
    {D F M : ℕ} (no : Clean H size (max (3*F*M) (6*D*M)))
    {a t r d : R} (steps : Steps size D a t r)
    {E W : Y} {q l b : R}
    (pa : Triple H B size F M (W+a • E) (quad q l b a) d)
    (pt : Triple H B size F M (W+t • E) (quad q l b t) d)
    (pr : Triple H B size F M (W+r • E) (quad q l b r) d) :
    ∃ x, H x=E ∧ B x x=q ∧ size (((t-a)*d) • x) ≤ 4*M := by
  have inn : Clean H size (3*F*M) := fun k h s => no k h (le_max_of_le_left s)
  obtain ⟨unit,z,hz,cz,sz⟩ := one H B size sub inn pa
  obtain ⟨_,u,hu,cu,su⟩ := one H B size sub inn pt
  obtain ⟨_,v,hv,cv,sv⟩ := one H B size sub inn pr
  let w := fun x => size (d • x)
  have minus (x y) : w (x-y) ≤ w x+w y := by
    unfold w
    rw [smul_sub]
    exact sub _ _
  have out : Clean H w (3*D*(2*M)) := by
    rw [show 3*D*(2*M)=6*D*M by ring]
    exact clear H size d unit (fun k h s => no k h (le_max_of_le_right s))
  have op (c : R) (h : ∀ x, size (c • x) ≤ D*size x) (x) :
      w (c • x) ≤ D*w x := by
    unfold w
    rw [smul_comm]
    exact h _
  have ok : Triple H B w D (2*M) E q (t-a) := by
    obtain ⟨g,i,j,dt,dr,dp⟩ := steps
    refine ⟨z,u,v,a,t,r,l,b,rfl,⟨g,i,j,op _ dt,op _ dr,op _ dp⟩,sz,su,sv,?_,?_,cz,cu,cv⟩
    · rw [map_sub,hu,hz,add_sub_add_left_eq_sub,sub_smul]
    rw [map_sub,hv,hz,add_sub_add_left_eq_sub,sub_smul]
  obtain ⟨_,x,hx,cx,sx⟩ := one H B w minus out ok
  refine ⟨x,hx,cx,?_⟩
  rw [mul_smul,smul_comm,show 4*M=2*(2*M) by ring]
  exact sx

end
end Akita.SharedSecant
