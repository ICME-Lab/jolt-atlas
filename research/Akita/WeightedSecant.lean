import Akita.SharedSecant

/-! I0379. Quadratic extraction from a column-weighted matrix.
Different columns can use completely different reference pairs. -/
namespace Akita.WeightedSecant
open QuadraticForks SharedSecant Fold Finset
noncomputable section
variable {R X Y J : Type*} [CommRing R] [AddCommGroup X] [Module R X]
  [AddCommGroup Y] [Module R Y]
variable (H : X →ₗ[R] Y) (B : Form R X) (size : X → ℕ)

def Gap (F : ℕ) (d : R) := IsUnit d ∧ ∀ x, size (d • x) ≤ F*size x

def Weak (C M : ℕ) (E : Y) (x : X) :=
  H x=E ∧ ∃ d : R, Gap size C d ∧ size (d • x) ≤ 4*M

def Family (S : Set R) (F M : ℕ) (E W : Y) (f : R → R) :=
  (∀ s ∈ S, ∃ d, Triple H B size F M (W+s • E) (f s) d) ∧
  ∃ a ∈ S, ∃ t ∈ S, t≠a ∧ ∃ d, Triple H B size F M (W+a • E) (f a) d ∧
    Triple H B size F M (W+t • E) (f t) d

def Radius (D F M : ℕ) := max (3*F*M) (8*(D*F)*M)

/--
id: F2596
from: [I0379, F2593, E02724]
keywords: [inner difference, weak extraction, column response, quadratic Fold]

Each accepted triple supplies a weak intermediate column and
a bound on its multiplier. -/
theorem inner (sub : ∀ u v, size (u-v) ≤ size u+size v)
    {D F M : ℕ} (no : Clean H size (Radius D F M))
    {E : Y} {q d : R} (p : Triple H B size F M E q d) :
    Gap size F d ∧ ∃ y, H y=E ∧ B y y=q ∧ size (d • y) ≤ 2*M := by
  have h := one H B size sub (fun k hk s => no k hk (le_max_of_le_left s)) p
  refine ⟨⟨h.1,?_⟩,h.2⟩
  obtain ⟨_,_,_,_,_,_,_,_,rfl,g,_⟩ := p
  exact g.2.2.2.1

/--
id: F2597
from: [I0379, F2592, F2594, F2596, E02724]
keywords: [column alignment, quadratic extraction, weak opening, product of gaps]

Two references sharing a gap suffice to obtain the same
affine response throughout the retained set. -/
theorem line (sub : ∀ u v, size (u-v) ≤ size u+size v)
    {S : Set R} {D F M : ℕ} (no : Clean H size (Radius D F M))
    (gaps : ∀ a ∈ S, ∀ t ∈ S, t≠a → Gap size D (t-a))
    {E W : Y} {f : R → R} (fam : Family H B size S F M E W f) :
    ∃ x z, Weak H size (D*F) M E x ∧ ∀ r ∈ S, B (z+r • x) (z+r • x)=f r := by
  obtain ⟨all,a,ha,t,ht,ta,d,pa,pt⟩ := fam
  obtain ⟨gd,z,hz,cz,sz⟩ := inner H B size sub no pa
  obtain ⟨_,u,hu,cu,su⟩ := inner H B size sub no pt
  obtain ⟨gt,ot⟩ := gaps a ha t ht ta
  let x := (↑gt.unit⁻¹ : R) • (u-z)
  have xu : u-z=(t-a) • x := by
    unfold x
    rw [smul_smul,gt.mul_val_inv,one_smul]
  have hu' : H (u-z)=(t-a) • E := by
    rw [map_sub,hu,hz,add_sub_add_left_eq_sub,sub_smul]
  have hx : H x=E := by
    apply gt.smul_left_cancel.mp
    rw [← map_smul,← xu,hu']
  refine ⟨x,z-a • x,⟨hx,(t-a)*d,⟨gt.mul gd.1,?_⟩,?_⟩,?_⟩
  · intro v
    rw [mul_smul,mul_assoc]
    exact (ot _).trans (Nat.mul_le_mul_left _ (gd.2 v))
  · rw [mul_smul,smul_comm,← xu,smul_sub]
    exact (sub _ _).trans ((Nat.add_le_add su sz).trans (by omega))
  intro r hr
  by_cases ra : r=a
  · subst r
    simpa using cz
  by_cases tr : t=r
  · subst r
    rw [show z-a • x+t • x=u by rw [show ∀ y : X, z-a • x+y=z+(y-a • x) from fun y => by abel,← sub_smul,← xu]; abel]
    exact cu
  obtain ⟨e,pr⟩ := all r hr
  obtain ⟨ge,v,hv,cv,sv⟩ := inner H B size sub no pr
  let w := fun y => size ((d*e) • y)
  have minus (p q) : w (p-q) ≤ w p+w q := by
    unfold w
    rw [smul_sub]
    exact sub _ _
  have out : Clean H w (3*D*(F*(2*M))) := by
    apply clear H size _ (gd.1.mul ge.1)
    refine fun k hk s => no k hk (le_max_of_le_right (s.trans ?_))
    rw [show 3*D*(F*(2*M))=6*(D*F)*M by ring]
    exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by decide))
  have op (b : R) (g : Gap size D b) (y) : w (b • y) ≤ D*w y := by
    unfold w
    rw [smul_comm]
    exact g.2 _
  have gr := gaps a ha r hr ra
  have gp := gaps r hr t ht tr
  have steps : Steps w D a t r :=
    ⟨gt,gr.1,gp.1,op _ ⟨gt,ot⟩,op _ gr,op _ gp⟩
  have sm (y) (h : size (d • y) ≤ 2*M) : w y ≤ F*(2*M) := by
    unfold w
    rw [mul_smul,smul_comm]
    exact (ge.2 _).trans (Nat.mul_le_mul_left F h)
  have vsm : w v ≤ F*(2*M) := by
    unfold w
    rw [mul_smul]
    exact (gd.2 _).trans (Nat.mul_le_mul_left F sv)
  have hv' : H (v-z)=(r-a) • E := by
    rw [map_sub,hv,hz,add_sub_add_left_eq_sub,sub_smul]
  have xv := align H w minus out steps (sm _ sz) (sm _ su) vsm hu' hv' xu
  rw [show z-a • x+r • x=v by rw [show ∀ y : X, z-a • x+y=z+(y-a • x) from fun y => by abel,← sub_smul,← xv]; abel]
  exact cv

variable [Fintype J]

def weighted (w : J → R) : Form R (J → X) :=
  LinearMap.mk₂ R (fun x y => response w (fun j => B (x j) (y j)))
    (by intros; simp [response,mul_add,sum_add_distrib])
    (by intros; simp [response,mul_sum,mul_left_comm])
    (by intros; simp [response,mul_add,sum_add_distrib])
    (by intros; simp [response,mul_sum,mul_left_comm])

/--
id: F2598
from: [I0379, F2501, F2586, F2597, E02724]
keywords: [weighted diagonal, product module, common outer line, special soundness]

The weighted first test forces the weighted original diagonal.
Reference pairs can differ by column. -/
theorem pooled (sub : ∀ u v, size (u-v) ≤ size u+size v)
    {S : Set R} {D F M : ℕ} (no : Clean H size (Radius D F M))
    (gaps : ∀ a ∈ S, ∀ t ∈ S, t≠a → Gap size D (t-a))
    {E W : J → Y} {f : J → R → R}
    (fam : ∀ j, Family H B size S F M (E j) (W j) (f j))
    {a t r : R} (ha : a ∈ S) (ht : t ∈ S) (hr : r ∈ S)
    (ta : t≠a) (ra : r≠a) (tr : t≠r)
    {w q : J → R} {l b : R}
    (eq : ∀ s ∈ S, response w (fun j => f j s)=quad (response w q) l b s) :
    ∃ x : J → X, (∀ j, Weak H size (D*F) M (E j) (x j)) ∧
      response w (fun j => B (x j) (x j))=response w q := by
  choose x z hx c using fun j => line H B size sub no gaps (fam j)
  refine ⟨x,hx,?_⟩
  have h (s) (hs : s ∈ S) :
      weighted B w (z+s • x) (z+s • x)=quad (response w q) l b s := by
    change response w (fun j => B (z j+s • x j) (z j+s • x j))=_
    simp_rw [fun j => c j s hs]
    exact eq s hs
  exact diagonal (weighted B w) x (z+a • x) (z+t • x) (z+r • x) a t r _ l b
    (gaps a ha t ht ta).1 (gaps a ha r hr ra).1 (gaps r hr t ht tr).1
    (by rw [add_sub_add_left_eq_sub,sub_smul]) (by rw [add_sub_add_left_eq_sub,sub_smul])
    (h a ha) (h t ht) (h r hr)

/--
id: F2599
from: [I0379, F0007, F0038, F2598, E02724]
keywords: [projection fork, weak opening, kernel bound, diagonal recovery]

Across weight forks only the images must be shared. The
two remaining message stages can be completely different. -/
theorem identify (sub : ∀ u v, size (u-v) ≤ size u+size v)
    {D F M : ℕ} (no : Clean H size (Radius D F M))
    {E : J → Y} {x y : J → X}
    (hx : ∀ j, Weak H size (D*F) M (E j) (x j))
    (hy : ∀ j, Weak H size (D*F) M (E j) (y j))
    {w w' q : J → R} {i : J} (same : ∀ j, j≠i → w j=w' j)
    (unit : IsUnit (w i-w' i))
    (cw : response w (fun j => B (x j) (x j))=response w q)
    (cw' : response w' (fun j => B (y j) (y j))=response w' q) :
    B (x i) (x i)=q i := by
  have eq : x=y := by
    funext j
    obtain ⟨xe,d,gd,bx⟩ := hx j
    obtain ⟨ye,e,ge,by'⟩ := hy j
    by_contra ne
    obtain ⟨k,h,n,s⟩ := weak_collision H ne (xe.trans ye.symm) gd.1 ge.1 size sub
      gd.2 ge.2 bx by'
    exact n (no k h (le_max_of_le_right (s.trans (by apply le_of_eq;ring))))
  subst y
  exact fork_eq same unit cw cw'

end
end Akita.WeightedSecant
