import Akita.SharedSecant

/-! I0380. A bilinear test with distinct actions. The right
source contains both inputs and outputs at the same token positions. -/
namespace Akita.PanelProduct
open Fold Fintype
noncomputable section
variable {I J U V A C X Y E F Z : Type*} [Fintype I] [DecidableEq I]
  [Fintype J] [DecidableEq J] [Fintype U] [Fintype V] [Nonempty V]

def dense (ok : (I → U) → Finset (J → V)) :=
  Finset.univ.filter fun u => card (J → V) < (ok u).card * card V

/--
id: F2600
from: [I0380, F0039, F0041, E02728]
keywords: [nested forks, two axes, special soundness, independent symbol vectors]

The exact two-stage threshold suffices for a set of outer
branches admitting forks along all inner coordinates. -/
theorem many (ok : (I → U) → Finset (J → V))
    (good : card (I → U)*card (J → V)*(card U+(card V-1)) <
      (∑ u, (ok u).card)*card V*card U) :
    card (I → U) < (dense ok).card * card U := by
  classical
  let T := card (J → V)
  let p := fun u => T < (ok u).card * card V
  have bound (u) : (ok u).card*card V ≤ T + if p u then T*(card V-1) else 0 := by
    by_cases h : p u
    · rw [if_pos h,← mul_one_add,Nat.add_comm 1,Nat.sub_add_cancel card_pos]
      exact Nat.mul_le_mul_right _ (Finset.card_le_univ _)
    rw [if_neg h,add_zero]
    exact le_of_not_gt h
  have s := Finset.sum_le_sum (s:=Finset.univ) (fun u _ => bound u)
  rw [← Finset.sum_mul, Finset.sum_add_distrib, ← Finset.sum_filter,Finset.sum_const,
    Finset.sum_const,smul_eq_mul,smul_eq_mul,Finset.card_univ] at s
  by_contra! h
  apply good.not_ge
  refine (Nat.mul_le_mul_right _ s).trans ?_
  change (card (I → U)*T+(dense ok).card*(T*(card V-1)))*card U ≤ _
  calc
    _ = card (I → U)*T*card U + (dense ok).card*card U*(T*(card V-1)) := by ring
    _ ≤ card (I → U)*T*card U + card (I → U)*(T*(card V-1)) :=
      Nat.add_le_add_left (Nat.mul_le_mul_right _ h) _
    _ = _ := by unfold T; ring

variable [CommRing A] [CommRing C] [AddCommGroup X] [Module A X]
  [AddCommGroup Y] [Module C Y] [AddCommGroup E] [Module A E]
  [AddCommGroup F] [Module C F] [AddCommGroup Z] [Module A Z] [Module C Z]
  [SMulCommClass C A Z]

def Weak (H : X →ₗ[A] E) (size : X → ℕ) (D M : ℕ) (e : E) (x : X) :=
  H x=e ∧ ∃ d : A, IsUnit d ∧ (∀ v, size (d • v) ≤ D*size v) ∧ size (d • x) ≤ 2*M

/--
id: F2601
from: [I0380, F0041, E02728]
keywords: [weak opening, linear map, coordinate forks, arbitrary response]

One dense axis with any common linear test gives a weak
opening for each block with the same additional test. -/
theorem axis {W : Type*} [AddCommGroup W] [Module A W]
    (a : U → A) (units : ∀ i j, i≠j → IsUnit (a i-a j))
    (ok : Finset (I → U)) (n : card (I → U) < ok.card*card U)
    (z : (I → U) → X) (H : X →ₗ[A] E) (e : I → E)
    (L : X →ₗ[A] W) (f : I → W)
    (check : ∀ u ∈ ok, H (z u)=response (a ∘ u) e ∧ L (z u)=response (a ∘ u) f)
    (size : X → ℕ) (sub : ∀ x y, size (x-y) ≤ size x+size y)
    (D M : ℕ) (act : ∀ i j x, size ((a i-a j) • x) ≤ D*size x)
    (small : ∀ u ∈ ok, size (z u) ≤ M) :
    ∃ x : I → X, ∀ i, Weak H size D M (e i) (x i) ∧ L (x i)=f i := by
  obtain ⟨x,hx⟩ := extract_dense a units ok n z H e L f check
  refine ⟨x,fun i => ?_⟩
  obtain ⟨hi,li,u,hu,v,hv,d,eq⟩ := hx i
  refine ⟨⟨hi,_,units _ _ d.2,act _ _,?_⟩,li⟩
  rw [← eq,two_mul]
  exact (sub _ _).trans (Nat.add_le_add (small u hu) (small v hv))

/--
id: F2602
from: [I0380, F0038, F2601, E02728]
keywords: [kernel norm, shared blocks, distinct right forks, weak opening]

The right sources agree across different outer points if
the right image has no kernel up to the indicated size. -/
theorem unique (H : Y →ₗ[C] F) (size : Y → ℕ)
    (sub : ∀ x y, size (x-y) ≤ size x+size y) {D M : ℕ}
    (no : SharedSecant.Clean H size (4*D*M)) {e : F} {x y : Y}
    (hx : Weak H size D M e x) (hy : Weak H size D M e y) : x=y := by
  obtain ⟨xe,d,ud,sd,bx⟩ := hx
  obtain ⟨ye,c,uc,sc,by'⟩ := hy
  by_contra ne
  obtain ⟨k,h,n,s⟩ := weak_collision H ne (xe.trans ye.symm) ud uc size sub sd sc bx by'
  exact n (no k h (s.trans (by apply le_of_eq;ring)))

variable (P : X →ₗ[A] Y →ₗ[C] Z) (G : I → Y →ₗ[C] Z)

def tests (y : J → Y) : X →ₗ[A] (J → Z) where
  toFun := fun x j => P x (y j)
  map_add' := by intro x u; funext j; simp
  map_smul' := by intro a x; funext j; simp

omit [DecidableEq I] [DecidableEq J] in
/--
id: F2603
from: [I0380, F0005, F2584, E02726, E02728]
keywords: [two commuting actions, honest Fold, bilinear form, output panels]

For correct original panels the folded relation holds for
all challenges using one response on each side. -/
theorem honest (x : I → X) (y : J → Y) (a : I → A) (b : J → C)
    (eq : ∀ i j, P (x i) (y j)=G i (y j)) :
    P (response a x) (response b y) = response a G (response b y) := by
  simp only [response,map_sum,map_smul,LinearMap.sum_apply,LinearMap.smul_apply,eq]

/--
id: F2604
from: [I0380, F0038, F0041, F2600, F2601, F2602, F2603, E02726, E02728, E02729]
keywords: [bilinear Fold, matrix multiplication, token axis, special soundness, two rings]

The two accepted response families need not have been
computed from any source. Only the left response precedes
the right challenges. The right panel contains the output. -/
theorem extract (a : U → A) (ua : ∀ i j, i≠j → IsUnit (a i-a j))
    (b : V → C) (ub : ∀ i j, i≠j → IsUnit (b i-b j))
    (ok : (I → U) → Finset (J → V))
    (good : card (I → U)*card (J → V)*(card U+(card V-1)) <
      (∑ u, (ok u).card)*card V*card U)
    (w : (I → U) → X) (z : (I → U) → (J → V) → Y)
    (H : X →ₗ[A] E) (K : Y →ₗ[C] F) (e : I → E) (f : J → F)
    (check : ∀ u, ∀ v ∈ ok u, H (w u)=response (a ∘ u) e ∧
      K (z u v)=response (b ∘ v) f ∧ P (w u) (z u v)=response (a ∘ u) G (z u v))
    (sx : X → ℕ) (sy : Y → ℕ)
    (subx : ∀ x y, sx (x-y) ≤ sx x+sx y) (suby : ∀ x y, sy (x-y) ≤ sy x+sy y)
    (D M L N : ℕ) (act : ∀ i j x, sx ((a i-a j) • x) ≤ D*sx x)
    (act' : ∀ i j y, sy ((b i-b j) • y) ≤ L*sy y)
    (small : ∀ u, ∀ v ∈ ok u, sx (w u) ≤ M ∧ sy (z u v) ≤ N)
    (no : SharedSecant.Clean K sy (4*L*N)) :
    ∃ x : I → X, ∃ y : J → Y, (∀ i, Weak H sx D M (e i) (x i)) ∧
      (∀ j, Weak K sy L N (f j) (y j)) ∧ ∀ i j, P (x i) (y j)=G i (y j) := by
  have n := many ok good
  have large (u) (hu : u ∈ dense ok) : card (J → V) < (ok u).card*card V :=
    (Finset.mem_filter.mp hu).2
  have existsV (u) (hu : u ∈ dense ok) := Finset.card_pos.mp
    (Nat.pos_of_mul_pos_right (Nat.zero_le _ |>.trans_lt (large u hu)))
  have right (u) (hu : u ∈ dense ok) :
      ∃ y : J → Y, ∀ j, Weak K sy L N (f j) (y j) ∧
        P (w u) (y j)=response (a ∘ u) G (y j) := by
    let R := P (w u)-response (a ∘ u) G
    have t (v) (hv : v ∈ ok u) : K (z u v)=response (b ∘ v) f ∧
        R (z u v)=response (b ∘ v) (fun _ => (0:Z)) := by
      obtain ⟨_,hk,c⟩ := check u v hv
      exact ⟨hk,by rw [show R=P (w u)-response (a ∘ u) G from rfl,LinearMap.sub_apply,c,sub_self];simp [response]⟩
    obtain ⟨y,hy⟩ := axis b ub _ (large u hu) (z u) K f R _ t sy suby L N act'
      (fun v hv => (small u v hv).2)
    exact ⟨y,fun j => ⟨(hy j).1,sub_eq_zero.mp (hy j).2⟩⟩
  obtain ⟨u,hu⟩ := Finset.card_pos.mp (Nat.pos_of_mul_pos_right (Nat.zero_le _ |>.trans_lt n))
  obtain ⟨y,hy⟩ := right u hu
  let target := fun i j => G i (y j)
  have outer (r) (hr : r ∈ dense ok) : H (w r)=response (a ∘ r) e ∧
      tests P y (w r)=response (a ∘ r) target := by
    obtain ⟨v,hv⟩ := existsV r hr
    refine ⟨(check r v hv).1,?_⟩
    obtain ⟨y',hy'⟩ := right r hr
    have same : y'=y := funext fun j => unique K sy suby no (hy' j).1 (hy j).1
    subst y'
    funext j
    change P (w r) (y j) = _
    rw [(hy' j).2]
    simp [response,LinearMap.sum_apply,Finset.sum_apply,target]
  have sm (r) (hr : r ∈ dense ok) : sx (w r) ≤ M := by
    obtain ⟨v,hv⟩ := existsV r hr
    exact (small r v hv).1
  obtain ⟨x,hx⟩ := axis a ua _ n w H e (tests P y) target outer sx subx D M act sm
  exact ⟨x,y,fun i => (hx i).1,fun j => (hy j).1,fun i j => congrFun (hx i).2 j⟩

end
end Akita.PanelProduct
