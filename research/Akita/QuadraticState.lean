import Akita.QuadraticForks

/-! I0362. What an exact quadratic response oracle remembers
even for independent short inputs and fixed zero diagonals. -/
namespace Akita.QuadraticState
open Fold Finset Function QuadraticForks
noncomputable section
variable {K C R X : Type*} [CommRing R] [AddCommGroup X] [Module R X] [Fintype K]

def row (B : Form R X) (x : K → X) (i j : K) := B (x i) (x j) + B (x j) (x i)
def value (B : Form R X) (x : K → X) (r : K → R) := B (response r x) (response r x)

/--
id: F2504
from: [I0362, F0005, F2500, E02658]
keywords: [symmetrized Gram matrix, quadratic Fold, simultaneous challenges]

The cross rows suffice to answer the doubled quadratic query.
No symmetry of the initial bilinear form is assumed. -/
theorem twice (B : Form R X) (x : K → X) (r : K → R) :
    2*value B x r=∑ i, r i*response r (row B x i) := by
  rw [two_mul]
  unfold value response row
  simp only [map_sum,map_smul,LinearMap.sum_apply,LinearMap.smul_apply,smul_eq_mul,
    mul_add,sum_add_distrib,mul_sum]
  congr 1
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F2505
from: [I0362, F0006, F2500, F2504, E02658]
keywords: [quadratic response, coordinate secant, row lookup, second difference]

Updating just one coordinate reads one cross row and its diagonal. -/
theorem step (B : Form R X) (x : K → X) (r t : K → R) (i : K)
    (off : ∀ j, j≠i → t j=r j) :
    value B x t-value B x r=(t i-r i)*
      (response r (row B x i)+(t i-r i)*B (x i) (x i)) := by
  have cross : response r (row B x i)=B (x i) (response r x)+B (response r x) (x i) := by
    simp [response,row,map_sum,sum_add_distrib,mul_add]
  have upd := sub_eq_iff_eq_add.mp (response_sub t r i off x)
  rw [cross]
  unfold value
  rw [upd]
  simp only [map_add,map_smul,LinearMap.add_apply,LinearMap.smul_apply,smul_eq_mul]
  ring

/--
id: F2506
from: [I0362, F2503, F2505, E02658]
keywords: [quadratic response, line condition, honest cross data]

The genuine fold supplies the coordinate condition used by
the three-branch lemma. -/
theorem lines (a : C → R) (B : Form R X) (x : K → X) :
    Lines a (fun t => value B x (a ∘ t)) (fun i => B (x i) (x i)) := by
  intro t i
  let m := response (a ∘ t) (row B x i)
  let w := a (t i)
  let d := B (x i) (x i)
  refine ⟨m-2*w*d, value B x (a ∘ t)-w*m+w^2*d,?_⟩
  intro u off
  have h := step B x (a ∘ t) (a ∘ u) i fun j hj => congrArg a (off j hj)
  simp only [comp_apply] at h
  unfold quad m w d
  linear_combination h

variable [DecidableEq K] [Fintype C]

/--
id: F2507
from: [I0362, F0040, F2499, E02658]
keywords: [isolated points, dense line, one coordinate, survivors]

Deleting points isolated along a chosen coordinate loses at
most one alphabet unit, independent of the block count. -/
theorem rich (ok : Finset (K → C))
    (many : 2*Fintype.card (K → C)<ok.card*Fintype.card C) (i : K) :
    ∃ good : Finset (K → C), Fintype.card (K → C)<good.card*Fintype.card C ∧
      ∀ t ∈ good, t ∈ ok ∧ ∃ u ∈ ok, Neighbor i u t := by
  classical
  let use := fun t => ∃ u ∈ ok, Neighbor i u t
  let bad := ok.filter (fun t => ¬use t)
  have small : bad.card*Fintype.card C ≤ Fintype.card (K → C) := by
    by_contra! h
    obtain ⟨t,ht,u,hu,near⟩ := pairs_exist bad h i
    exact (mem_filter.mp hu).2 ⟨t,(mem_filter.mp ht).1,near⟩
  refine ⟨ok.filter use,?_,fun _ e => mem_filter.mp e⟩
  have e : (ok.filter use).card+bad.card=ok.card := card_filter_add_card_filter_not use
  rw [← e,add_mul] at many
  omega

/--
id: F2508
from: [I0362, F0010, F2192, F2499, F2501, F2505, F2507, E02658]
keywords: [cross row, arbitrary commutative ring, two alphabet units, quadratic collision]

Agreement above two alphabet units determines every diagonal
and every symmetrized mixed entry, including on short inputs. -/
theorem recover (a : C → R) (units : ∀ u v, u≠v → IsUnit (a u-a v))
    (B : Form R X) (x y : K → X) (ok : Finset (K → C))
    (many : 2*Fintype.card (K → C)<ok.card*Fintype.card C)
    (eq : ∀ t ∈ ok, value B x (a ∘ t)=value B y (a ∘ t)) (i : K) :
    B (x i) (x i)=B (y i) (y i) ∧ row B x i=row B y i := by
  have read (t) (ht : t ∈ ok) (u) (hu : u ∈ ok) (near : Neighbor i u t) :
      response (a ∘ t) (row B x i)+(a (u i)-a (t i))*B (x i) (x i) =
        response (a ∘ t) (row B y i)+(a (u i)-a (t i))*B (y i) (y i) := by
    have off : ∀ j, j≠i → (a ∘ u) j=(a ∘ t) j := fun j hj => congrArg a (near.1 j hj)
    apply (units _ _ near.2).mul_left_cancel
    exact (step B x _ _ i off).symm.trans
      ((congrArg₂ (· - ·) (eq u hu) (eq t ht)).trans (step B y _ _ i off))
  have diag : B (x i) (x i)=B (y i) (y i) := by
    obtain ⟨t,ht,u,hu,v,hv,ut,vt,uv⟩ := triples ok many i
    apply (units _ _ uv).mul_left_cancel
    linear_combination read t ht u hu ut - read t ht v hv vt
  refine ⟨diag,?_⟩
  obtain ⟨good,hg,has⟩ := rich ok many i
  by_contra ne
  apply hg.not_ge
  apply collision_count a units ne
  intro t ht
  obtain ⟨e,u,hu,ut⟩ := has t ht
  exact add_right_cancel (by simpa only [diag] using read t e u hu ut :
    response (a ∘ t) (row B x i)+(a (u i)-a (t i))*B (y i) (y i) = _)

variable {A D : Type*}

abbrev Panel (R K : Type*) := (K → R) × (K → R)
def dotForm (R K : Type*) [CommRing R] [Fintype K] : Form R (Panel R K) :=
  LinearMap.mk₂ R (fun x y => ∑ j, x.1 j*y.2 j)
    (by intros; simp [add_mul,sum_add_distrib])
    (by intros; simp [mul_sum,mul_assoc])
    (by intros; simp [mul_add,sum_add_distrib])
    (by intros; simp [mul_sum,mul_left_comm])

section Lower
variable {L : Type*} [LinearOrder L] [Fintype L]

abbrev Pair (L : Type*) [LinearOrder L] := {p : L × L // p.2 < p.1}

def put (digit : A → R) (m : Pair L → A) (i : L) : Panel R L :=
  (fun j => if h : j < i then digit (m ⟨(i,j),h⟩) else 0,
    fun j => if i=j then 1 else 0)

/--
id: F2509
from: [I0362, F2504, F2508, E02658]
keywords: [strict triangle, dot product, independent digits, zero diagonal]

A known indicator panel allows independent short words in
all cross terms even when every diagonal is fixed to zero. -/
theorem triangle (digit : A → R) (m : Pair L → A) :
    (∀ i, dotForm R L (put digit m i) (put digit m i)=0) ∧
      ∀ p : Pair L, row (dotForm R L) (put digit m) p.val.1 p.val.2=digit (m p) := by
  have entry (i j : L) : dotForm R L (put digit m i) (put digit m j) =
      (put digit m i).1 j := by
    change (∑ k, (put digit m i).1 k*(if j=k then 1 else 0)) = _
    simp [mul_ite]
  constructor
  · intro i
    rw [entry]
    simp [put]
  rintro ⟨⟨i,j⟩,h⟩
  change j < i at h
  rw [row,entry,entry]
  simp [put,h,not_lt.mpr h.le]

/--
id: F2510
from: [I0362, F0009, F0011, F2508, F2509, E02658]
keywords: [retained state, resampling, independent short digits, cross terms, lower bound]

Count all prover state used to answer a common draw. Even
input-dependent good sets suffice when each two overlap enough. -/
theorem states [DecidableEq C] [Fintype A] [Fintype D] (digit : A → R) (inj : Injective digit)
    (a : C → R) (units : ∀ u v, u≠v → IsUnit (a u-a v))
    (store : (Pair L → A) → D) (answer : D → (L → C) → R)
    (good : (Pair L → A) → Finset (L → C))
    (many : ∀ m n, 2*Fintype.card (L → C) < (good m ∩ good n).card*Fintype.card C)
    (ok : ∀ m t, t ∈ good m →
      answer (store m) t=value (dotForm R L) (put digit m) (a ∘ t)) :
    Fintype.card A ^ Fintype.card (Pair L) ≤ Fintype.card D := by
  classical
  have same : Injective store := by
    intro m n eq
    have hit : ∀ t ∈ good m ∩ good n, value (dotForm R L) (put digit m) (a ∘ t)=
        value (dotForm R L) (put digit n) (a ∘ t) := by
      intro t ht
      rw [← ok m t (mem_inter.mp ht).1,← ok n t (mem_inter.mp ht).2,eq]
    funext p
    apply inj
    rw [← (triangle digit m).2 p,← (triangle digit n).2 p]
    exact congrFun (recover a units _ _ _ _ (many m n) hit p.val.1).2 p.val.2
  simpa only [Fintype.card_fun] using Fintype.card_le_of_injective store same

end Lower
end
end Akita.QuadraticState
