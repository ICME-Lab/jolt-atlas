import Akita.RationalAlternative

/-! I0331. A common pair of marginals exactly characterizes the
obstructions to scalar channel potentials with rational coefficients. -/
namespace Akita.AxisCouplings
open Finset RationalAlternative
noncomputable section
variable {I J A : Type} [Fintype I] [Fintype J] [Fintype A]

def axes (c : A → I → J → ℚ) (t : I → ℚ) (u : J → ℚ) : Prop :=
  ∃ (f : A → I → ℚ) (g : A → J → ℚ),
    (∀ i, ∑ a, f a i ≤ t i) ∧ (∀ j, ∑ a, g a j ≤ u j) ∧
      ∀ a i j, c a i j ≤ f a i+g a j

def fits (c : A → I → J → ℚ) (t : I → ℚ) (u : J → ℚ) : Prop :=
  ∀ (p : I → ℚ) (q : J → ℚ) (w : A → I → J → ℚ),
    (∀ i, 0 ≤ p i) → (∀ j, 0 ≤ q j) → (∀ a i j, 0 ≤ w a i j) →
    (∀ a i, ∑ j, w a i j=p i) → (∀ a j, ∑ i, w a i j=q j) →
    ∑ a, ∑ i, ∑ j, w a i j*c a i j ≤ (∑ i, p i*t i) + ∑ j, q j*u j

/--
id: F2331
from: [I0331, F2323, E02556]
keywords: [dual potentials, coupling, marginal obstruction, rational weights]

Any choice of local bounds implies the shared-marginal test for
every nonnegative rational family of channel couplings.
-/
theorem necessary (c : A → I → J → ℚ) (t : I → ℚ) (u : J → ℚ)
    (h : axes c t u) : fits c t u := by
  obtain ⟨f,g,left,right,pair⟩ := h
  intro p q w hp hq hw row col
  have each : ∀ a, ∑ i, ∑ j, w a i j*c a i j ≤
      (∑ i, p i*f a i)+∑ j, q j*g a j := by
    intro a
    have bound := sum_le_sum (s:=univ) fun i _ => sum_le_sum (s:=univ) fun j _ =>
      mul_le_mul_of_nonneg_left (pair a i j) (hw a i j)
    apply bound.trans
    simp only [mul_add,sum_add_distrib]
    apply add_le_add
    · simp_rw [← sum_mul,row]
      exact le_rfl
    · rw [sum_comm]
      simp_rw [← sum_mul,col]
      exact le_rfl
  apply (sum_le_sum (s:=univ) (fun a _ => each a)).trans
  rw [sum_add_distrib]
  apply add_le_add
  · rw [sum_comm]
    simp_rw [← mul_sum]
    exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (left i) (hp i)
  · rw [sum_comm]
    simp_rw [← mul_sum]
    exact sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (right j) (hq j)

abbrev Row (A I J : Type) := I ⊕ J ⊕ (A × I × J)
abbrev Col (A I J : Type) := (A × I) ⊕ (A × J)

def rhs (c : A → I → J → ℚ) (t : I → ℚ) (u : J → ℚ) : Row A I J → ℚ
  | .inl i => t i
  | .inr (.inl j) => u j
  | .inr (.inr (a,i,j)) => -c a i j

variable [DecidableEq A] [DecidableEq I] [DecidableEq J]
def coeff : Row A I J → Col A I J → ℚ
  | .inl i, .inl (_,k) => if i=k then 1 else 0
  | .inl _, .inr _ => 0
  | .inr (.inl _), .inl _ => 0
  | .inr (.inl j), .inr (_,k) => if j=k then 1 else 0
  | .inr (.inr (a,i,_)), .inl (b,k) => if a=b ∧ i=k then -1 else 0
  | .inr (.inr (a,_,j)), .inr (b,k) => if a=b ∧ j=k then -1 else 0

private theorem cancels (w : Row A I J → ℚ)
    (hz : ∀ v : Col A I J, ∑ r, w r*coeff r v=0) :
    (∀ a i, ∑ j, w (.inr (.inr (a,i,j)))=w (.inl i)) ∧
    (∀ a j, ∑ i, w (.inr (.inr (a,i,j)))=w (.inr (.inl j))) := by
  constructor
  · intro a i
    have h := hz (.inl (a,i))
    simp [Fintype.sum_sum_type,Fintype.sum_prod_type,coeff,ite_and,
      mul_ite,sum_ite_irrel] at h
    rw [sum_comm] at h
    simp [sum_neg_distrib] at h
    linarith
  · intro a j
    have h := hz (.inr (a,j))
    simp [Fintype.sum_sum_type,Fintype.sum_prod_type,coeff,ite_and,
      mul_ite,sum_ite_irrel,sum_neg_distrib] at h
    linarith

omit [DecidableEq A] [DecidableEq I] [DecidableEq J] in
/--
id: F2332
from: [I0331, F2329, E02556]
keywords: [rational converse, common marginals, channel costs, transport duality]

The absence of a violating coupling suffices for simultaneous
axis potentials, regardless of the finite channel costs.
-/
theorem sufficient (c : A → I → J → ℚ) (t : I → ℚ) (u : J → ℚ)
    (h : fits c t u) : axes c t u := by
  classical
  have ok : clean univ coeff (rhs c t u) := by
    intro w hw hz
    obtain ⟨r,s⟩ := cancels w (fun v => hz v (mem_univ v))
    have test := h (fun i => w (.inl i)) (fun j => w (.inr (.inl j)))
      (fun a i j => w (.inr (.inr (a,i,j)))) (fun _ => hw _) (fun _ => hw _)
      (fun _ _ _ => hw _) r s
    simp only [Fintype.sum_sum_type,Fintype.sum_prod_type,rhs,mul_neg,sum_neg_distrib]
    linarith
  obtain ⟨z,hz⟩ := feasible _ _ _ ok
  refine ⟨fun a i => z (.inl (a,i)),fun a j => z (.inr (a,j)),?_,?_,?_⟩
  · intro i
    simpa [Fintype.sum_sum_type,Fintype.sum_prod_type,coeff,rhs,mul_ite] using hz (.inl i)
  · intro j
    simpa [Fintype.sum_sum_type,Fintype.sum_prod_type,coeff,rhs,mul_ite] using hz (.inr (.inl j))
  · intro a i j
    have eq := hz (.inr (.inr (a,i,j)))
    simp [Fintype.sum_sum_type,Fintype.sum_prod_type,coeff,rhs,mul_ite,ite_and,sum_ite_irrel] at eq
    linarith

omit [DecidableEq A] [DecidableEq I] [DecidableEq J] in
/--
id: F2333
from: [I0331, F2331, F2332, E02556]
keywords: [exact criterion, axis potentials, obstruction, finite alphabet]

Feasibility of a rational certificate is equivalent to the
shared-marginal inequalities.
-/
theorem criterion (c : A → I → J → ℚ) (t : I → ℚ) (u : J → ℚ) :
    axes c t u ↔ fits c t u := ⟨necessary c t u,sufficient c t u⟩

omit [DecidableEq A] [DecidableEq I] [DecidableEq J] [Fintype A] in
/--
id: F2334
from: [I0331, F2333, E02556]
keywords: [repeated symbols, alphabet potentials, minimum, lookup table]

On a repeated scalar input use a position attaining the smallest
potential at that value. This does not increase any axis sum.
-/
theorem reduce {X : Type} (x : A → I → X) (f : A → I → ℚ) :
    ∃ g : A → X → ℚ, (∀ a i, g a (x a i) ≤ f a i) ∧
      ∀ a i, ∃ j, x a j=x a i ∧ g a (x a i)=f a j := by
  classical
  let D (a : A) (v : X) : Finset I := {j | x a j=v}
  have best : ∀ a v, ∃ z : ℚ, ∀ i, x a i=v → z ≤ f a i ∧
      ∃ j, x a j=v ∧ z=f a j := by
    intro a v
    by_cases h : (D a v).Nonempty
    · obtain ⟨j,hj,lo⟩ := exists_min_image _ (f a) h
      exact ⟨f a j,fun i hi => ⟨lo i (by simp [D,hi]),j,(mem_filter.mp hj).2,rfl⟩⟩
    · exact ⟨0,fun i hi => (h ⟨i,by simp [D,hi]⟩).elim⟩
  choose g hg using best
  exact ⟨g,fun a i => (hg a _ i rfl).1,fun a i => (hg a _ i rfl).2⟩

end
end Akita.AxisCouplings
