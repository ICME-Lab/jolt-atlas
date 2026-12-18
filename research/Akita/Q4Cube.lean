import Akita.Q4Checks
import Akita.CommonSquares

/-! I0786. Scalar functions with a degree bound at every cut. -/
namespace Akita.Q4Cube
open Finset RowCheck Suffix Polynomial EntryPrices
noncomputable section
variable {F : Type} [Field F] {d e n : ℕ}

abbrev Fn (F : Type) (n : ℕ) := V F n → F
def fix (f : Fn F (n+1)) (x : F) : Fn F n := fun v => f (Fin.cons x v)
def Univariate (d : ℕ) (g : F → F) := ∃ p : F[X], p.natDegree≤d ∧ ∀ a, p.eval a=g a
def Low (d : ℕ) : (n : ℕ) → Fn F n → Prop
  | 0,_ => True
  | k+1,f => (∀ v : V F k, Univariate d fun x => fix f x v) ∧
      ∀ x, Low d k (fix f x)

def corner (i : Row n) : V F n := fun j => if i j then 1 else 0
def total (f : Fn F n) := ∑ i, f (corner i)
def weighted (x : V F n) (f : Fn F n) := ∑ i, eqWeight x i * f (corner i)

variable {f g : Fn F n}

/--
id: F5942
from: [I0786, E05550]
keywords: [constant, coordinate degree, terminal]

A constant stays constant under all partial evaluations.
-/
theorem constant (c : F) : Low 0 n (fun _ => c) := by
  induction n with
  | zero => trivial
  | succ n ih =>
    rw [Low]
    exact ⟨fun _ => ⟨C c,by simp,fun _ => eval_C⟩,fun _ => ih⟩

/--
id: F5943
from: [I0786, E05550]
keywords: [coordinate degree, monotonicity, partial evaluation]

Widen the degree bound without changing the function.
-/
theorem Low.mono (a : Low d n f) (h : d≤e) : Low e n f := by
  induction n with
  | zero => trivial
  | succ n ih =>
    rw [Low] at a ⊢
    refine ⟨fun v => ?_,fun x => ih (a.2 x)⟩
    obtain ⟨p,b,w⟩ := a.1 v
    exact ⟨p,b.trans h,w⟩

/--
id: F5944
from: [I0786, E05550]
keywords: [sum, independent terms, coordinate degree]

Adding a second term with the same bound does not increase it.
-/
theorem Low.add (a : Low d n f) (b : Low d n g) :
    Low d n (fun x => f x+g x) := by
  induction n with
  | zero => trivial
  | succ n ih =>
    rw [Low] at a b ⊢
    refine ⟨fun v => ?_,fun x => ih (a.2 x) (b.2 x)⟩
    obtain ⟨p,l,r⟩ := a.1 v
    obtain ⟨q,u,w⟩ := b.1 v
    exact ⟨p+q,(natDegree_add_le ..).trans (max_le l u),fun x => by rw [eval_add,r,w]; rfl⟩

/--
id: F5945
from: [I0786, E05550]
keywords: [product, degree, factors, partial evaluation]

Factors evaluated on common inputs add their individual degrees.
-/
theorem Low.mul (a : Low d n f) (b : Low e n g) :
    Low (d+e) n (fun x => f x*g x) := by
  induction n with
  | zero => trivial
  | succ n ih =>
    rw [Low] at a b ⊢
    refine ⟨fun v => ?_,fun x => ih (a.2 x) (b.2 x)⟩
    obtain ⟨p,l,r⟩ := a.1 v
    obtain ⟨q,u,w⟩ := b.1 v
    exact ⟨p*q,natDegree_mul_le.trans (Nat.add_le_add l u),fun x => by rw [eval_mul,r,w]; rfl⟩

/--
id: F5946
from: [I0786, F5942, F5943, F5944]
keywords: [arbitrary sum, coordinate degree, number of terms]

A fixed collection of products may be accumulated at the largest
degree among its terms.
-/
theorem sumLow {I : Type*} (s : Finset I) (h : I → Fn F n)
    (a : ∀ i ∈ s, Low d n (h i)) : Low d n (fun x => ∑ i ∈ s, h i x) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (constant (n:=n) (0:F)).mono (Nat.zero_le d)
  | @insert i s hi ih =>
    simp only [sum_insert hi]
    exact (a _ (mem_insert_self _ _)).add (ih fun j hj => a _ (mem_insert_of_mem hj))

/--
id: F5947
from: [I0786, F2493]
keywords: [multilinear extension, coordinate degree one, adaptive prefix, Boolean cube]

Restricting the first coordinate of a projected table gives the
projection of a new, linearly combined table on the remaining cube.
-/
theorem mle (a : Row n → F) : Low 1 n (project a) := by
  induction n with
  | zero => trivial
  | succ n ih =>
    rw [Low]
    constructor
    · intro v
      let u := project (CommonSquares.plane a false) v
      let w := project (CommonSquares.plane a true) v
      refine ⟨C u+X*C (w-u),by compute_degree!,fun x => ?_⟩
      simp [fix,CommonSquares.point,u,w,LowProjection.mix]
    · intro x
      let b (i : Row n) := LowProjection.mix x
        (CommonSquares.plane a false i) (CommonSquares.plane a true i)
      have e : fix (project a) x=project b := by
        funext y
        rw [fix,CommonSquares.point]
        unfold LowProjection.mix project
        rw [← sum_sub_distrib,mul_sum,← sum_add_distrib]
        exact sum_congr rfl fun i _ => by unfold b LowProjection.mix; ring
      rw [e]
      exact ih b

/--
id: F5948
from: [I0786, F0171]
keywords: [multilinear extension, Boolean evaluation, vertex]

The Boolean restriction recovers the original entry.
-/
theorem vertex (a : Row n → F) (i : Row n) : project a (corner i)=a i := by
  unfold Q4Cube.corner project
  simp [RowCheck.corner]

/--
id: F5949
from: [I0786, F5947, F5948]
keywords: [scalar product, sumcheck, genuine operands, pointwise product]

The product of the extensions has the correct Boolean sum and
coordinate degree two. Its value elsewhere is the product of the
two individual evaluations.
-/
theorem dot (a b : Row n → F) :
    Low 2 n (fun x => project a x * project b x) ∧
    total (fun x => project a x * project b x)=(∑ i, a i*b i) := by
  exact ⟨(mle a).mul (mle b),by simp [total,vertex]⟩

/--
id: F5950
from: [I0786, F2493]
keywords: [cube split, unweighted sum, low coordinate]

A Boolean sum has the ordinary two-endpoint recursion.
-/
theorem endpoints (h : Fn F (n+1)) :
    total h=total (fix h 0)+total (fix h 1) := by
  rw [total,← Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (n+1) => Bool)),
    Fintype.sum_prod_type,Fintype.sum_bool,add_comm]
  have e (b : Bool) (i : Row n) : corner (F:=F)
      ((Fin.consEquiv (fun _ : Fin (n+1) => Bool)) (b,i)) =
      Fin.cons (if b then 1 else 0) (corner i) := by
    funext j
    cases j using Fin.cases <;> simp [corner,Fin.consEquiv]
  simp only [e,Bool.false_eq_true,if_false,if_true,total,fix]

/--
id: F5951
from: [I0786, F5950]
keywords: [weighted split, endpoint recursion, old coordinate]

A weighted sum combines its two restrictions using the current old
coordinate, without dividing by either endpoint coefficient.
-/
theorem sides (h : Fn F (n+1)) (x : F) (s : V F n) :
    weighted (Fin.cons x s) h=
      (1-x)*weighted s (fix h 0)+x*weighted s (fix h 1) := by
  rw [weighted,← Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (n+1) => Bool)),
    Fintype.sum_prod_type,Fintype.sum_bool,add_comm]
  have e (b : Bool) (i : Row n) : corner (F:=F)
      ((Fin.consEquiv (fun _ : Fin (n+1) => Bool)) (b,i)) =
      Fin.cons (if b then 1 else 0) (corner i) := by
    funext j
    cases j using Fin.cases <;> simp [corner,Fin.consEquiv]
  have c (b : Bool) (i : Row n) :
      (Fin.consEquiv (fun _ : Fin (n+1) => Bool)) (b,i) = Fin.cons b i := rfl
  simp only [e]
  simp only [c,weighted,eqWeight,Fin.prod_univ_succ,Fin.cons_zero,Fin.cons_succ,
    Bool.false_eq_true,if_false,if_true,mul_sum,mul_assoc,fix]

/--
id: F5952
from: [I0786, E05550]
keywords: [true round polynomial, suffix sum, fixed weights, bounded degree]

Any fixed weighted sum over the remaining coordinates gives a true
degree-bounded round polynomial. Choose the constant weights for
ordinary sumcheck and equality weights for the inherited pair.
-/
theorem slice {h : Fn F (n+1)} (a : Low d (n+1) h) (w : Row n → F) :
    Univariate d (fun x => ∑ i, w i * fix h x (corner i)) := by
  rw [Low] at a
  choose p hp eq using a.1
  refine ⟨∑ i, C (w i)*p (corner i),
    natDegree_sum_le_of_forall_le _ _ fun i _ => natDegree_mul_le.trans ?_,fun x => ?_⟩
  · simpa using hp (corner i)
  · simp [eval_finset_sum,eq]

end
end Akita.Q4Cube
