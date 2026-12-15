import Akita.DiagonalRouter
import Mathlib.Algebra.Order.Antidiag.FinsuppEquiv
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

/-! I0282. Capacity of address representations supporting arbitrary
public reads after the address is fixed. Count cross terms separately. -/
namespace Akita.SelectorSize
open Module Finset
noncomputable section
variable {F I A : Type*} [Field F] [Fintype I] [Fintype A] {m d p : ℕ}

/--
id: F1917
from: [I0282, F1891, E02309, E02310]
keywords: [evaluation rank, address, coefficient space, redundancy]

All prescribed address reads must lie in the image of the
coefficient map. Any relation on the rows consumes a dimension. -/
theorem budget (T : (I → F) →ₗ[F] (A → F)) (h : Function.Surjective T) :
    Fintype.card A + finrank F (LinearMap.ker T) = Fintype.card I := by
  have e := T.finrank_range_add_finrank_ker
  rw [LinearMap.range_eq_top.mpr h,finrank_top,finrank_pi,finrank_pi] at e
  exact e

abbrev Powers (m d : ℕ) := ↥((univ : Finset (Fin (m+1))).finsuppAntidiag d)

/--
id: F1918
from: [I0282, F1917, E02309]
keywords: [total degree, monomial count, homogenization, simplex]

Index all degree-at-most-d monomials by padding the exponent of
the constant coordinate to total d. -/
theorem allPowers (T : (Powers m d → F) →ₗ[F] (A → F)) (h : Function.Surjective T) :
    Fintype.card A + finrank F (LinearMap.ker T) = (m+d).choose d := by
  rw [budget T h]
  unfold Powers
  rw [Fintype.card_coe,card_finsuppAntidiag_nat_eq_choose,card_univ,Fintype.card_fin,
    show m+1+d-1=m+d by omega]

/--
id: F1919
from: [I0282, F1917, E02310]
keywords: [additive polynomial, packed plane, univariate read, dimension bound]

The constant and d powers of each cell suffice for all additive
reads. A nonzero row relation among them costs at least one. -/
theorem packed (T : (Option (Fin m × Fin d) → F) →ₗ[F] (A → F))
    (h : Function.Surjective T)
    (q : Option (Fin m × Fin d) → F) (nz : q ≠ 0) (e : T q=0) :
    Fintype.card A ≤ m*d := by
  have b := budget T h
  rw [Fintype.card_option,Fintype.card_prod,Fintype.card_fin,Fintype.card_fin] at b
  have c : 1 ≤ finrank F (LinearMap.ker T) := by
    apply Submodule.one_le_finrank_iff.mpr
    intro hg
    have t := LinearMap.mem_ker.mpr e
    rw [hg] at t
    exact nz (by simpa using t)
  omega

def falling (x : F) (k : ℕ) : F := ∏ i ∈ range k, (x-i)

/--
id: F1920
from: [I0282, E02309]
keywords: [small alphabet, vanishing polynomial, barycentric coordinate, membership]

All coordinate values, including the implicit coordinate, are
nonnegative integers with sum d. No lift of a PCS limb is assumed. -/
theorem legal [CharP F p] (x : I → F) (small : Fintype.card I*d < p) (hd : d<p)
    (h : ∀ i, falling (x i) (d+1) = 0) (mass : ∑ i, x i = (d : F)) :
    ∃ f : I → ℕ, (∑ i, f i)=d ∧ ∀ i, f i ≤ d ∧ x i=(f i : F) := by
  have lift (i : I) : ∃ a : ℕ, a ≤ d ∧ x i=(a : F) := by
    obtain ⟨a,ha,ea⟩ := prod_eq_zero_iff.mp (show ∏ j ∈ range (d+1), (x i-j) = 0 from h i)
    exact ⟨a,Nat.lt_succ_iff.mp (mem_range.mp ha),sub_eq_zero.mp ea⟩
  choose f hf using lift
  have ub : ∑ i, f i ≤ Fintype.card I*d := by
    simpa using (sum_le_sum (s:=univ) (g:=fun _ => d) (fun i _ => (hf i).1))
  refine ⟨f,?_,hf⟩
  apply CharP.natCast_injOn_Iio F p (lt_of_le_of_lt ub small) hd
  rw [Nat.cast_sum,← mass]
  exact sum_congr rfl fun i _ => (hf i).2.symm

/--
id: F1921
from: [I0282, E02309]
keywords: [falling factorial, interpolation, characteristic]

All diagonal denominators of the simplex basis are nonzero. -/
theorem regular [CharP F p] (k : ℕ) (hk : k < p) :
    falling (k : F) k ≠ 0 := by
  intro e
  obtain ⟨j,hj,ej⟩ := prod_eq_zero_iff.mp (show ∏ i ∈ range k, ((k : F)-i)=0 from e)
  have lt := mem_range.mp hj
  exact lt.ne (CharP.natCast_injOn_Iio F p (lt.trans hk) hk (sub_eq_zero.mp ej).symm)

/--
id: F1922
from: [I0282, F1921, E02309]
keywords: [simplex lattice, binomial interpolation, Kronecker delta]

At an accepted node the product of falling-factorial ratios
selects precisely that node. Its numerator degree sums to d. -/
theorem simplex [CharP F p] [DecidableEq I] (u v : I → ℕ) (hu : ∑ i, u i = d)
    (hv : ∑ i, v i = d) (hd : d<p) :
    (∏ i, falling (v i : F) (u i) / falling (u i : F) (u i)) =
      if v=u then 1 else 0 := by
  split_ifs with e
  · subst v
    apply prod_eq_one
    intro i _
    have le : u i ≤ d := hu ▸ single_le_sum (f:=u) (fun _ _ => Nat.zero_le _) (mem_univ i)
    exact div_self (regular _ (lt_of_le_of_lt le hd))
  have t : ∃ i, v i < u i := by
    by_contra! h
    obtain ⟨i,hi⟩ := Function.ne_iff.mp e
    have f : ∑ i, u i < ∑ i, v i := sum_lt_sum (fun j _ => h j)
      ⟨i,mem_univ i,lt_of_le_of_ne (h i) hi.symm⟩
    omega
  obtain ⟨i,hi⟩ := t
  apply prod_eq_zero (mem_univ i)
  rw [show falling (v i : F) (u i)=0 from prod_eq_zero (mem_range.mpr hi) (sub_self _),zero_div]

omit [Fintype I] in
/--
id: F1923
from: [I0282, E02309]
keywords: [constant weight, binary code, membership product]

A product over d marked positions tests equality for binary
supports of the same size. -/
theorem support [DecidableEq I] (u v : Finset I) (h : u.card=v.card) :
    (∏ i ∈ u, if i∈v then (1:F) else 0) = if v=u then 1 else 0 := by
  split_ifs with e
  · subst v
    exact prod_eq_one fun i hi => if_pos hi
  have ne : ¬ u ⊆ v := fun l => e (eq_of_subset_of_card_le l h.ge).symm
  obtain ⟨i,hi,hj⟩ := not_subset.mp ne
  exact prod_eq_zero hi (if_neg hj)

variable [DecidableEq F]

def indicator (s : Finset F) (z x : F) := ∏ y ∈ s.erase z, (x-y)/(z-y)

/--
id: F1924
from: [I0282, E02310]
keywords: [univariate interpolation, cell value, arbitrary alphabet]

The local indicator uses at most d factors for a cell with d
possible labels and one empty symbol. -/
theorem symbol (s : Finset F) (z x : F) (hx : x∈s) :
    indicator s z x = if x=z then 1 else 0 := by
  unfold indicator
  split_ifs with e
  · subst x
    exact prod_eq_one fun y hy => div_self (sub_ne_zero.mpr (mem_erase.mp hy).1.symm)
  exact prod_eq_zero (mem_erase.mpr ⟨e,hx⟩) (by rw [sub_self,zero_div])

/--
id: F1925
from: [I0282, F1861, F1924, E02310]
keywords: [signed selector, nonzero count, unique address, packed read]

After range checks exactly one cell must hold a label. The count
itself uses the same univariate basis as any later projected read. -/
theorem unique [CharP F p] (s : Finset F) (x : I → F)
    (hp : 1<p) (hi : Fintype.card I<p) (hx : ∀ i, x i∈s)
    (mass : ∑ i, (1-indicator s 0 (x i))=1) :
    ∃ j, x j ≠ 0 ∧ ∀ i, x i ≠ 0 → i=j := by
  have h : (((univ.filter fun i => x i ≠ 0).card : ℕ) : F)=1 := by
    calc
      _ = ∑ _j ∈ univ.filter (fun i => x i ≠ 0), (1:F) := by simp
      _ = ∑ i, (1-indicator s 0 (x i)) := by
        rw [sum_filter]
        apply sum_congr rfl
        intro i _
        rw [symbol s 0 _ (hx i)]
        by_cases e : x i=0 <;> simp [e]
      _ = 1 := mass
  obtain ⟨j,_,nj,_,only⟩ := MarkedMaximum.anchor (p:=p) hp univ
    (by simpa using hi) (fun i => x i≠0) (fun _ => (0:F)) 0 h (by simp)
  exact ⟨j,nj,fun i e => only i (mem_univ i) e⟩

/--
id: F1926
from: [I0282, F1924, F1925, E02310]
keywords: [additive decoding, univariate cell, single evaluation]

A full projection is a sum of separate functions of single
cells, even when the coefficients depend on two indices. -/
theorem project (s : Finset F) (x : I → F) (z : I → F → F) (j : I)
    (hx : ∀ i, x i∈s) (hj : x j≠0) (only : ∀ i, x i≠0 → i=j) :
    (∑ i, ∑ a ∈ s.erase 0, z i a * indicator s a (x i)) = z j (x j) := by
  classical
  rw [sum_eq_single_of_mem j (mem_univ _)]
  · rw [sum_eq_single_of_mem (x j) (mem_erase.mpr ⟨hj,hx j⟩)]
    · rw [symbol _ _ _ (hx j),if_pos rfl,mul_one]
    · intro a _ ne
      rw [symbol _ _ _ (hx j),if_neg ne.symm,mul_zero]
  · intro i _ ne
    apply sum_eq_zero
    intro a ha
    have bad : x i ≠ a := fun e => ne (only i (by rw [e]; exact (mem_erase.mp ha).1))
    rw [symbol _ _ _ (hx i),if_neg bad,mul_zero]

/--
id: F1927
from: [I0282, F1924, E02310]
keywords: [ternary encoding, signed digit, quadratic projection]

Using the two signs expands a selector to twice as many labels
as cells. The cubic test imposes support in zero and both signs. -/
theorem ternary (x a b : F) (h : x*(x^2-1)=0) :
    (x=0 ∨ x=1 ∨ x= -1) ∧
    (a+b)*x^2+(a-b)*x=if x=0 then 0 else if x=1 then 2*a else 2*b := by
  have e : x=0 ∨ x=1 ∨ x= -1 := by
    rcases mul_eq_zero.mp h with t|t
    · exact Or.inl t
    have z : (x-1)*(x+1)=0 := by linear_combination t
    rcases mul_eq_zero.mp z with g|g
    · exact Or.inr (Or.inl (sub_eq_zero.mp g))
    · exact Or.inr (Or.inr (eq_neg_of_add_eq_zero_left g))
  refine ⟨e,?_⟩
  split_ifs with l u
  · rw [l]; ring
  · rw [u]; ring
  · have := ((e.resolve_left l).resolve_left u)
    rw [this]; ring

/--
id: F1928
from: [I0282, F1918, F1919, E02309, E02310]
keywords: [degree two, selector size, signed cells, bit count]

For 128 labels compare unrestricted quadratic reads, fixed
weight two and additive quadratic reads with one relation. -/
theorem concrete :
    Nat.choose (14+2) 2 < 128 ∧ Nat.choose (15+2) 2 = 136 ∧ Nat.choose (16+1) 2 = 136 ∧
    63*2 < 128 ∧ 64*2 = 128 := by decide

end
end Akita.SelectorSize
