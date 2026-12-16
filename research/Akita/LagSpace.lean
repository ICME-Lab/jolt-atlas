import Akita.BandRank
import Akita.TwistedChannels

/-! I0389. Attainable polynomials for a fixed scalar mask. -/
namespace Akita.LagSpace
open Finset Polynomial Module
noncomputable section
variable {F J : Type*} [Field F] [Fintype J] {d t : ℕ} {f : J → F[X]}

def possible (f : J → F[X]) (d : ℕ) (p : F[X]) : Prop :=
  ∃ w : J → F[X], (∀ j, (w j).natDegree < d) ∧ ∑ j, w j * f j = p

def multiples (h : F[X]) (n : ℕ) :=
  (LinearMap.mulLeft F h).comp (degreeLT F n).subtype

/--
id: F2646
from: [I0389, F2618, E02753]
keywords: [scalar mask, channel blocks, polynomial coefficients, lag]

The lag at each exponent is the coefficient of a sum of products.
The mask uses reversed indices. -/
theorem coefficient {D : ℕ} (w x : Fin (D+1) → J → F) (l : Fin (2*D+1)) :
    (∑ j, (∑ k, C (w k j) * X^k.val) *
      (∑ i, C (x i j) * X^(D-i.val))).coeff l.val =
      ∑ i, ∑ k, if l = TwistedChannels.index i k then ∑ j, w k j*x i j else 0 := by
  simp only [mul_sum,sum_mul,finset_sum_coeff]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun k _ => ?_
  have step (j : J) :
      C (w k j) * X^k.val * (C (x i j) * X^(D-i.val)) =
      C (w k j*x i j) * X^(D-i.val+k.val) := by rw [map_mul,pow_add]; ring
  simp only [step,coeff_C_mul_X_pow,TwistedChannels.index,Fin.ext_iff]
  split <;> simp_all

/--
id: F2647
from: [I0389, F2646, E02753]
keywords: [lag, polynomial degree, convolution support]

The length depends on the maximum mask degree. -/
theorem bound (lt : t < d) (mx : ∀ j, (f j).natDegree ≤ t)
    (w : J → F[X]) (lo : ∀ j, (w j).natDegree < d) :
    (∑ j, w j * f j).natDegree < d+t := by
  suffices (∑ j, w j * f j).natDegree ≤ d+t-1 by omega
  refine natDegree_sum_le_of_forall_le _ _ fun j _ => natDegree_mul_le.trans ?_
  have := lo j
  have := mx j
  omega

/--
id: F2648
from: [I0389, F2647, E02753]
keywords: [Bézout, ideal, bounded degree, polynomial remainder, lag]

One maximum-degree mask suffices to reduce any ideal representation
to one with coefficients of degree below the number of blocks. -/
theorem bounded_span (i : J) (ne : f i ≠ 0) (deg : (f i).natDegree = t)
    (lt : t < d) (mx : ∀ j, (f j).natDegree ≤ t) (p : F[X]) :
    possible f d p ↔ p ∈ Ideal.span (Set.range f) ∧ p.natDegree < d+t := by
  classical
  rw [Ideal.mem_span_range_iff_exists_fun]
  constructor
  · rintro ⟨w,hw,rfl⟩
    exact ⟨⟨w,rfl⟩,bound lt mx w hw⟩
  rintro ⟨⟨w,hw⟩,hp⟩
  let r := fun j => w j % f i
  let q := ∑ j, (w j / f i) * f j
  let s := ∑ j, r j * f j
  have hr (j : J) : (r j).natDegree < d := by
    by_cases h : r j = 0
    · rw [h,natDegree_zero]
      omega
    have e : (r j).natDegree < (f i).natDegree :=
      (natDegree_lt_natDegree_iff h).mpr (degree_mod_lt (w j) ne)
    omega
  have hs : s.natDegree < d+t := bound lt mx r hr
  have eq : s + f i * q = p := by
    rw [← hw]
    unfold s q r
    rw [mul_sum,← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    rw [← mul_assoc,← add_mul,EuclideanDomain.mod_add_div]
  have hq : q.natDegree < d := by
    by_cases hz : q = 0
    · rw [hz,natDegree_zero]
      omega
    have h : (f i * q).natDegree ≤ max p.natDegree s.natDegree := by
      rw [show f i * q = p - s by rw [← eq]; ring]
      exact natDegree_sub_le _ _
    rw [natDegree_mul ne hz] at h
    omega
  refine ⟨fun j => r j + if j = i then q else 0, fun j => ?_, ?_⟩
  · apply lt_of_le_of_lt (natDegree_add_le _ _)
    apply max_lt (hr j)
    split
    · exact hq
    · rw [natDegree_zero]
      omega
  · simp only [add_mul,ite_mul,zero_mul,sum_add_distrib,sum_ite_eq',mem_univ,if_true]
    rw [mul_comm q]
    exact eq

/--
id: F2649
from: [I0389, F2648, E02753]
keywords: [lag, principal ideal, common divisor, polynomial multiples]

The range of multiplication by any ideal generator with a truncated
input is exactly the attainable space. -/
theorem attainable (i : J) (ne : f i ≠ 0) (deg : (f i).natDegree = t)
    (lt : t < d) (mx : ∀ j, (f j).natDegree ≤ t)
    (h : F[X]) (gen : Ideal.span {h} = Ideal.span (Set.range f)) (p : F[X]) :
    possible f d p ↔ p ∈ LinearMap.range (multiples h (d+t-h.natDegree)) := by
  have dv : h ∣ f i := Ideal.mem_span_singleton.mp
    (by rw [gen]; exact Ideal.subset_span (Set.mem_range_self i))
  have hn : h ≠ 0 := fun z => ne (zero_dvd_iff.mp (z ▸ dv))
  have le := natDegree_le_of_dvd dv ne
  rw [bounded_span i ne deg lt mx,← gen,Ideal.mem_span_singleton,LinearMap.mem_range]
  constructor
  · rintro ⟨⟨v,rfl⟩,hp⟩
    refine ⟨⟨v,mem_degreeLT.mpr ?_⟩,rfl⟩
    by_cases hz : v = 0
    · simp [hz]
    rw [natDegree_mul hn hz] at hp
    exact (natDegree_lt_iff_degree_lt hz).mp (by omega)
  · rintro ⟨⟨v,hv⟩,rfl⟩
    refine ⟨⟨v,rfl⟩,?_⟩
    change (h*v).natDegree < d+t
    by_cases hz : v = 0
    · simp only [hz,mul_zero,natDegree_zero]
      omega
    have := (natDegree_lt_iff_degree_lt hz).mpr (mem_degreeLT.mp hv)
    rw [natDegree_mul hn hz]
    omega

/--
id: F2650
from: [I0389, F2649, E02753]
keywords: [lag, dimension, gcd, truncated polynomial, mask space]

A nonzero mask gives a space of dimension d+t minus the gcd degree. -/
theorem dimension (i : J) (ne : f i ≠ 0) (deg : (f i).natDegree = t)
    (lt : t < d) (mx : ∀ j, (f j).natDegree ≤ t) :
    ∃ h : F[X], Ideal.span {h} = Ideal.span (Set.range f) ∧
      ∃ Z : Submodule F F[X], (∀ p, possible f d p ↔ p ∈ Z) ∧
        finrank F Z = d+t-h.natDegree := by
  let h := Submodule.IsPrincipal.generator (Ideal.span (Set.range f))
  have gen : Ideal.span {h} = Ideal.span (Set.range f) := Ideal.span_singleton_generator _
  have dv : h ∣ f i := Ideal.mem_span_singleton.mp
    (by rw [gen]; exact Ideal.subset_span (Set.mem_range_self i))
  have hn : h ≠ 0 := fun z => ne (zero_dvd_iff.mp (z ▸ dv))
  let n := d+t-h.natDegree
  have inj : Function.Injective (multiples h n) :=
    fun _ _ e => Subtype.ext (mul_left_cancel₀ hn e)
  refine ⟨h,gen,LinearMap.range (multiples h n),attainable i ne deg lt mx h gen,?_⟩
  rw [LinearMap.finrank_range_of_inj inj,(degreeLTEquiv F n).finrank_eq,
    finrank_pi,Fintype.card_fin]

end
end Akita.LagSpace
