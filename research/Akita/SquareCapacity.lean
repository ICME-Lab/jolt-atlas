import Akita.SquareSplit

/-! I0710. A total degree bound for projectively distinct divisors
of a common square in any number of variables. -/
namespace Akita.SquareCapacity
open Finset MvPolynomial SignedCount
variable {I F σ : Type*} [Field F]

def separate (u : I → MvPolynomial σ F) :=
  ∀ i j t, u i=C t*u j → i=j

variable [Fintype I]

/--
id: F5233
from: [I0282, I0710, F1918, E05055]
keywords: [constant polynomial, projective separation, dimension one]

Any separated family of nonzero constants has size at most one.
-/
theorem constants (u : I → MvPolynomial σ F) (distinct : separate u)
    (nz : ∀ i, u i≠0) (short : ∀ i, (u i).totalDegree=0) :
    Fintype.card I≤1 := by
  apply Fintype.card_le_one_iff.mpr
  intro i j
  have c (k : I) := totalDegree_eq_zero_iff_eq_C.mp (short k)
  have ne : (u j).coeff 0≠0 := by
    intro e
    exact nz j ((c j).trans (by rw [e,map_zero]))
  apply distinct i j ((u i).coeff 0/(u j).coeff 0)
  calc
    _ = C ((u i).coeff 0) := c i
    _ = C ((u i).coeff 0/(u j).coeff 0)*C ((u j).coeff 0) := by
      rw [← map_mul,div_mul_cancel₀ _ ne]
    _ = _ := congrArg (C ((u i).coeff 0/(u j).coeff 0)*·) (c j).symm

/--
id: F5234
from: [I0710, F5227, F5233, E05055]
keywords: [unit centre, reflected divisors, exhausted budget, constant branch]

A unit centre or zero budget always closes the induction.
-/
theorem base (m : MvPolynomial σ F) (hm : m≠0) (u v : I → MvPolynomial σ F)
    (distinct : separate u) (sq : ∀ i, u i*v i=m^2) (d : ℕ) (j : ℤ)
    (hu : ∀ i, ((u i).totalDegree:ℤ)≤d+j) (hv : ∀ i, ((v i).totalDegree:ℤ)≤d-j)
    (stop : IsUnit m ∨ d=0) : Fintype.card I≤ways d j := by
  cases isEmpty_or_nonempty I with
  | inl e => simp
  | inr ne =>
    obtain ⟨i⟩ := ne
    have a := hu i
    have b := hv i
    refine le_trans (constants u distinct ?_ ?_) (pos d j (by omega) (by omega))
    · intro k
      exact left_ne_zero_of_mul (show u k*v k≠0 by rw [sq]; exact pow_ne_zero _ hm)
    · intro k
      rcases stop with unit|e
      · have dv : u k ∣ (1 : MvPolynomial σ F) :=
          dvd_trans (show u k ∣ m^2 from ⟨v k,(sq k).symm⟩) (unit.pow 2).dvd
        simpa using totalDegree_le_of_dvd_of_isDomain dv one_ne_zero
      · have := hu k
        omega

/--
id: F5235
from: [I0282, I0710, F1918, F5225, F5232, F5234, E05053, E05055]
keywords: [square divisors, total degree budget, central trinomial bound, number of variables]

At budgets d+j and d−j the number of projective classes is at most
the signed ternary population at offset j. No variable count occurs.
-/
theorem bound (m : MvPolynomial σ F) (hm : m≠0) (u v : I → MvPolynomial σ F)
    (distinct : separate u) (sq : ∀ i, u i*v i=m^2) (d : ℕ) (j : ℤ)
    (hu : ∀ i, ((u i).totalDegree:ℤ)≤d+j) (hv : ∀ i, ((v i).totalDegree:ℤ)≤d-j) :
    Fintype.card I≤ways d j := by
  classical
  induction d generalizing I m j with
  | zero => exact base m hm u v distinct sq 0 j hu hv (.inr rfl)
  | succ d ih =>
    by_cases unit : IsUnit m
    · exact base m hm u v distinct sq _ j hu hv (.inl unit)
    obtain ⟨p,hp,l,rfl⟩ := WfDvdMonoid.exists_irreducible_factor unit hm
    have pr := UniqueFactorizationMonoid.irreducible_iff_prime.mp hp
    have nz := right_ne_zero_of_mul hm
    push_cast at hu hv
    choose b x y h using fun i => SquareSplit.step p l (u i) (v i) pr nz
      (sq i) d j (hu i) (hv i)
    have block (z : Fin 3) :
        Fintype.card {i : I // b i=z}≤ways d (j+1-z.val) := by
      refine ih l nz (fun i => x i.val) (fun i => y i.val) ?_
        (fun i => (h i.val).2.1) _ ?_ ?_
      · intro i k t eq
        change x i.val=C t*x k.val at eq
        apply Subtype.ext
        apply distinct i.val k.val t
        rw [(h i.val).1,(h k.val).1,i.property,k.property,eq,mul_left_comm]
      · intro i
        simpa only [i.property] using (h i.val).2.2.1
      · intro i
        simpa only [i.property] using (h i.val).2.2.2
    rw [← Fintype.card_congr (Equiv.sigmaFiberEquiv b),Fintype.card_sigma]
    refine (sum_le_sum fun z _ => block z).trans ?_
    rw [Fin.sum_univ_three,ways]
    norm_num
    all_goals ring_nf
    all_goals omega

end Akita.SquareCapacity
