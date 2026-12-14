import Akita.Recovery
import Mathlib.FieldTheory.Minpoly.Field
import Mathlib.LinearAlgebra.Vandermonde

/-! Matrix term in FlashProve §11.1 (TIE). M contains packed entries as
embedded into the challenge field. d = tauP, with zero weights past tau.
Only the honest computation of that term is modeled here. -/

namespace Akita.Tie
open Function Polynomial
variable {F E K T A J Q : Type*} [Field F] [Field E] [Field K] {n d : ℕ}

/--
id: F0015
from: [I0041, F0001]
keywords: [FlashProve, TIE, matrix evaluation, evaluation point reuse]

For unrestricted columns with n base-field coefficients, an evaluation
at x suffices for one at y precisely in the short-column or conjugate case.
The two evaluation fields need not be the same.
-/
theorem reuse_iff [Algebra F E] [Algebra F K] (x : E) (y : K)
    (hx : IsIntegral F x) (n : ℕ) :
    FactorsThrough (fun p : degreeLT F n => aeval y p.val)
        (fun p : degreeLT F n => aeval x p.val) ↔
      n ≤ (minpoly F x).natDegree ∨ minpoly F x = minpoly F y := by
  constructor
  · intro h
    by_cases hn : n ≤ (minpoly F x).natDegree
    · exact Or.inl hn
    right
    have hm := (natDegree_lt_iff_degree_lt (minpoly.ne_zero hx)).mp (lt_of_not_ge hn)
    apply (minpoly.eq_iff_aeval_minpoly_eq_zero hx).mpr
    exact (@h ⟨minpoly F x, mem_degreeLT.mpr hm⟩ 0
      ((minpoly.aeval F x).trans (map_zero (aeval x)).symm)).trans (map_zero _)
  · intro h p q he
    have dvd : minpoly F x ∣ p.val - q.val :=
      minpoly.dvd_iff.mpr (by rw [map_sub, sub_eq_zero]; exact he)
    rcases h with hn | hm
    · have eq : p.val - q.val = 0 := by
        by_contra hne
        have hd : (p.val - q.val).natDegree < n := (natDegree_lt_iff_degree_lt hne).mpr
          (mem_degreeLT.mp ((degreeLT F n).sub_mem p.property q.property))
        exact hd.not_ge (hn.trans (natDegree_le_of_dvd dvd hne))
      exact congrArg (aeval y) (sub_eq_zero.mp eq)
    · rw [hm] at dvd
      exact sub_eq_zero.mp ((map_sub (aeval y) p.val q.val).symm.trans
        (minpoly.dvd_iff.mp dvd))

def powers (x : E) (v : Fin n → E) : E := ∑ i, v i * x ^ i.val

private theorem separate (r : Fin n → E) (hr : Injective r) {v w : Fin n → E}
    (h : ∀ i, powers (r i) v = powers (r i) w) : v = w := by
  apply sub_eq_zero.mp
  apply Matrix.eq_zero_of_forall_index_sum_mul_pow_eq_zero hr
  intro j
  simp only [Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]
  exact sub_eq_zero.mpr (h j)

variable [Fintype J]

def probe (x : E) (w : J → E) (M : Fin n → J → E) : E :=
  ∑ j, w j * powers x (fun i => M i j)

/--
id: F0016
from: [I0041, F0004]
keywords: [FlashProve, TIE, matrix evaluation, pre-challenge recovery]

Exact answers to the possible scalar matrix queries already determine
the entire packed table if at each of n distinct row points one can vary
each column weight alone. M may range over any restricted input family.
-/
theorem before_theta_iff (M : T → Fin n → J → E) (keep : T → A)
    (point : Q → E) (w : Q → J → E) (r : Fin n → E) (hr : Injective r)
    (pairs : ∀ i j, ∃ a b, point a = r i ∧ point b = r i ∧
      w a j ≠ w b j ∧ ∀ k, k ≠ j → w a k = w b k) :
    (∀ q, FactorsThrough (probe (point q) (w q) ∘ M) keep) ↔ FactorsThrough M keep := by
  constructor
  · intro h t t' he
    funext i j
    suffices (fun k => M t k j) = (fun k => M t' k j) from congrFun this i
    refine separate r hr fun s => ?_
    obtain ⟨a, b, ha, hb, ne, off⟩ := pairs s j
    have diff (N : Fin n → J → E) :
        probe (point a) (w a) N - probe (point b) (w b) N =
        (w a j - w b j) * powers (r s) (fun k => N k j) := by
      unfold probe
      rw [ha, hb, ← Finset.sum_sub_distrib, Fintype.sum_eq_single j, sub_mul]
      intro k hk
      rw [off k hk, sub_self]
    apply mul_left_cancel₀ (sub_ne_zero.mpr ne)
    rw [← diff, ← diff]
    exact congrArg₂ (· - ·) (h a he) (h b he)
  · intro h q _ _ he
    exact congrArg (probe _ _) (h he)

/-- Combination u of packed row i occupies index u + d*i. -/
def mixed (θ : Fin d → J → E) (M : Fin n → J → E) (k : Fin (n*d)) : E :=
  let p := finProdFinEquiv.symm k
  ∑ j, θ p.2 j * M p.1 j

/--
id: F0017
from: [I0041, I0007]
keywords: [FlashProve, TIE, matrix evaluation, row combination]

Once Theta is fixed, the same scalar can be evaluated from row
combinations without a second contraction of the input columns.
-/
theorem mixed_eval (θ : Fin d → J → E) (M : Fin n → J → E) (χ : E) :
    probe (χ ^ d) (fun j => powers χ (fun u => θ u j)) M = powers χ (mixed θ M) := by
  unfold probe powers
  rw [← (finProdFinEquiv (m := n) (n := d)).sum_comp
    (fun k => mixed θ M k * χ ^ k.val), Fintype.sum_prod_type]
  simp only [mixed, Equiv.symm_apply_apply, finProdFinEquiv_apply_val,
    Finset.mul_sum, Finset.sum_mul, pow_add, pow_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun j _ => ?_
  ac_rfl

/--
id: F0018
from: [I0041, F0016, F0017]
keywords: [FlashProve, TIE, matrix evaluation, fixed Theta]

For fixed Theta this smaller vector is also necessary if sufficiently
many distinct chi values must be supported. This does not authenticate it.
-/
theorem after_theta_iff (M : T → Fin n → J → E) (keep : T → A)
    (θ : Fin d → J → E) (χ : Fin (n*d) → E) (hc : Injective χ) :
    (∀ i, FactorsThrough
      (probe (χ i ^ d) (fun j => powers (χ i) (fun u => θ u j)) ∘ M) keep) ↔
    FactorsThrough (mixed θ ∘ M) keep := by
  constructor
  · intro h x y he
    apply separate χ hc
    intro i
    simpa only [comp_apply, mixed_eval] using h i he
  · intro h i x y he
    simp only [comp_apply, mixed_eval]
    exact congrArg (powers (χ i)) (h he)

end Akita.Tie
