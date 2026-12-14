import Akita.Quotient
import Akita.LaneLine

/-! Fixed coefficients of two partial fraction expansions and the exact
integer reduction for the common sixteen-bit range. The GKR and Akita
claims themselves must still be correct when the rational bound is used. -/
namespace Akita.Poles
open Finset Polynomial Suffix RowCheck

/--
id: F0655
from: [I0145, F0646]
keywords: [single-head attention, range check, 16-bit limbs]

One range for the high and low sixteen-bit limbs gives the registered twenty-bit quotient exactly.
-/
theorem split (d u r : ℤ) (hd : |d| ≤ 2^54) (hu : 0 ≤ u ∧ u < 65536)
    (hr : 0 ≤ r ∧ r < 65536)
    (h : (d : ZMod RoundTie.P) = ((65536*u+r : ℤ) : ZMod RoundTie.P)) :
    0 ≤ d ∧ d < 2^32 ∧ u = d/65536 ∧ u/16 = d/1048576 := by
  have e := Parity.no_wrap hd (by rw [abs_le]; omega) (by decide) h
  omega

/--
id: F0656
from: [I0145, F0475, F0655]
keywords: [single-head attention, range check, clamped lookup]

The table address after dropping four more bits reproduces the clipped original lookup, including its zero tail.
-/
theorem lookup (e : ℕ → ℤ) (zero : ∀ i < 4096, 63 ≤ i → e i = 0)
    (m s u : ℤ) (le : s ≤ m) (hu : u/16 = (m-s)/1048576) :
    ExactAttention.weight e m s = e (min 63 (u.toNat / 16)) := by
  unfold ExactAttention.weight
  by_cases h : (m-s)/1048576 < 63
  · congr 1; omega
  · rw [zero _ (by omega) (by omega), zero _ (by omega) (by omega)]

/--
id: F0657
from: [I0145, F0656]
keywords: [single-head attention, range check, causal padding]

A synthetic future pair contributes zero weight and has admissible limbs.
-/
theorem pad (e : ℕ → ℤ) (zero : e 63 = 0) :
    e (min 63 (((63 * 2^20 : ℕ)/65536)/16)) = 0 ∧
      (63 * 2^20 : ℕ) % 65536 = 0 ∧ 63*2^20 < (2:ℕ)^32 := by
  exact ⟨zero,by decide,by decide⟩

/--
id: F0658
from: [I0145]
keywords: [single-head attention, range check, signed correction]

A public signed correction and checked low code imply the required signed magnitude bound.
-/
theorem correction (x : ℤ) (hi : -127 ≤ x ∧ x ≤ 127)
    (a : ℤ) (low : 0 ≤ a ∧ a < 65536) :
    |a - 32768 + 65536*x| ≤ 2^23 := by
  rw [abs_le]
  omega

/--
id: F0659
from: [I0145, F0649, F0658]
keywords: [single-head attention, range check, rounding slack]

The restricted common range gives correct signed rounding for an output with a bounded correction.
-/
theorem slacks (n z v a b : ℤ) (hz : 0 < z ∧ z ≤ 130048)
    (hn : |n| ≤ 2^47) (hv : |v| ≤ 2^23)
    (ha : 0 ≤ a ∧ a < 65536) (hb : 0 ≤ b ∧ b < 65536)
    (ea : (Quotient.lo n z v : ZMod RoundTie.P) = (a : ZMod RoundTie.P))
    (eb : (Quotient.hi n z v : ZMod RoundTie.P) = (b : ZMod RoundTie.P)) :
    v = (2*n+z) / (2*z) :=
  Quotient.roundedLift n z v 1024 a b (by decide) hz hn hv (by omega) (by omega) ea eb

section Eq
variable {F T S D : Type*} [Field F]

/--
id: F0660
from: [I0145, F0652]
keywords: [single-head attention, range check, projected numerator]

Given the true denominator, the projected centered numerator identity reduces to a weighted sum of probabilities.
-/
theorem numerator [Fintype T] [Fintype S] [Fintype D]
    (p : T → S → F) (v : S → D → F) (x : T → D → F)
    (z : T → F) (a d : T → F) (b : D → F) (η : F)
    (den : ∀ t, ∑ s, p t s = z t) :
    (∑ t, (2*a t*(∑ i, b i*((∑ s, p t s*v s i)-z t*x t i)) +
      (2*a t*(∑ i, b i*x t i)+η*d t)*z t)) =
      ∑ t, ∑ s, p t s*(2*a t*(∑ i, b i*v s i)+η*d t) := by
  refine sum_congr rfl fun t _ => ?_
  rw [← den t]
  simp only [mul_add,mul_sub,mul_sum,sum_mul,sum_add_distrib,sum_sub_distrib]
  rw [sum_comm (f:=fun i s => 2*a t*(b i*(p t s*v s i)))]
  have h : (∑ i, ∑ s, 2*a t*(b i*(p t s*x t i))) =
      ∑ s, ∑ i, 2*a t*(b i*x t i)*p t s := by
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [h]
  have e : (∑ s, ∑ i, 2*a t*(b i*(p t s*v s i))) =
      ∑ s, ∑ i, p t s*(2*a t*(b i*v s i)) := by
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [e]
  have w : (∑ s, η*d t*p t s) = ∑ s, p t s*(η*d t) :=
    sum_congr rfl fun _ _ => by ring
  simp only [add_mul,sum_mul,sum_add_distrib]
  rw [w]
  ring

/--
id: F0661
from: [I0145]
keywords: [single-head attention, rational lookup, fraction addition]

Fraction addition preserves the nonzero-denominator condition and the ratio.
-/
theorem tree (a b c d : F) (hb : b ≠ 0) (hd : d ≠ 0) :
    (a*d+b*c)/(b*d) = a/b+c/d ∧ b*d ≠ 0 := by
  refine ⟨?_,mul_ne_zero hb hd⟩
  field_simp

/--
id: F0662
from: [I0145]
keywords: [single-head attention, rational lookup, multilinearization]

A binary scale must be multilinearized with its equality weight. Multiplying both extensions at a non-Boolean point gives the displayed error.
-/
theorem splice (p t : F) :
    ((1-p)*(1-t)+65536*p*t) - (((1-p)*(1-t)+p*t)*(1+65535*t)) =
      65535*(2*p-1)*t*(1-t) := by ring

end Eq

section Roots
variable {F : Type*} [Field F] [DecidableEq F]

noncomputable def clear (s : Finset F) (w : F → F) : F[X] :=
  ∑ j ∈ s, C (w j) * ∏ i ∈ s.erase j, (X - C i)

/--
id: F0663
from: [I0145]
keywords: [single-head attention, rational lookup, degree bound]

After grouping equal poles, clearing denominators costs at most the number of distinct poles minus one in degree.
-/
theorem degree (s : Finset F) (w : F → F) : (clear s w).natDegree ≤ s.card - 1 := by
  apply natDegree_sum_le_of_forall_le
  intro i hi
  refine (natDegree_C_mul_le _ _).trans ((natDegree_prod_le _ _).trans ?_)
  simp only [natDegree_X_sub_C,sum_const,nsmul_eq_mul,mul_one,card_erase_of_mem hi, Nat.cast_id]
  exact le_rfl

/--
id: F0664
from: [I0145]
keywords: [single-head attention, rational lookup, nonzero residue]

An incorrect residue at a single pole gives a nonzero polynomial.
-/
theorem pole (s : Finset F) (w : F → F) (i : F) (hi : i ∈ s) (hne : w i ≠ 0) :
    clear s w ≠ 0 := by
  intro h
  have atI : (clear s w).eval i = 0 := by rw [h,eval_zero]
  unfold clear at atI
  rw [eval_finset_sum,sum_eq_single_of_mem i hi] at atI
  · rw [eval_mul,eval_C,eval_prod] at atI
    refine (mul_ne_zero hne (prod_ne_zero_iff.mpr (fun j hj => ?_))) atI
    rw [eval_sub,eval_X,eval_C]
    exact sub_ne_zero.mpr (mem_erase.mp hj).1.symm
  · intro j _ ne
    rw [eval_mul,eval_prod,prod_eq_zero (mem_erase.mpr ⟨ne.symm,hi⟩) (by simp),mul_zero]

/--
id: F0665
from: [I0145]
keywords: [single-head attention, rational lookup, pole exclusion]

Off the pole set the cleared evaluation is the partial fraction sum times a common denominator.
-/
theorem denominator (s : Finset F) (w : F → F) (z : F) (ok : z ∉ s) :
    (clear s w).eval z = (∑ j ∈ s, w j / (z-j)) * ∏ i ∈ s, (z-i) := by
  unfold clear
  rw [eval_finset_sum,sum_mul]
  refine sum_congr rfl fun j hj => ?_
  rw [eval_mul,eval_C,eval_prod,← mul_prod_erase s (fun i => z-i) hj]
  simp only [eval_sub,eval_X,eval_C]
  have nz : z-j ≠ 0 := sub_ne_zero.mpr (fun h : z = j => ok (h.symm ▸ hj))
  rw [← mul_assoc,div_mul_cancel₀ _ nz]

omit [DecidableEq F] in
/--
id: F0666
from: [I0145]
keywords: [single-head attention, rational lookup, missing value]

Counting an unlisted value with positive multiplicity smaller than the characteristic gives a nonzero coefficient.
-/
theorem missing {p : ℕ} [CharP F p] (n : ℕ) (hn : 0 < n ∧ n < p) :
    (n:F) ≠ 0 := by
  exact (CharP.cast_eq_zero_iff F p n).not.mpr (Nat.not_dvd_of_pos_of_lt hn.1 hn.2)

variable [Fintype F]

/--
id: F0667
from: [I0145, F0534, F0617, F0663, F0664, F0665]
keywords: [single-head attention, rational lookup, soundness error]

For fixed residuals, at most one field unit per distinct pole suffices for the two-challenge rational check.
-/
theorem risk (s : Finset F) (a b : F → F) (i : F) (hi : i ∈ s)
    (bad : a i ≠ 0 ∨ b i ≠ 0) (accept : Finset (F × F))
    (ok : ∀ t ∈ accept, t.1 ∉ s)
    (valid : ∀ t ∈ accept,
       (∑ j ∈ s, a j / (t.1-j)) + t.2*(∑ j ∈ s, b j / (t.1-j)) = 0) :
    bound (Q F) s.card accept := by
  obtain ⟨w,nz,choice⟩ : ∃ w, clear s w ≠ 0 ∧ (w=a ∨ w=b) := by
    rcases bad with h|h
    · exact ⟨a,pole s a i hi h,Or.inl rfl⟩
    · exact ⟨b,pole s b i hi h,Or.inr rfl⟩
  have c : 0 < s.card := card_pos.mpr ⟨i,hi⟩
  conv => arg 2; rw [show s.card = s.card-1+1 from by omega]
  refine Suffix.join accept (clear s w).roots.toFinset _ _ _ ?_ ?_
  · exact Nat.mul_le_mul_right _ ((Multiset.toFinset_card_le _).trans
      ((card_roots' _).trans (degree s w)))
  intro z hz
  have h : (clear s w).eval z ≠ 0 := by
    intro zero
    exact hz (Multiset.mem_toFinset.mpr ((mem_roots nz).mpr zero))
  refine Entry.merge ((clear s a).eval z) ((clear s b).eval z) ?_ _ ?_
  · rcases choice with rfl|rfl
    · exact Or.inr h
    · exact Or.inl h
  intro u hu
  have mem : (z,u) ∈ accept := (mem_filter.mp hu).2
  have out : z ∉ s := ok _ mem
  rw [denominator _ _ _ out,denominator _ _ _ out,← mul_assoc,← add_mul]
  rw [show (∑ j ∈ s, a j / (z-j)) + u*(∑ j ∈ s, b j / (z-j)) = 0 from valid _ mem,zero_mul]

end Roots

/--
id: F0668
from: [I0145, F0667]
keywords: [single-head attention, rational lookup, pole count]

The conservative pole count for this head gives between 106 and 107 bits for the rational component alone.
-/
theorem size :
    2*1024^2+3*(1024*128)+65536=2555904 ∧
    (2555904:ℚ) / (18446744073709551557^2) < 1/2^106 ∧
    1/(2:ℚ)^107 < 2555904 / (18446744073709551557^2) := by norm_num

end Akita.Poles
