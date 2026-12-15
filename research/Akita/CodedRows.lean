import Akita.AffineBatch
import Akita.Signs
import Mathlib.Data.Finset.Sum
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Fintype.Sum
import Mathlib.Analysis.MeanInequalities
import Mathlib.LinearAlgebra.Dimension.Finite

/-! I0273. A systematic matrix with a small parity alphabet.
The setup experiment counts entire independent matrices, with the word
allowed to depend arbitrarily on the outcome. -/
namespace Akita.CodedRows
open Finset Submodule
noncomputable section
variable {I R F A : Type*} [Field F]
local notation "c" => Fintype.card

/--
id: F1814
from: [I0273, E02222]
keywords: [alphabet intersection, linear span, parity coordinates]

Evaluating arbitrary linear forms on fixed vectors produces at most
Q^n different words whose coordinates lie in an alphabet of size Q. -/
theorem restrict_forms {D : Type*} [Fintype I] [Fintype R] [Fintype A] [Fintype D]
    [Nonempty A] (enc : A ↪ F) (v : R → I → F) (a : D → R → A)
    (inj : Function.Injective a)
    (out : ∀ d, ∃ f : (I → F) →ₗ[F] F, ∀ j, enc (a d j) = f (v j)) :
    c D ≤ c A ^ c I := by
  classical
  obtain ⟨b,sub,eq,li⟩ := exists_linearIndependent F (Set.range v)
  letI : Fintype b := (Set.finite_range v |>.subset sub).fintype
  have n := li.fintype_card_le_finrank
  rw [Module.finrank_pi] at n
  have has (u : b) : ∃ j, v j = u.val := sub u.property
  choose pos hit using has
  let cut (d : D) (u : b) := a d (pos u)
  have one : Function.Injective cut := by
    intro d e h
    obtain ⟨f,hf⟩ := out d
    obtain ⟨g,hg⟩ := out e
    have le : span F b ≤ LinearMap.ker (f - g) := by
      apply span_le.mpr
      intro x hx
      let u : b := ⟨x,hx⟩
      change f u.val - g u.val = 0
      rw [← hit u,← hf,← hg,sub_eq_zero]
      exact congrArg enc (congrFun h u)
    apply inj
    funext j
    apply enc.injective
    rw [hf,hg]
    exact sub_eq_zero.mp (show f (v j) - g (v j) = 0 from
      le (by rw [eq]; exact subset_span ⟨j,rfl⟩))
  have ct := Fintype.card_le_of_injective cut one
  rw [Fintype.card_fun] at ct
  exact ct.trans (Nat.pow_le_pow_right Fintype.card_pos n)

variable [Fintype I] [Fintype R] [Fintype A] [Nonempty A]

def code (enc : A ↪ F) (M : R × I → A) (x : I → F) : I ⊕ R → F :=
  Sum.elim x fun r => ∑ i, enc (M (r,i)) * x i

def witness (enc : A ↪ F) (s : Finset (I ⊕ R)) (M : R × I → A) :=
  ∃ x : I → F, x ≠ 0 ∧ (∀ i, x i = 0 ↔ i ∈ s.toLeft) ∧
    ∀ r ∈ s.toRight, code enc M x (.inr r) = 0

section Pattern
variable [DecidableEq I] [DecidableEq R]

/--
id: F1815
from: [I0273, F1814]
keywords: [systematic code, zero pattern, conditional parity column]

A specified zero pattern includes all zero systematic coordinates and
some zero parity coordinates. Freeze everything outside the latter rows
of one nonzero column. The other columns determine its allowed subspace. -/
theorem pattern (enc : A ↪ F) (s : Finset (I ⊕ R)) (b : ℕ)
    (sz : s.card + 1 = c I + b) (bad : Finset (R × I → A))
    (has : ∀ M ∈ bad, witness enc s M) :
    bad.card * c A ^ b ≤ c (R × I → A) := by
  classical
  by_cases hn : bad.Nonempty
  · obtain ⟨M₀,h₀⟩ := hn
    obtain ⟨x₀,hx₀,hz₀,_⟩ := has M₀ h₀
    obtain ⟨j,hj⟩ : ∃ j, x₀ j ≠ 0 := Function.ne_iff.mp hx₀
    let T := univ \ s.toLeft
    have jT : j ∈ T := mem_sdiff.mpr ⟨mem_univ _,fun h => hj ((hz₀ j).mpr h)⟩
    let U := T.erase j
    let L := s.toRight
    let B := L ×ˢ ({j} : Finset I)
    let off := univ \ B
    let key (M : R × I → A) (z : off) := M z.val
    have size : U.card + off.card + b = c (R × I) := by
      have l : L.card = B.card := by simp [B]
      have e := card_toLeft_add_card_toRight (u := s)
      change s.toLeft.card + L.card = _ at e
      have w : T.card = c I - s.toLeft.card := by
        unfold T
        rw [card_sdiff_of_subset (subset_univ _),card_univ]
      have u : U.card = T.card - 1 := card_erase_of_mem jT
      have p := card_pos.mpr (show T.Nonempty from ⟨j,jT⟩)
      have o : off.card + B.card = c (R × I) := by
        unfold off
        rw [card_sdiff_add_card_eq_card (subset_univ _),card_univ]
      omega
    have ct : bad.card ≤ c A ^ U.card * (univ : Finset (off → A)).card := by
      refine card_le_mul_card_image_of_maps_to (f := key) (fun _ _ => mem_univ _) _ ?_
      intro y _
      let D := bad.filter fun M => key M = y
      have out (r : L) (i : U) : (r.val,i.val) ∈ off :=
        mem_sdiff.mpr ⟨mem_univ _,fun h =>
          (mem_erase.mp i.property).1 (mem_singleton.mp (mem_product.mp h).2)⟩
      let v (r : L) (i : U) := enc (y ⟨(r.val,i.val),out r i⟩)
      let a (M : D) (r : L) := M.val (r.val,j)
      have one : Function.Injective a := by
        intro M N h
        apply Subtype.ext
        funext z
        by_cases hz : z ∈ B
        · rcases z with ⟨r,i⟩
          obtain ⟨hr,hi⟩ := mem_product.mp hz
          obtain rfl := mem_singleton.mp hi
          exact congrFun h ⟨r,hr⟩
        · exact congrFun ((mem_filter.mp M.property).2.trans
            (mem_filter.mp N.property).2.symm) ⟨z,mem_sdiff.mpr ⟨mem_univ _,hz⟩⟩
      rw [← Fintype.card_coe D,← Fintype.card_coe U]
      refine restrict_forms enc v a one ?_
      intro M
      obtain ⟨hM,hy⟩ := mem_filter.mp M.property
      obtain ⟨x,_,hz,hp⟩ := has _ hM
      have nz : x j ≠ 0 := fun h => hj ((hz₀ j).mpr ((hz j).mp h))
      refine ⟨AffineBatch.form (fun i : U => -x i.val / x j),fun r => ?_⟩
      have van := hp r.val r.property
      change ∑ i, enc (M.val (r.val,i))*x i = 0 at van
      rw [← sum_subset (subset_univ T) (fun i _ hi => by
        rw [(hz i).mpr (by simpa [T] using hi),mul_zero]),← sum_erase_add _ _ jT] at van
      change enc (M.val (r.val,j)) = ∑ i : U, v r i * (-x i.val / x j)
      have ve (i : U) : v r i = enc (M.val (r.val,i.val)) := by
        unfold v
        rw [← hy]
      simp_rw [ve,← mul_div_assoc,mul_neg]
      rw [← Finset.sum_div,sum_neg_distrib,eq_div_iff nz]
      exact (eq_neg_of_add_eq_zero_left ((add_comm ..).trans van)).trans
        (congrArg Neg.neg (sum_attach U (fun i => enc (M.val (r.val,i))*x i)).symm)
    rw [card_univ,Fintype.card_fun,Fintype.card_coe,← pow_add] at ct
    rw [Fintype.card_fun]
    exact (Nat.mul_le_mul_right (c A ^ b) ct).trans_eq (by rw [← pow_add,size])
  · simp [not_nonempty_iff_eq_empty.mp hn]

/--
id: F1816
from: [I0273, F1815]
keywords: [random systematic code, setup loss, minimum distance, small alphabet]

Count all independent parity matrices admitting any nonzero word with
at least h zeros. Its support and entries can depend on the entire matrix. -/
theorem setup (enc : A ↪ F) (h b : ℕ) (size : h + 1 = c I + b)
    (bad : Finset (R × I → A))
    (has : ∀ M ∈ bad, ∃ x, x ≠ 0 ∧ ∃ z : Finset (I ⊕ R), h ≤ z.card ∧
      ∀ j ∈ z, code enc M x j = 0) :
    bad.card * c A ^ b ≤ (c I + c R).choose h * c (R × I → A) := by
  classical
  let family := (univ : Finset (I ⊕ R)).powersetCard h
  let fail (s : Finset (I ⊕ R)) := bad.filter (witness enc s)
  have cover : bad ⊆ family.biUnion fail := by
    intro M hm
    obtain ⟨x,hx,z,sz,hz⟩ := has M hm
    let zeros := univ.filter fun i => x i = 0
    obtain ⟨i,hi⟩ : ∃ i, x i ≠ 0 := Function.ne_iff.mp hx
    have small : zeros.card < c I := by
      rw [← card_univ]
      exact card_lt_card ⟨subset_univ _,fun h => hi (mem_filter.mp (h (mem_univ i))).2⟩
    let pad := (zeros ∪ z.toLeft).disjSum z.toRight
    have len : h ≤ pad.card := sz.trans (card_le_card (by
      rintro (j|j) hj
      · exact inl_mem_disjSum.mpr (mem_union_right _ (mem_toLeft.mpr hj))
      · exact inr_mem_disjSum.mpr (mem_toRight.mpr hj)))
    have sub : zeros.disjSum (∅ : Finset R) ⊆ pad :=
      disjSum_mono (subset_union_left) (empty_subset _)
    obtain ⟨s,ls,su,hs⟩ := exists_subsuperset_card_eq sub (by simp; omega) len
    refine mem_biUnion.mpr ⟨s,mem_powersetCard.mpr ⟨subset_univ _,hs⟩,mem_filter.mpr
      ⟨hm,x,hx,fun t => ⟨fun ht => mem_toLeft.mpr (ls (inl_mem_disjSum.mpr
        (mem_filter.mpr ⟨mem_univ _,ht⟩))),fun ht => ?_⟩,fun r hr => ?_⟩⟩
    · rcases mem_union.mp (inl_mem_disjSum.mp (su (mem_toLeft.mp ht))) with he|he
      · exact (mem_filter.mp he).2
      · exact hz _ (mem_toLeft.mp he)
    · exact hz _ (mem_toRight.mp (inr_mem_disjSum.mp (su (mem_toRight.mp hr))))
  have bound := (card_le_card cover).trans card_biUnion_le
  apply (Nat.mul_le_mul_right _ bound).trans
  rw [sum_mul]
  apply (sum_le_sum (g := fun _ => c (R × I → A)) (fun s hs =>
    pattern enc s b ((mem_powersetCard.mp hs).2 ▸ size) (fail s)
      (fun _ hm => (mem_filter.mp hm).2))).trans_eq
  simp [card_powersetCard,Fintype.card_sum]

end Pattern

/--
id: F1817
from: [I0273]
keywords: [bucket sampling, arithmetic geometric mean, independent queries]

One independent draw per equal-size bucket. A single upper bound on the
total number of zeros suffices even for very uneven zero counts. -/
theorem sample {K J : Type*} [Fintype K] [Nonempty K] [DecidableEq K]
    (s : K → Finset J) (z : ℕ) (zeroes : ∑ i, (s i).card ≤ z)
    (bad : Finset (K → J)) (accept : ∀ v ∈ bad, ∀ i, v i ∈ s i) :
    bad.card * c K ^ c K ≤ z ^ c K := by
  have ct : bad.card ≤ ∏ i, (s i).card := by
    rw [← Fintype.card_piFinset]
    exact card_le_card fun v hv => Fintype.mem_piFinset.mpr (accept v hv)
  have p : 0 < (c K : ℝ) := by exact_mod_cast Fintype.card_pos
  have m := Real.geom_mean_le_arith_mean univ (fun _ : K => 1)
    (fun i => ((s i).card : ℝ)) (by intros; norm_num) (by simpa using p)
      (by intros; positivity)
  simp only [Real.rpow_one,one_mul,sum_const,card_univ,nsmul_eq_mul,mul_one] at m
  have e := pow_le_pow_left₀ (by positivity) m (c K)
  rw [Real.rpow_inv_natCast_pow (by positivity) Fintype.card_pos.ne',div_pow,
    le_div_iff₀ (by positivity)] at e
  apply (Nat.mul_le_mul_right _ ct).trans
  refine le_trans ?_ (Nat.pow_le_pow_left zeroes (c K))
  exact_mod_cast e

variable {H J : Type*} [Fintype H] [Fintype J]

/--
id: F1818
from: [I0273, E02221]
keywords: [shared projection, layer sumcheck, output vector]

The endpoint of the layer reduction uses one vector for every client
provided the weight contractions use the same public column points. -/
theorem layers (u : H → I → F) (a : H → F) (l : I → F) :
    ∑ h, a h * ∑ i, l i * u h i =
    ∑ i, l i * ∑ h, a h * u h i := by
  simp only [mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun h _ => mul_left_comm ..

/--
id: F1819
from: [I0273, F1818]
keywords: [sampled row, fixed model, matrix multiplication, shared projection]

Every parity read of the common output equals the contraction of the
corresponding registered row. The coefficients on both sides may be
extension elements even when the coding weights are small. -/
theorem projected (w : H → I → J → F) (x : H → J → F) (a : H → F) (g : I → F) :
    (∑ i, g i * ∑ h, a h * ∑ j, w h i j * x h j) =
    ∑ h, a h * ∑ j, (∑ i, g i * w h i j) * x h j := by
  rw [← layers (fun h i => ∑ j, w h i j * x h j) a g]
  refine sum_congr rfl fun h _ => congrArg (a h * ·) ?_
  simp only [mul_sum,sum_mul,mul_assoc]
  rw [sum_comm]

/--
id: F1820
from: [I0273]
keywords: [integer projection, signed 13 bit, small alphabet]

With bounded W13 entries the entire signed six-bit alphabet can be used.
The margin of 524288 at the largest shape allows a centered low digit. -/
theorem short (w g : I → ℤ) (n : c I ≤ 16384)
    (hw : ∀ i, |w i| ≤ 4095) (hg : ∀ i, |g i| ≤ 32) :
    |∑ i, g i * w i| ≤ 2146959360 := by
  refine (abs_sum_le_sum_abs ..).trans ?_
  refine (sum_le_sum (g := fun _ => (32:ℤ)*4095) (fun i _ => ?_)).trans ?_
  · rw [abs_mul]
    exact mul_le_mul (hg i) (hw i) (abs_nonneg _) (by norm_num)
  · rw [sum_const,card_univ,nsmul_eq_mul]
    omega

/--
id: F1821
from: [I0273, F1820]
keywords: [balanced digits, parity row, signed 16 bit]

The two signed digits give exact reconstruction for projected rows.
The premise is stricter than membership in a signed machine word. -/
theorem split (x : ℤ) (hx : |x| < 2147450880) :
    let l := (x+32768)%65536-32768
    let h := (x+32768)/65536
    (-32768 ≤ l) ∧ l < 32768 ∧ -32768 ≤ h ∧ h < 32768 ∧ x=l+65536*h := by
  rw [abs_lt] at hx
  dsimp
  omega

/--
id: F1822
from: [I0273]
keywords: [fixed projection, postselection, adaptive response]

Knowing a selector first permits a nonzero error with that one
projection zero. Even a nonzero selector does not bind two values. -/
theorem after (a b : F) (h : a ≠ 0) :
    ∃ x y : F, y ≠ 0 ∧ a*x+b*y = 0 :=
  ⟨-b,a,h,by ring⟩

section Wide
open Real
variable {K : Type*} [Fintype K]

/--
id: F1823
from: [I0273, E02225]
keywords: [conditional energy, W13, random row]

Include all parity signs in K. Each projected entry uses at most
16384 of them, even when other entries use the very same signs. -/
theorem energy (w : K → ℝ) (s : Finset K) (n : s.card ≤ 16384)
    (bound : ∀ i ∈ s, |w i| ≤ 4095*256) (off : ∀ i ∉ s, w i = 0) :
    ∑ i, w i ^ 2 ≤ 18005603490201600 := by
  rw [← sum_subset (subset_univ s) (fun i _ h => by rw [off i h]; norm_num)]
  have term (i : K) (hi : i ∈ s) : w i ^ 2 ≤ (4095*256 : ℝ)^2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (bound i hi) _
  refine (sum_le_sum term).trans ?_
  rw [sum_const,nsmul_eq_mul]
  have nc : (s.card : ℝ) ≤ 16384 := by exact_mod_cast n
  linarith

/--
id: F1824
from: [I0273, F1823, F0047, E02225]
keywords: [random row, shared signs, balanced digits, setup completeness]

For the larger signed alphabet condition on all unsigned magnitudes.
Count every sign assignment on which at least one entry could fail
the balanced split. This is separate from soundness of the code. -/
theorem overflow [DecidableEq K] (w : J → K → ℝ) (s : J → Finset K)
    (count : c J ≤ 2^40) (n : ∀ j, (s j).card ≤ 16384)
    (small : ∀ j i, i ∈ s j → |w j i| ≤ 4095*256)
    (off : ∀ j i, i ∉ s j → w j i = 0)
    (bad : Finset (K → Bool)) (large : ∀ u ∈ bad, ∃ j,
      2147450880 ≤ |Fold.signed (w j) u|) :
    (bad.card : ℝ) * 2^143 ≤ c (K → Bool) := by
  have h := Fold.joint_tail w (by norm_num) (by norm_num)
    (fun j => energy (w j) (s j) (n j) (small j) (off j)) bad large
  have cap : (c J : ℝ) ≤ 2^40 := by exact_mod_cast count
  have num : (2:ℝ)^184 ≤ exp (2147450880^2 / (2 * 18005603490201600)) := by
    calc
      _ ≤ (2.718:ℝ)^128 := by norm_num
      _ ≤ exp 1 ^ 128 := pow_le_pow_left₀ (by norm_num) (by linarith [exp_one_gt_d9]) _
      _ ≤ _ := by rw [← exp_nat_mul,exp_le_exp]; norm_num
  refine (mul_le_mul_of_nonneg_right h (by norm_num : (0:ℝ) ≤ 2^143)).trans ?_
  rw [neg_div,exp_neg]
  calc
    _ ≤ 2^40 * (2 * (c (K → Bool) : ℝ) * ((2:ℝ)^184)⁻¹) * 2^143 := by gcongr
    _ = _ := by ring

end Wide
end
end Akita.CodedRows
