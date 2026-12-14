import Akita.ComparisonRisk
import Akita.Winner

/-! I0180. A special point witnesses nonvanishing of a whole fiber of
paired slack reads. Late commitments can then omit the live counts.
Every key, including the padding, is fixed before the first draw. -/
namespace Akita.SlackWeights
open Finset Suffix MvPolynomial
variable {I J F : Type*} {n : ℕ} [Field F]

structure Read (J : Type*) where
  width : ℕ
  mix : J
  bits : Fin width → J
  lower : Fin width → Bool
  upper : Fin width → Bool

noncomputable def label (v : Fin n → J) (a : Fin n → Bool) : MvPolynomial J F :=
  ∏ j, if a j then X (v j) else 1-X (v j)

noncomputable def coeff (r : Read J) (a : Fin r.width → Bool) : MvPolynomial J F :=
  X r.mix * label r.bits a

noncomputable def weight (r : Read J) (diff : MvPolynomial J F) : MvPolynomial J F :=
  coeff r r.lower + coeff r r.upper + C 2 * (coeff r r.lower - coeff r r.upper) * diff

/--
id: F1039
from: [I0180]
keywords: [equality weights, address bits, evaluation]

An address polynomial evaluates to the product of its selected coordinates and complements.
-/
theorem project (v : Fin n → J) (a : Fin n → Bool) (x : J → F) :
    eval x (label v a) = ∏ j, if a j then x (v j) else 1-x (v j) := by
  simp only [label,map_prod,apply_ite (eval x),eval_X,map_sub,map_one]

/--
id: F1040
from: [I0180]
keywords: [virtual rounding, paired slacks, weighted lookup]

The two slack coefficients enter the numerator through their sum and the projected difference times twice their difference.
-/
theorem value (r : Read J) (d : MvPolynomial J F) (x : J → F) :
    eval x (weight r d) =
      let a := eval x (coeff r r.lower)
      let b := eval x (coeff r r.upper)
      a + b + 2 * (a-b) * eval x d := by
  simp only [weight,map_add,map_mul,map_sub,eval_C]

/--
id: F1041
from: [I0180]
keywords: [address bits, total degree, repeated variable]

The number of address bits bounds total degree even when distinct bits refer to the same variable.
-/
theorem labelDegree (v : Fin n → J) (a : Fin n → Bool) :
    (label v a : MvPolynomial J F).totalDegree ≤ n := by
  refine (totalDegree_finset_prod _ _).trans ?_
  calc
    _ ≤ ∑ _ : Fin n, 1 := by
      apply sum_le_sum
      intro i _
      split
      · simp
      · exact (totalDegree_sub _ _).trans (by simp)
    _ = _ := by simp

noncomputable def channel (v : Fin 7 → J) (d : (Fin 7 → Bool) → F) : MvPolynomial J F :=
  ∑ a, C (d a) * label v a

/--
id: F1042
from: [I0180, F1041]
keywords: [channel projection, multilinear extension, total degree]

The 128-channel projection has total degree at most seven for any fixed channel values.
-/
theorem channelDegree (v : Fin 7 → J) (d : (Fin 7 → Bool) → F) :
    (channel v d).totalDegree ≤ 7 := by
  refine (totalDegree_finset_sum _ _).trans (Finset.sup_le fun i _ => ?_)
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_C,zero_add]
  exact labelDegree v i

/--
id: F1043
from: [I0180, F1041]
keywords: [paired slacks, total degree, channel projection]

A mixer and a channel projection raise the address degree by at most eight.
-/
theorem degree (r : Read J) (d : MvPolynomial J F) (hd : d.totalDegree ≤ 7) :
    (weight r d).totalDegree ≤ r.width+8 := by
  have k (a : Fin r.width → Bool) : (coeff r a : MvPolynomial J F).totalDegree ≤ 1+r.width :=
    (totalDegree_mul _ _).trans (Nat.add_le_add (by simp) (labelDegree r.bits a))
  refine (totalDegree_add _ _).trans (max_le ?_ ?_)
  · exact (totalDegree_add _ _).trans ((max_le (k _) (k _)).trans (by omega))
  refine (totalDegree_mul _ _).trans ?_
  have sub := (totalDegree_sub _ _).trans (max_le (k r.lower) (k r.upper))
  have a := (totalDegree_mul (C (2:F)) _).trans (Nat.add_le_add_left sub _)
  rw [totalDegree_C,zero_add] at a
  exact (Nat.add_le_add a hd).trans (by omega)

/--
id: F1044
from: [I0180, F1039, F1040]
keywords: [paired slacks, nonvanishing, test assignment]

At all halves the channel term cancels and multiplying by the address denominator gives one.
-/
theorem center (h : (2:F) ≠ 0) (r : Read J) (d : MvPolynomial J F) :
    eval (fun _ => (2:F)⁻¹) (weight r d) * 2^r.width = 1 := by
  have eq : 1-(2:F)⁻¹ = (2:F)⁻¹ := by field_simp; ring
  have v (a : Fin r.width → Bool) : eval (fun _ => (2:F)⁻¹) (coeff r a) =
      (2:F)⁻¹ * ((2:F)⁻¹)^r.width := by
    simp [coeff,project,eq]
  rw [value]
  simp only [v,sub_self,mul_zero,zero_mul,add_zero,inv_pow]
  field_simp
  ring

/--
id: F1045
from: [I0180, F1044]
keywords: [dyadic weights, mixed depth, denominator clearing]

Clearing one common power of two gives a natural number for all live members together.
-/
theorem cleared (h : (2:F) ≠ 0) (s : Finset I) (r : I → Read J) (d : I → MvPolynomial J F)
    (M : ℕ) (size : ∀ i ∈ s, (r i).width ≤ M) :
    eval (fun _ => (2:F)⁻¹) (∑ i ∈ s, weight (r i) (d i)) * 2^M =
      ((∑ i ∈ s, (2:ℕ)^(M-(r i).width) : ℕ) : F) := by
  rw [map_sum,sum_mul,Nat.cast_sum]
  refine sum_congr rfl fun i hi => ?_
  have split : (2:F)^M = 2^(r i).width * 2^(M-(r i).width) := by
    rw [← pow_add,Nat.add_sub_of_le (size i hi)]
  rw [split,← mul_assoc,center h,one_mul,Nat.cast_pow,Nat.cast_ofNat]

/--
id: F1046
from: [I0180]
keywords: [nonempty fiber, power of two, integer mass]

The cleared mass is positive on a nonempty set and bounded by its size times the largest denominator.
-/
theorem mass (s : Finset I) (hs : s.Nonempty) (r : I → Read J) (M : ℕ) :
    0 < ∑ i ∈ s, (2:ℕ)^(M-(r i).width) ∧
      ∑ i ∈ s, (2:ℕ)^(M-(r i).width) ≤ s.card * 2^M := by
  constructor
  · exact sum_pos (fun _ _ => by positivity) hs
  · simpa using (sum_le_sum (s := s) (f := fun i => (2:ℕ)^(M-(r i).width))
      (g := fun _ => (2:ℕ)^M) (fun _ _ => Nat.pow_le_pow_right (by decide) (Nat.sub_le _ _)))

/--
id: F1047
from: [I0180, F1045, F1046, F0666]
keywords: [paired slacks, missing key, polynomial nonvanishing]

A nonempty fiber with sufficiently small cleared mass cannot have identically zero total weight, even with unrestricted difference polynomials.
-/
theorem nonzero {p : ℕ} [CharP F p] (h : (2:F) ≠ 0) (s : Finset I) (hs : s.Nonempty)
    (r : I → Read J) (d : I → MvPolynomial J F) (M : ℕ)
    (size : ∀ i ∈ s, (r i).width ≤ M) (small : s.card * 2^M < p) :
    ∑ i ∈ s, weight (r i) (d i) ≠ 0 := by
  intro hz
  have a := cleared h s r d M size
  rw [hz,map_zero,zero_mul] at a
  have b := mass s hs r M
  exact Poles.missing (F := F) (p := p) _ ⟨b.1,b.2.trans_lt small⟩ a.symm

variable [Fintype F] [DecidableEq F]

/--
id: F1048
from: [I0180, F1043, F1047]
keywords: [Schwartz-Zippel, weighted multiplicity, cancellation]

For one fixed nonempty fiber the vanishing event costs at most the maximum address width plus eight field units.
-/
theorem vanish {p : ℕ} [CharP F p] (h : (2:F) ≠ 0) (s : Finset I) (hs : s.Nonempty)
    (r : I → Read (Fin n)) (d : I → MvPolynomial (Fin n) F) (M : ℕ)
    (size : ∀ i ∈ s, (r i).width ≤ M) (small : s.card * 2^M < p)
    (hd : ∀ i ∈ s, (d i).totalDegree ≤ 7) :
    bound (Q F) (M+8) (univ.filter fun x : (Fin n) → F =>
      ∑ i ∈ s, eval x (weight (r i) (d i)) = 0) := by
  have deg : (∑ i ∈ s, weight (r i) (d i)).totalDegree ≤ M+8 :=
    (totalDegree_finset_sum _ _).trans (Finset.sup_le fun i hi =>
      (degree _ _ (hd i hi)).trans (Nat.add_le_add_right (size i hi) _))
  have z := schwartz_zippel_totalDegree (nonzero h s hs r d M size small) univ
  have b := z.trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr deg) (by positivity))
  simp only [Fintype.piFinset_univ,card_univ,map_sum] at b
  have numeric := (div_le_div_iff₀ (by positivity) (by positivity)).mp b
  unfold bound Q
  rw [Fintype.card_fun,Fintype.card_fin]
  exact_mod_cast numeric


section Late
open LateResidues
def world (s t : Finset I) (u : I → F) (d : Finset F) :=
  s.image u ∪ t.image u ∪ d

def test (s t : Finset I) (u w : I → F) (d : Finset F) (c : F → F) (z μ : F) : Prop :=
  (∑ i ∈ s, w i / (z-u i)) + μ * (∑ i ∈ t, 1 / (z-u i)) =
    (∑ a ∈ d, c a / (z-a)) + μ * (t.card / z)

def wrong (s t : Finset I) (u w : I → F) (d : Finset F) (c e : F → F) : Prop :=
  (∃ i ∈ t, u i ≠ 0) ∨ (∃ i ∈ s, u i ∉ d) ∨
    (∑ i ∈ s, w i * e (u i)) ≠ ∑ a ∈ d, c a * e a

omit [Fintype F] [DecidableEq F] in
/--
id: F1049
from: [I0180]
keywords: [padding, rational sum, public correction]

If all padded keys are zero the unit rational sum on those rows is determined by their count.
-/
theorem compact (t : Finset I) (u : I → F) (z : F) (hz : ∀ i ∈ t, u i = 0) :
    (∑ i ∈ t, 1 / (z-u i)) = t.card / z := by
  rw [sum_congr rfl (g := fun _ => 1/z) (fun i hi => by rw [hz i hi, sub_zero])]
  simp [nsmul_eq_mul, div_eq_mul_inv]

omit [Fintype F] in
/--
id: F1050
from: [I0180, F1049, F0949]
keywords: [completeness, weighted lookup, padding]

Live residues and the public padding correction give the requested equation for valid keys.
-/
theorem honest (s t : Finset I) (u w : I → F) (d : Finset F) (z μ : F)
    (keys : ∀ i ∈ s, u i ∈ d) (zero : ∀ i ∈ t, u i = 0) :
    test s t u w d (bins s u w) z μ := by
  unfold test
  rw [compact t u z zero]
  simp only [div_eq_mul_inv]
  rw [regroup s u w d keys (fun a => (z-a)⁻¹)]

omit [Fintype F] in
/--
id: F1051
from: [I0180, F0949, F0952]
keywords: [common poles, partial fractions, zero padding]

Over the common domain a successful test implies a rational zero with separate live and padding discrepancies.
-/
theorem compare (s t : Finset I) (u w : I → F) (d : Finset F) (c : F → F) (z μ : F)
    (zero : 0 ∈ d) (ok : test s t u w d c z μ) :
    (∑ a ∈ world s t u d, (bins s u w a - pad d c a) / (z-a)) +
      μ * (∑ a ∈ world s t u d, (LateResidues.mass t u a -
        (if a = 0 then (t.card : F) else 0)) / (z-a)) = 0 := by
  let v := world s t u d
  have left : ∀ i ∈ s, u i ∈ v := fun _ hi =>
    mem_union_left _ (mem_union_left _ (mem_image_of_mem u hi))
  have right : ∀ i ∈ t, u i ∈ v := fun _ hi =>
    mem_union_left _ (mem_union_right _ (mem_image_of_mem u hi))
  have extend : (∑ a ∈ d, c a / (z-a)) = ∑ a ∈ v, pad d c a / (z-a) := by
    simpa using LateResidues.extend d v subset_union_right c (fun _ => 0) z 0
  have rhs0 : t.card / z = ∑ a ∈ v, (if a = 0 then (t.card : F) else 0) / (z-a) := by
    have hz : (0:F) ∈ v := mem_union_right _ zero
    rw [sum_eq_single_of_mem (0:F) hz (fun a _ ha => by simp [ha])]
    simp
  unfold test at ok
  rw [extend,rhs0] at ok
  simp only [div_eq_mul_inv] at ok
  rw [regroup s u w v left (fun a => (z-a)⁻¹),
      regroup t u (fun _ => 1) v right (fun a => (z-a)⁻¹)] at ok
  have b (a : F) : bins t u (fun _ => 1) a = LateResidues.mass t u a := by
    simp [bins, LateResidues.mass]
  simp only [b] at ok
  simp only [div_eq_mul_inv,sub_mul,sum_sub_distrib]
  linear_combination ok

omit [Fintype F] in
/--
id: F1052
from: [I0180, F0949, F0666]
keywords: [missing key, nonzero residue, wrong weighted read]

A nonzero padded key, a detected missing live key or an incorrect valid-domain read forces one coefficient to differ.
-/
theorem discrepancy {p : ℕ} [CharP F p] (s t : Finset I) (u w : I → F)
    (d : Finset F) (c e : F → F) (small : t.card < p)
    (live : (∀ i ∈ s, u i ∈ d) ∨ (∃ i ∈ s, u i ∉ d ∧ bins s u w (u i) ≠ 0))
    (bad : wrong s t u w d c e) :
    ∃ a ∈ world s t u d, bins s u w a - pad d c a ≠ 0 ∨
      LateResidues.mass t u a - (if a = 0 then (t.card : F) else 0) ≠ 0 := by
  rcases bad with ⟨i,hi,ne⟩|bad
  · refine ⟨u i,mem_union_left _ (mem_union_right _ (mem_image_of_mem u hi)),Or.inr ?_⟩
    rw [if_neg ne,sub_zero,LateResidues.mass]
    exact Poles.missing (p := p) _ ⟨card_pos.mpr ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩,
      lt_of_le_of_lt (card_filter_le _ _) small⟩
  rcases live with inside|⟨i,hi,miss,h⟩
  · have badSum := bad.resolve_left fun ⟨i, hi, miss⟩ => miss (inside i hi)
    rw [regroup s u w d inside] at badSum
    by_contra! empty
    apply badSum
    refine sum_congr rfl fun a ha => ?_
    have eq := sub_eq_zero.mp (empty a (mem_union_right _ ha)).1
    rw [eq,pad,if_pos ha]
  · refine ⟨u i,mem_union_left _ (mem_union_left _ (mem_image_of_mem u hi)),Or.inl ?_⟩
    rwa [pad,if_neg miss,sub_zero]

/--
id: F1053
from: [I0180, F1051, F1052, F0667, F1027]
keywords: [late commitment, rational comparison, conditional probability]

For a fixed prefix with a visible live error or all live keys in domain, a wrong accepted assertion costs at most the common pole count.
-/
theorem late {p : ℕ} [CharP F p] (s t : Finset I) (u w : I → F)
    (d : Finset F) (c e : F → F) (small : t.card < p) (zero : 0 ∈ d)
    (live : (∀ i ∈ s, u i ∈ d) ∨ (∃ i ∈ s, u i ∉ d ∧ bins s u w (u i) ≠ 0))
    (accept : Finset (F × F)) (off : ∀ y ∈ accept, y.1 ∉ world s t u d)
    (ok : ∀ y ∈ accept, test s t u w d c y.1 y.2)
    (bad : ∀ y ∈ accept, wrong s t u w d c e) :
    bound (Q F) (world s t u d).card accept := by
  by_cases active : accept.Nonempty
  · obtain ⟨y,hy⟩ := active
    obtain ⟨a,ha,ne⟩ := discrepancy s t u w d c e small live (bad y hy)
    exact Poles.risk _ (fun a => bins s u w a - pad d c a)
      (fun a => LateResidues.mass t u a - if a = 0 then (t.card : F) else 0)
      a ha ne accept off (fun v hv => compare s t u w d c _ _ zero (ok v hv))
  exact ComparisonRisk.none _ _ _ (fun v hv => active ⟨v,hv⟩)

noncomputable def reads (r : I → Read J) (f : I → MvPolynomial J F) (x : J → F) :=
  fun i => eval x (weight (r i) (f i))

/--
id: F1054
from: [I0180, F1048, F1053, F0534, F1026, F1029]
keywords: [adaptive residues, paired slacks, Schwartz-Zippel, padding]

Fix the keys and projection polynomials first. A single missing live fiber suffices regardless of the number of keys. The table may adapt to the entire prefix but precedes the two rational challenges.
-/
theorem risk {p : ℕ} [CharP F p] (h : (2:F) ≠ 0) (s t : Finset I) (u : I → F)
    (r : I → Read (Fin n)) (f : I → MvPolynomial (Fin n) F) (M : ℕ)
    (size : ∀ i ∈ s, (r i).width ≤ M) (small : s.card * 2^M < p)
    (hd : ∀ i ∈ s, (f i).totalDegree ≤ 7) (padSmall : t.card < p)
    (d : Finset F) (zero : 0 ∈ d) (c : ((Fin n) → F) → F → F) (e : F → F)
    (accept : Finset (((Fin n) → F) × F × F))
    (off : ∀ y ∈ accept, y.2.1 ∉ world s t u d)
    (ok : ∀ y ∈ accept, test s t u (reads r f y.1) d (c y.1) y.2.1 y.2.2)
    (bad : ∀ y ∈ accept, wrong s t u (reads r f y.1) d (c y.1) e) :
    bound (Q F) (M+8 + (world s t u d).card) accept := by
  have later (x : (Fin n) → F) (good : (∀ i ∈ s, u i ∈ d) ∨
      (∃ i ∈ s, u i ∉ d ∧ bins s u (reads r f x) (u i) ≠ 0)) :
      bound (Q F) (world s t u d).card (sectionAt accept x) :=
    late s t u (reads r f x) d (c x) e padSmall zero good _
      (fun y hy => off (x,y) (mem_filter.mp hy).2) (fun y hy => ok (x,y) (mem_filter.mp hy).2)
      (fun y hy => bad (x,y) (mem_filter.mp hy).2)
  by_cases all : ∀ i ∈ s, u i ∈ d
  · exact ComparisonRisk.liftLast _ _ _ fun x =>
      ComparisonRisk.grow _ (later x (.inl all)) (Nat.le_add_left _ _)
  push Not at all
  obtain ⟨i,hi,miss⟩ := all
  let k := fiber s u (u i)
  have sub : k ⊆ s := filter_subset _ _
  have hs : k.Nonempty := ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩
  have v := vanish h k hs r f M (fun j hj => size j (sub hj))
    (lt_of_le_of_lt (Nat.mul_le_mul_right _ (card_le_card sub)) small)
    (fun j hj => hd j (sub hj))
  refine Suffix.join _ _ _ _ _ v (fun x hx => later x (.inr ⟨i,hi,miss,?_⟩))
  intro hz
  exact hx (mem_filter.mpr ⟨mem_univ _,hz⟩)

/--
id: F1055
from: [I0180, F1054, F1026, F1032]
keywords: [conditional soundness, product identity, ideal random tape]

The ideal joint comparison charges the larger of the early degree cap and the live cancellation plus rational budget, assuming actual evaluations.
-/
theorem joint {K : Type*} {p : ℕ} [CharP F p] (h : (2:F) ≠ 0)
    (a : ℕ) (shift : K → ((Fin n) → F) → F) (lhs rhs : K → Polynomial F)
    (flat : ∀ k, ComparisonRisk.flat (shift k))
    (dl : ∀ k, (lhs k).natDegree ≤ a) (dr : ∀ k, (rhs k).natDegree ≤ a)
    (s t : Finset I) (u : I → F) (r : I → Read (Fin n)) (f : I → MvPolynomial (Fin n) F) (M : ℕ)
    (size : ∀ i ∈ s, (r i).width ≤ M) (small : s.card * 2^M < p)
    (hd : ∀ i ∈ s, (f i).totalDegree ≤ 7) (padSmall : t.card < p)
    (d : Finset F) (zero : 0 ∈ d) (c : ((Fin n) → F) → F → F) (e : F → F)
    (accept : Finset (((Fin n) → F) × F × F))
    (early : ∀ y ∈ accept, ∀ k, (lhs k).eval (shift k y.1) = (rhs k).eval (shift k y.1))
    (off : ∀ y ∈ accept, y.2.1 ∉ world s t u d)
    (ok : ∀ y ∈ accept, test s t u (reads r f y.1) d (c y.1) y.2.1 y.2.2)
    (bad : ∀ y ∈ accept, (∃ k, lhs k ≠ rhs k) ∨ wrong s t u (reads r f y.1) d (c y.1) e) :
    bound (Q F) (max a (M+8+(world s t u d).card)) accept := by
  by_cases prior : ∃ k, lhs k ≠ rhs k
  · obtain ⟨k,hk⟩ := prior
    exact ComparisonRisk.grow _ (ComparisonRisk.early accept _ _ _ a (flat k) (dl k)
      (dr k) hk (fun y hy => early y hy k)) (le_max_left _ _)
  exact ComparisonRisk.grow _ (risk h s t u r f M size small hd padSmall d zero c e
    accept off ok fun y hy => (bad y hy).resolve_left prior) (le_max_right _ _)

omit [Field F] [Fintype F] in
/--
id: F1056
from: [I0180]
keywords: [common poles, cardinality, lookup domain]

The combined pole count is at most the number of live and padded occurrences plus the domain size.
-/
theorem count (s t : Finset I) (u : I → F) (d : Finset F) :
    (world s t u d).card ≤ s.card + t.card + d.card :=
  (card_union_le _ _).trans (Nat.add_le_add_right ((card_union_le _ _).trans
    (Nat.add_le_add card_image_le card_image_le)) _)

end Late

omit [Fintype F] [DecidableEq F] in
/--
id: F1057
from: [I0180]
keywords: [counterexample, zero coefficient, paired slacks]

A specific draw can erase a read even though its polynomial is nonzero.
-/
theorem zeroMixer (r : Read J) (f : MvPolynomial J F) (x : J → F) (h : x r.mix = 0) :
    eval x (weight r f) = 0 := by
  simp [weight,coeff,h]

/--
id: F1058
from: [I0180]
keywords: [Qwen3-0.6B, comparison degree, logical traffic]

At 1,024 rows the mass fits the characteristic, the ideal maximum is unchanged, and the omitted four-byte read and write per occurrence and two signed planes have the stated logical sizes.
-/
theorem sizes :
    let n := 28*8*1024^2
    n * 2^20 < 2^64 - 59 ∧ (20+8 + (n + 65536)) = 234946588 ∧
      max 254803968 (20+8 + (n + 65536)) = 254803968 ∧
      n * 8 = 1879048192 ∧ 65536 * 2 * 2 = 262144 := by decide

end Akita.SlackWeights
