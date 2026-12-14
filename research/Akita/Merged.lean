import Akita.Signed
import Mathlib.Order.Interval.Finset.Fin

/-! A colex prefix, as used without operator-norm rejection. The sampler
contract is its ranking equation. It implies support injectivity. -/

namespace Akita.Merged
open Finset Orbit

abbrev Rank := Fin (2^98)
abbrev Code := Rank → Slot ↪ Pos

def rank (s : Finset Pos) := ∑ i ∈ s, Nat.choose i.val (s.filter fun j => j ≤ i).card
def Ranked (c : Code) := ∀ u, rank (support c u) = u.val

private theorem max_bound (s : Finset Pos) (x : Pos) (hx : x ∈ s) :
    Nat.choose x.val s.card ≤ rank s := by
  let m := s.max' ⟨x,hx⟩
  have hm : m ∈ s := max'_mem _ _
  have le (j : Pos) (h : j ∈ s) : j ≤ m := le_max' _ _ h
  have top : (s.filter fun j => j ≤ m) = s := filter_true_of_mem le
  refine (Nat.choose_le_choose _ (show x.val ≤ m.val from le x hx)).trans ?_
  unfold rank
  have h := single_le_sum (f := fun i : Pos => Nat.choose i.val (s.filter fun j => j ≤ i).card)
    (fun _ _ => Nat.zero_le _) hm
  simpa only [top] using h

private theorem erase_top (s : Finset Pos) (x : Pos) (hx : x ∈ s)
    (top : ∀ j ∈ s, j ≤ x) : rank s = Nat.choose x.val s.card + rank (s.erase x) := by
  unfold rank
  rw [← add_sum_erase s _ hx, filter_true_of_mem top]
  congr 1
  apply sum_congr rfl
  intro i hi
  have lt : i < x := lt_of_le_of_ne (top i (mem_erase.mp hi).2) (mem_erase.mp hi).1
  have eq : (s.filter fun j => j ≤ i) = (s.erase x).filter fun j => j ≤ i := by
    ext j
    simp only [mem_filter, mem_erase]
    exact ⟨fun h => ⟨⟨ne_of_lt (h.2.trans_lt lt), h.1⟩, h.2⟩, fun h => ⟨h.1.2, h.2⟩⟩
  rw [eq]

set_option maxRecDepth 1024 in
private theorem binom :
    2^98 ≤ Nat.choose 127 31 ∧ 2^98 ≤ Nat.choose 126 31 + Nat.choose 123 30 ∧
    4 * (Nat.choose 125 30 + Nat.choose 122 29) ≤ 2^98 ∧
    4 * Nat.choose 123 30 ≤ 2^98 := by
  norm_num [Nat.choose_eq_factorial_div_factorial, Nat.factorial]

private theorem size (c : Code) (u : Rank) : (support c u).card = 31 := by
  simp [support, card_image_of_injective _ (c u).injective, Slot]

/--
id: F0091
from: [I0066, F0072]
keywords: [truncated colex, signed response, support cover]

A two-part cover of the truncated colex family.
-/
theorem cover (c : Code) (hc : Ranked c) (u : Rank) :
    (126 ∉ support c u → support c u ⊆ Iio 126) ∧
    (126 ∈ support c u → (support c u).erase 126 ⊆ Iio 123) := by
  have h : rank (support c u) < 2^98 := by rw [hc u]; exact u.isLt
  have top (x : Pos) (hx : x ∈ support c u) : x ≤ 126 := by
    by_contra! large
    have lower : 127 ≤ x.val := Nat.succ_le_of_lt large
    have bound := max_bound _ _ hx
    rw [size c u] at bound
    exact (lt_irrefl _) (lt_of_le_of_lt
      (binom.1.trans ((Nat.choose_le_choose 31 lower).trans bound)) h)
  constructor
  · exact fun hn x hx => mem_Iio.mpr (lt_of_le_of_ne (top x hx) (fun e => hn (e ▸ hx)))
  · intro yes x hx
    apply mem_Iio.mpr
    by_contra! large
    have lower : 123 ≤ x.val := large
    have bound := max_bound _ _ hx
    rw [card_erase_of_mem yes, size] at bound
    rw [erase_top _ _ yes top, size] at h
    exact (lt_irrefl _) (lt_of_le_of_lt
      (binom.2.1.trans (Nat.add_le_add_left ((Nat.choose_le_choose 30 lower).trans bound) _)) h)

private theorem restricted (S : Finset Rank) (f : Rank → Finset Pos)
    (inj : Set.InjOn f ↑S) (a : Pos) (k : ℕ)
    (subset : ∀ u ∈ S, f u ⊆ Iio a) (size' : ∀ u ∈ S, (f u).card = k+1) (x : Pos)
    (hit : ∀ u ∈ S, x ∈ f u) :
    S.card ≤ Nat.choose (a.val-1) k := by
  by_cases h : S.Nonempty
  · obtain ⟨v,hv⟩ := h
    have hx := subset v hv (hit v hv)
    have le : S.card ≤ (((Iio a).erase x).powersetCard k).card := by
      apply card_le_card_of_injOn (fun u => (f u).erase x)
      · intro u hu
        apply mem_powersetCard.mpr
        exact ⟨erase_subset_erase _ (subset u hu), by rw [card_erase_of_mem (hit u hu), size' u hu,
          Nat.add_sub_cancel]⟩
      · intro u hu w hw eq
        apply inj hu hw
        exact (insert_erase (hit u hu)).symm.trans
          ((congrArg (insert x) eq).trans (insert_erase (hit w hw)))
    rwa [card_powersetCard, card_erase_of_mem hx, Fin.card_Iio] at le
  · simp [not_nonempty_iff_eq_empty.mp h]

/--
id: F0092
from: [I0066, F0091]
keywords: [truncated colex, signed response, marginal probability]

Every position occurs in at most a quarter of all ranks, even though
the ranks are only a prefix of the 31-subsets.
-/
theorem marginal (c : Code) (hc : Ranked c) (x : Pos) :
    4 * #{u | x ∈ support c u} ≤ Fintype.card Rank := by
  let S := univ.filter fun u => x ∈ support c u
  let T := S.filter fun u => 126 ∈ support c u
  let A := S.filter fun u => 126 ∉ support c u
  have hs : T.card + A.card = S.card := card_filter_add_card_filter_not (s := S) (fun u => 126 ∈ support c u)
  have inj : Function.Injective (support c) := by
    intro u v eq
    exact Fin.ext ((hc u).symm.trans ((congrArg rank eq).trans (hc v)))
  have ha : A.card ≤ Nat.choose 125 30 := by
    apply restricted A (support c) inj.injOn 126 30 _ _ x
    · exact fun u hu => (mem_filter.mp (mem_filter.mp hu).1).2
    · exact fun u hu => (cover c hc u).1 (mem_filter.mp hu).2
    · exact fun u _ => size _ _
  let f (u : Rank) := (support c u).erase 126
  have yes (u : Rank) (hu : u ∈ T) : 126 ∈ support c u := (mem_filter.mp hu).2
  have gi : Set.InjOn f ↑T := by
    intro u hu v hv e
    apply inj
    exact (insert_erase (yes u hu)).symm.trans
      ((congrArg (insert 126) e).trans (insert_erase (yes v hv)))
  have sub (u : Rank) (hu : u ∈ T) : f u ⊆ Iio 123 := (cover c hc u).2 (yes u hu)
  have sz (u : Rank) (hu : u ∈ T) : (f u).card = 30 := by
    unfold f
    rw [card_erase_of_mem (yes u hu), size]
  change 4 * S.card ≤ Fintype.card Rank
  rw [← hs, Fintype.card_fin]
  by_cases e : x = 126
  · have z : A = ∅ := by
      apply eq_empty_of_forall_notMem
      intro u hu
      exact (mem_filter.mp hu).2 (e ▸ (mem_filter.mp (mem_filter.mp hu).1).2)
    have ht : T.card ≤ ((Iio (123:Pos)).powersetCard 30).card :=
      card_le_card_of_injOn f (fun u hu => mem_powersetCard.mpr ⟨sub u hu, sz u hu⟩) gi
    rw [card_powersetCard, Fin.card_Iio, show (123:Pos).val = 123 by rfl] at ht
    rw [z, card_empty, add_zero]
    exact (Nat.mul_le_mul_left 4 ht).trans binom.2.2.2
  · have ht : T.card ≤ Nat.choose 122 29 :=
      restricted T f gi 123 29 sub sz x (fun u hu =>
        mem_erase.mpr ⟨e, (mem_filter.mp (mem_filter.mp hu).1).2⟩)
    rw [add_comm]
    exact (Nat.mul_le_mul_left 4 (Nat.add_le_add ha ht)).trans binom.2.2.1

/--
id: F0093
from: [I0066, F0087, F0088, F0089, F0092]
keywords: [truncated colex, signed response, block moment]

The one-block moment bound for all signed tables with sixteen active positions.
-/
theorem moment (c : Code) (hc : Ranked c) (w : Pos → ℤ) (hw : Bounded 16 w) :
    (∑ u : Draw Rank, (6/5 : ℚ)^(block c w u)) ≤ (Fintype.card (Draw Rank) : ℚ) * (269/250) := by
  obtain ⟨point, e⟩ := incidence c w
  have b : 4 * (∑ u, hits c w u) ≤ 16 * Fintype.card Rank := by
    rw [e, mul_sum]
    refine (sum_le_sum fun j _ => marginal c hc j).trans ?_
    rw [sum_const, smul_eq_mul]
    exact Nat.mul_le_mul_right _ hw.2
  have chord (k : ℕ) (hk : k ≤ 16) : (61/60 : ℚ)^k ≤ 1 + 19/1000 * k := by
    interval_cases k <;> norm_num
  have mean : (∑ u, hits c w u) ≤ 4 * Fintype.card Rank := by omega
  have avg : (∑ u, (hits c w u : ℚ)) ≤ 4 * (Fintype.card Rank : ℚ) := by exact_mod_cast mean
  rw [Fintype.sum_prod_type]
  have t : ((6/5:ℚ) + (6/5:ℚ)⁻¹)/2 = 61/60 := by norm_num
  simp only [conditional (6/5) (by norm_num) c w hw.1, t, ← mul_sum]
  calc
    _ ≤ (Fintype.card Signs : ℚ) * ∑ u, (1 + 19/1000 * (hits c w u : ℚ)) :=
      mul_le_mul_of_nonneg_left (sum_le_sum fun u _ => chord _ ((point u).trans hw.2))
        (by positivity)
    _ ≤ (Fintype.card Signs : ℚ) *
        ((Fintype.card Rank : ℚ) + 19/1000 * (4 * (Fintype.card Rank : ℚ))) := by
      rw [sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one, ← mul_sum]
      gcongr
    _ = _ := by rw [Fintype.card_prod, Nat.cast_mul]; ring

variable {B J : Type} [Fintype B] [DecidableEq B] [Fintype J]

/--
id: F0094
from: [I0066, F0090, F0093]
keywords: [truncated colex, signed response, overflow probability]

Simultaneous honest overflow probabilities for nine 29-variable tables.
The second option uses a public shift by 36 in all linear checks.
-/
theorem tail (c : Code) (hc : Ranked c)
    (w : J → B → Pos → ℤ) (hw : ∀ j b, Bounded 16 (w j b))
    (S : J → Finset B) (size' : ∀ j, (S j).card ≤ 256) (off : ∀ j b, b ∉ S j → w j b = 0)
    (count : Fintype.card J ≤ 9*2048*1024) (bad : Finset (B → Draw Rank))
    (L K : ℕ) (mode : (L = 220 ∧ K = 50) ∨ (L = 256 ∧ K = 32768))
    (hit : ∀ u ∈ bad, ∃ j, (L : ℤ) ≤ |total c (w j) u|) :
    K * bad.card ≤ Fintype.card (B → Draw Rank) := by
  have h := joint_of_moment c 16 (6/5) (269/250) (by norm_num) (by norm_num)
    (moment c hc) w hw S size' off L bad hit
  have m : (Fintype.card J : ℚ) ≤ 9*2048*1024 := by exact_mod_cast count
  have cap : (K:ℚ) * (9*2048*1024 * (2 * (269/250:ℚ)^256)) ≤ (6/5:ℚ)^L := by
    rcases mode with ⟨rfl,rfl⟩|⟨rfl,rfl⟩ <;> norm_num
  suffices (K:ℚ) * (bad.card : ℚ) ≤ (Fintype.card (B → Draw Rank) : ℚ) by exact_mod_cast this
  apply le_of_mul_le_mul_right _ (by positivity : 0 < (6/5:ℚ)^L)
  rw [mul_assoc]
  refine (mul_le_mul_of_nonneg_left h (by positivity : (0:ℚ) ≤ K)).trans ?_
  calc
    _ ≤ K * (9*2048*1024 * (2 * ((Fintype.card (B → Draw Rank) : ℚ) *
        (269/250)^256))) := by gcongr
    _ = (Fintype.card (B → Draw Rank) : ℚ) * (K * (9*2048*1024 * (2 * (269/250)^256))) := by
      ac_rfl
    _ ≤ _ := mul_le_mul_of_nonneg_left cap (by positivity)

/--
id: F0095
from: [I0064, I0066, F0080]
keywords: [truncated colex, signed response, centering offset]

The same additive offset is used in every coordinate of the response.
-/
theorem centered (z : ℤ) : (-256 ≤ z ∧ z ≤ 255) ↔
    ∃ a b c : ℤ, (-4 ≤ a ∧ a ≤ 3) ∧ (-4 ≤ b ∧ b ≤ 3) ∧ (-4 ≤ c ∧ c ≤ 3) ∧
      z = 36 + a + 8*b + 64*c := by
  rw [show (-256 ≤ z ∧ z ≤ 255) ↔ (-292 ≤ z - 36 ∧ z - 36 ≤ 219) by omega,
    Selector.octal]
  exact exists_congr fun _ => exists_congr fun _ => exists_congr fun _ => by omega

end Akita.Merged
