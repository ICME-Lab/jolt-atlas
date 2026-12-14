import Akita.Signs
import Mathlib.Data.Finset.Powerset
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Tactic.IntervalCases

/-! An honest selector response. The sampler chooses a support injectively
from at least 2^98 possibilities and uses a full Boolean sign cube. No
independence of different positions in a support is assumed. -/

namespace Akita.Orbit
open Finset

abbrev Pos := Fin 128
abbrev Slot := Fin 31
abbrev Signs := Slot → Bool
abbrev Draw (Ω : Type) := Ω × Signs

variable {Ω : Type} [Fintype Ω]

def support (c : Ω → Slot ↪ Pos) (u : Ω) := univ.image (c u)

def active (w : Pos → ℤ) := univ.filter fun i => w i ≠ 0

def Bounded (m : ℕ) (w : Pos → ℤ) := (∀ i, |w i| ≤ 1) ∧ (active w).card ≤ m

def Good := Bounded 8

def block (c : Ω → Slot ↪ Pos) (w : Pos → ℤ) (u : Draw Ω) : ℤ :=
  ∑ i, if u.2 i then w (c u.1 i) else -w (c u.1 i)

set_option maxRecDepth 1024 in
private theorem choose_bound : 8 * Nat.choose 127 30 ≤ 3 * (2:ℕ)^98 := by
  norm_num [Nat.choose_eq_factorial_div_factorial, Nat.factorial]

/--
id: F0072
from: [I0062, I0063]
keywords: [challenge support, strided orbit, inclusion count]

Counting supports after erasing a fixed position works for any
injective subfamily, including a truncated colexicographic sampler.
-/
theorem inclusion (c : Ω → Slot ↪ Pos) (inj : Function.Injective (support c))
    (large : 2^98 ≤ Fintype.card Ω) (x : Pos) :
    8 * #{u | x ∈ support c u} ≤ 3 * Fintype.card Ω := by
  let src := univ.filter fun u => x ∈ support c u
  let dst := (univ.erase x).powersetCard 30
  have h (u : Ω) (hu : u ∈ src) : x ∈ support c u := (mem_filter.mp hu).2
  have le : src.card ≤ dst.card := by
    apply card_le_card_of_injOn (fun u => (support c u).erase x)
    · intro u hu
      apply mem_powersetCard.mpr
      refine ⟨fun i hi => mem_erase.mpr ⟨(mem_erase.mp hi).1, mem_univ _⟩, ?_⟩
      rw [card_erase_of_mem (h u hu)]
      simp [support, card_image_of_injective _ (c u).injective, Slot]
    · intro a ha b hb he
      apply inj
      exact (insert_erase (h a ha)).symm.trans
        ((congrArg (insert x) he).trans (insert_erase (h b hb)))
  have card : dst.card = Nat.choose 127 30 := by
    simp [dst, card_powersetCard, Pos]
  rw [card] at le
  exact (Nat.mul_le_mul_left 8 le).trans (choose_bound.trans (Nat.mul_le_mul_left 3 large))

def hits (c : Ω → Slot ↪ Pos) (w : Pos → ℤ) (u : Ω) :=
  (univ.filter fun i => w (c u i) ≠ 0).card

omit [Fintype Ω] in
private theorem inter (c : Ω → Slot ↪ Pos) (w : Pos → ℤ) (u : Ω) :
    hits c w u = ((active w).filter fun j => j ∈ support c u).card := by
  unfold hits
  rw [← card_image_of_injective _ (c u).injective]
  apply congrArg Finset.card
  ext j
  simp only [mem_image, mem_filter, active, support, mem_univ, true_and]
  constructor
  · rintro ⟨i,h,rfl⟩
    exact ⟨h,i,rfl⟩
  · rintro ⟨h,i,rfl⟩
    exact ⟨i,h,rfl⟩

/--
id: F0088
from: [I0063, I0066, F0073]
keywords: [challenge support, concentration bound, incidence count]

A double count of active positions against the family of supports.
-/
theorem incidence (c : Ω → Slot ↪ Pos) (w : Pos → ℤ) :
    (∀ u, hits c w u ≤ (active w).card) ∧
    (∑ u, hits c w u) = ∑ j ∈ active w, #{u | j ∈ support c u} := by
  refine ⟨fun u => by rw [inter]; exact card_filter_le _ _, ?_⟩
  calc
    _ = ∑ u, ∑ j ∈ active w, if j ∈ support c u then 1 else 0 := by
      simp only [sum_boole, Nat.cast_id, inter]
    _ = _ := by rw [sum_comm]; simp only [sum_boole, Nat.cast_id]

/--
id: F0073
from: [I0062, I0063, F0072]
keywords: [challenge support, strided orbit, nonzero positions]

A strided orbit meets at most eight nonzero positions, and the mean
number hit by one challenge is at most three.
-/
theorem hit_count (c : Ω → Slot ↪ Pos) (inj : Function.Injective (support c))
    (large : 2^98 ≤ Fintype.card Ω) (w : Pos → ℤ) (hw : Good w) :
    (∀ u, hits c w u ≤ 8) ∧ (∑ u, hits c w u) ≤ 3 * Fintype.card Ω := by
  obtain ⟨point, e⟩ := incidence c w
  refine ⟨fun u => (point u).trans hw.2, ?_⟩
  have b : 8 * (∑ u, hits c w u) ≤ 8 * (3 * Fintype.card Ω) := by
    rw [e, mul_sum]
    refine (sum_le_sum fun j _ => inclusion c inj large j).trans ?_
    rw [sum_const, smul_eq_mul]
    exact Nat.mul_le_mul_right _ hw.2
  omega

private theorem tilt (r : ℚ) (hr : 0 < r) {I : Type} [Fintype I] (f : I → ℤ) :
    r^(∑ i, f i) = ∏ i, r^(f i) := by
  classical
  suffices ∀ s : Finset I, r^(∑ i ∈ s, f i) = ∏ i ∈ s, r^(f i) from this univ
  intro s
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [sum_insert ha, prod_insert ha, zpow_add₀ hr.ne', ih]

omit [Fintype Ω] in
/--
id: F0089
from: [I0063, I0066, F0074]
keywords: [challenge support, concentration bound, conditional moment]

Conditional signed moment for any positive rational tilt and unit contributions.
-/
theorem conditional (r : ℚ) (hr : 0 < r) (c : Ω → Slot ↪ Pos) (w : Pos → ℤ) (hw : ∀ i, |w i| ≤ 1)
    (u : Ω) :
    (∑ s : Signs, r^(block c w (u,s))) =
      (Fintype.card Signs : ℚ) * ((r+r⁻¹)/2)^(hits c w u) := by
  let f (i : Slot) (b : Bool) := r^(if b then w (c u i) else -w (c u i))
  have each (i : Slot) : (∑ b, f i b) = 2 * if w (c u i) ≠ 0 then (r+r⁻¹)/2 else 1 := by
    have small := abs_le.mp (hw (c u i))
    have h : w (c u i) = -1 ∨ w (c u i) = 0 ∨ w (c u i) = 1 := by omega
    rcases h with h|h|h <;> simp [f,h] <;> ring
  calc
    _ = ∏ i, ∑ b, f i b := by
      rw [Fintype.prod_sum (κ := fun _ => Bool) f]
      exact sum_congr rfl fun s _ => tilt r hr _
    _ = _ := by
      simp only [each, prod_mul_distrib, prod_const, card_univ]
      rw [prod_ite, prod_const, prod_const_one, mul_one]
      simp only [hits, Signs, Fintype.card_fun, Fintype.card_bool, Nat.cast_pow, Nat.cast_ofNat]

/--
id: F0074
from: [I0063, F0045, F0073]
keywords: [challenge support, strided orbit, block moment]

A rational moment bound for one challenge, averaged over both support
and signs. It does not require sampling a uniform full shell.
-/
theorem block_moment (c : Ω → Slot ↪ Pos) (inj : Function.Injective (support c))
    (large : 2^98 ≤ Fintype.card Ω) (w : Pos → ℤ) (hw : Good w) :
    (∑ u : Draw Ω, (5/4 : ℚ)^(block c w u)) ≤ (Fintype.card (Draw Ω) : ℚ) * (433/400) := by
  obtain ⟨point, mean⟩ := hit_count c inj large w hw
  have chord (k : ℕ) (hk : k ≤ 8) : (41/40 : ℚ)^k ≤ 1 + 11/400 * k := by
    interval_cases k <;> norm_num
  have avg : (∑ u, (hits c w u : ℚ)) ≤ 3 * (Fintype.card Ω : ℚ) := by exact_mod_cast mean
  rw [Fintype.sum_prod_type]
  have t : ((5/4:ℚ) + (5/4:ℚ)⁻¹)/2 = 41/40 := by norm_num
  simp only [conditional (5/4) (by norm_num) c w hw.1, t, ← mul_sum]
  calc
    _ ≤ (Fintype.card Signs : ℚ) * ∑ u, (1 + 11/400 * (hits c w u : ℚ)) :=
      mul_le_mul_of_nonneg_left (sum_le_sum fun u _ => chord _ (point u)) (by positivity)
    _ ≤ (Fintype.card Signs : ℚ) *
        ((Fintype.card Ω : ℚ) + 11/400 * (3 * (Fintype.card Ω : ℚ))) := by
      rw [sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one, ← mul_sum]
      gcongr
    _ = _ := by rw [Fintype.card_prod, Nat.cast_mul]; ring

variable {B J : Type} [Fintype B] [DecidableEq B] [Fintype J]

def total (c : Ω → Slot ↪ Pos) (w : B → Pos → ℤ) (u : B → Draw Ω) :=
  ∑ b, block c (w b) (u b)

private theorem sum_moment (c : Ω → Slot ↪ Pos) (m : ℕ) (r μ : ℚ) (hr : 1 ≤ r) (hμ : 1 ≤ μ)
    (moment : ∀ v, Bounded m v →
      (∑ u : Draw Ω, r^(block c v u)) ≤ (Fintype.card (Draw Ω) : ℚ) * μ)
    (w : B → Pos → ℤ) (hw : ∀ b, Bounded m (w b))
    (S : Finset B) (size : S.card ≤ 256) (off : ∀ b ∉ S, w b = 0) :
    (∑ u : B → Draw Ω, r^(total c w u)) ≤
      (Fintype.card (B → Draw Ω) : ℚ) * μ^256 := by
  have pos : 0 < r := lt_of_lt_of_le zero_lt_one hr
  let f (b : B) (u : Draw Ω) := r^(block c (w b) u)
  have per (b : B) : (∑ u, f b u) ≤
      (Fintype.card (Draw Ω) : ℚ) * (if b ∈ S then μ else 1) := by
    by_cases hb : b ∈ S
    · rw [if_pos hb]
      exact moment _ (hw b)
    · simp [f, block, off b hb, hb]
  calc
    _ = ∏ b, ∑ u, f b u := by
      rw [Fintype.prod_sum (κ := fun _ => Draw Ω) f]
      exact sum_congr rfl fun u _ => tilt r pos _
    _ ≤ ∏ b, (Fintype.card (Draw Ω) : ℚ) * (if b ∈ S then μ else 1) := by
      apply prod_le_prod _ (fun b _ => per b)
      exact fun b _ => sum_nonneg fun u _ => by unfold f; positivity
    _ = (Fintype.card (B → Draw Ω) : ℚ) * μ^S.card := by
      rw [prod_mul_distrib, prod_const, card_univ, prod_ite, prod_const,
        prod_const_one, mul_one, Fintype.card_fun, Nat.cast_pow]
      simp only [filter_mem_eq_inter, univ_inter]
    _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hμ size) (by positivity)

omit [Fintype Ω] [DecidableEq B] in
private theorem neg (c : Ω → Slot ↪ Pos) (w : B → Pos → ℤ) (u : B → Draw Ω) :
    total c (-w) u = -total c w u := by
  unfold total
  rw [← sum_neg_distrib]
  apply sum_congr rfl
  intro b _
  unfold block
  rw [← sum_neg_distrib]
  exact sum_congr rfl fun i _ => by simp [apply_ite Neg.neg]

/--
id: F0090
from: [I0050, I0066, F0075]
keywords: [challenge support, concentration bound, two-sided tail]

Propagate a block moment to a two-sided bound on all output coordinates.
-/
theorem joint_of_moment (c : Ω → Slot ↪ Pos) (m : ℕ) (r μ : ℚ) (hr : 1 ≤ r) (hμ : 1 ≤ μ)
    (moment : ∀ v, Bounded m v →
      (∑ u : Draw Ω, r^(block c v u)) ≤ (Fintype.card (Draw Ω) : ℚ) * μ)
    (w : J → B → Pos → ℤ) (hw : ∀ j b, Bounded m (w j b))
    (S : J → Finset B) (size : ∀ j, (S j).card ≤ 256) (off : ∀ j b, b ∉ S j → w j b = 0)
    (L : ℕ) (bad : Finset (B → Draw Ω))
    (hit : ∀ u ∈ bad, ∃ j, (L : ℤ) ≤ |total c (w j) u|) :
    (bad.card : ℚ) * r^L ≤ (Fintype.card J : ℚ) *
      (2 * ((Fintype.card (B → Draw Ω) : ℚ) * μ^256)) := by
  have pos : 0 < r := lt_of_lt_of_le zero_lt_one hr
  let f (j : J) (u : B → Draw Ω) := r^(total c (w j) u) + r^(total c (-(w j)) u)
  have step (u) (hu : u ∈ bad) : r^L ≤ ∑ j, f j u := by
    obtain ⟨j,hj⟩ := hit u hu
    apply le_trans _ (single_le_sum (f := fun i => f i u) (fun _ _ => by unfold f; positivity)
      (mem_univ j))
    dsimp only [f]
    rw [neg, ← zpow_natCast]
    rcases le_abs.mp hj with h|h
    · exact le_add_of_le_of_nonneg (zpow_le_zpow_right₀ hr h) (by positivity)
    · exact le_add_of_nonneg_of_le (by positivity) (zpow_le_zpow_right₀ hr h)
  have each (j : J) : (∑ u, f j u) ≤
      2 * ((Fintype.card (B → Draw Ω) : ℚ) * μ^256) := by
    unfold f
    rw [sum_add_distrib, two_mul]
    apply add_le_add (sum_moment c m r μ hr hμ moment _ (hw j) _ (size j) (off j))
    apply sum_moment c m r μ hr hμ moment _ _ _ (size j)
    · intro b hb
      simp [off j b hb]
    · intro b
      simpa only [Bounded, active, Pi.neg_apply, abs_neg, ne_eq, neg_eq_zero] using hw j b
  calc
    _ = ∑ _ ∈ bad, r^L := by rw [sum_const, nsmul_eq_mul]
    _ ≤ ∑ u ∈ bad, ∑ j, f j u := sum_le_sum step
    _ ≤ ∑ u, ∑ j, f j u := sum_le_sum_of_subset_of_nonneg (subset_univ _)
      fun _ _ _ => sum_nonneg fun _ _ => by unfold f; positivity
    _ = ∑ j, ∑ u, f j u := sum_comm
    _ ≤ ∑ _ : J, 2 * ((Fintype.card (B → Draw Ω) : ℚ) * μ^256) :=
      sum_le_sum fun j _ => each j
    _ = _ := by rw [sum_const, card_univ, nsmul_eq_mul]

/--
id: F0075
from: [I0063, F0047, F0074]
keywords: [challenge support, strided orbit, honest rejection]

Joint honest rejection bound. Each coefficient may use any 256 of
the independent blocks. Coefficients can share all their challenges.
-/
theorem joint (c : Ω → Slot ↪ Pos) (inj : Function.Injective (support c))
    (large : 2^98 ≤ Fintype.card Ω) (w : J → B → Pos → ℤ) (hw : ∀ j b, Good (w j b))
    (S : J → Finset B) (size : ∀ j, (S j).card ≤ 256) (off : ∀ j b, b ∉ S j → w j b = 0)
    (L : ℕ) (bad : Finset (B → Draw Ω))
    (hit : ∀ u ∈ bad, ∃ j, (L : ℤ) ≤ |total c (w j) u|) :
    (bad.card : ℚ) * (5/4)^L ≤ (Fintype.card J : ℚ) *
      (2 * ((Fintype.card (B → Draw Ω) : ℚ) * (433/400)^256)) := by
  exact joint_of_moment c 8 (5/4) (433/400) (by norm_num) (by norm_num)
    (block_moment c inj large) w hw S size off L bad hit

/--
id: F0076
from: [I0062, I0063, F0075]
keywords: [challenge support, strided orbit, ring dimension 1024]

Seventeen tables with 2048 positions and ring dimension 1024.
Three balanced base-eight digits cover every integer of magnitude below 220.
-/
theorem v16 (c : Ω → Slot ↪ Pos) (inj : Function.Injective (support c))
    (large : 2^98 ≤ Fintype.card Ω) (w : J → B → Pos → ℤ) (hw : ∀ j b, Good (w j b))
    (S : J → Finset B) (size : ∀ j, (S j).card ≤ 256) (off : ∀ j b, b ∉ S j → w j b = 0)
    (count : Fintype.card J ≤ 17*2048*1024) (bad : Finset (B → Draw Ω))
    (hit : ∀ u ∈ bad, ∃ j, 220 ≤ |total c (w j) u|) :
    32768 * bad.card ≤ Fintype.card (B → Draw Ω) := by
  have h := joint c inj large w hw S size off 220 bad hit
  have m : (Fintype.card J : ℚ) ≤ 17*2048*1024 := by exact_mod_cast count
  have cap : 32768 * (17*2048*1024 * (2 * (433/400:ℚ)^256)) ≤ (5/4:ℚ)^220 := by norm_num
  suffices 32768 * (bad.card : ℚ) ≤ (Fintype.card (B → Draw Ω) : ℚ) by exact_mod_cast this
  apply le_of_mul_le_mul_right _ (by positivity : 0 < (5/4:ℚ)^220)
  rw [mul_assoc]
  refine (mul_le_mul_of_nonneg_left h (by norm_num : (0:ℚ) ≤ 32768)).trans ?_
  calc
    _ ≤ 32768 * (17*2048*1024 * (2 * ((Fintype.card (B → Draw Ω) : ℚ) *
        (433/400)^256))) := by gcongr
    _ = (Fintype.card (B → Draw Ω) : ℚ) * (32768 * (17*2048*1024 * (2 * (433/400)^256))) := by
      ac_rfl
    _ ≤ _ := mul_le_mul_of_nonneg_left cap (by positivity)

end Akita.Orbit
