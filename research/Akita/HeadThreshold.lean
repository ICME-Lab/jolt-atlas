import Akita.HeadCover
import Mathlib.Data.Nat.Sqrt

/-! A threshold computed by both parties for a one-step vocabulary cover.
This proves the integer implication and the linear forms. It does not
assume completeness of the representative search for all prompts. -/
namespace Akita.HeadThreshold
open HeadCover Finset
variable {D I J G K : Type*} [Fintype D]

/--
id: F0553
from: [I0132, F0543]
keywords: [vocabulary projection, norm buckets, diagonal scaling]

Integer scale pairs preserve a dot product up to a common positive factor.
-/
theorem scaled (c d w x : D → ℤ) (C : ℤ) (same : ∀ j, c j * d j = C) :
    dot (fun j => c j * w j) (fun j => d j * x j) = C * dot w x := by
  unfold dot
  rw [mul_sum]
  refine sum_congr rfl (fun j _ => ?_)
  rw [← same j]
  ring

/--
id: F0554
from: [I0132, F0544, F0553]
keywords: [vocabulary projection, norm buckets, scaled norm bound]

An equivalent diagonal coordinate system can change the norm certificate without changing the inference.
-/
theorem scaledBound (c d w x : D → ℤ) (C r b : ℤ)
    (pos : 0 < C) (same : ∀ j, c j * d j = C)
    (norm : HeadCover.sq (fun j => c j * w j) ≤ r) (sign : 0 ≤ b)
    (budget : r * HeadCover.sq (fun j => d j * x j) ≤ (C*b)^2) : dot w x ≤ b := by
  have e := HeadCover.bound _ _ _ _ norm (mul_nonneg pos.le sign) budget
  rw [scaled _ _ _ _ _ same] at e
  exact le_of_mul_le_mul_left e pos

def ceilRoot (t : ℕ) : ℕ :=
  let s := Nat.sqrt t
  if s^2 < t then s+1 else s

/--
id: F0555
from: [I0133]
keywords: [vocabulary projection, norm buckets, integer square root]

The rounded-up integer square root is the smallest sufficient nonnegative budget.
-/
theorem rootNat (t b : ℕ) : ceilRoot t ≤ b ↔ t ≤ b^2 := by
  have h := Nat.sqrt_le' t
  have v := Nat.lt_succ_sqrt' t
  simp only [ceilRoot]
  split
  · constructor
    · intro hb
      exact v.le.trans (Nat.pow_le_pow_left hb 2)
    · intro ht
      by_contra! e
      have u : b ≤ t.sqrt := by omega
      have m := Nat.pow_le_pow_left u 2
      omega
  · have same : t = t.sqrt^2 := by omega
    constructor
    · exact fun hb => same.le.trans (Nat.pow_le_pow_left hb 2)
    · intro ht
      by_contra! e
      have l : b^2 < t.sqrt^2 := Nat.pow_lt_pow_left e (by decide : 2 ≠ 0)
      omega

/--
id: F0556
from: [I0133, F0546, F0555]
keywords: [vocabulary projection, norm buckets, signed inequality]

The signed inequality is exactly the positive-budget test including the zero case.
-/
theorem rootInt (t b : ℤ) (pos : 0 ≤ t) :
    (ceilRoot t.toNat : ℤ) ≤ b ↔ 0 ≤ b ∧ t ≤ b^2 := by
  by_cases h : 0 ≤ b
  · rw [and_iff_right h]
    have v := rootNat t.toNat b.toNat
    have equiv : (ceilRoot t.toNat : ℤ) ≤ (b.toNat : ℤ) ↔
        (t.toNat : ℤ) ≤ (b.toNat : ℤ)^2 := by exact_mod_cast v
    simpa only [Int.toNat_of_nonneg h,Int.toNat_of_nonneg pos] using equiv
  · omega

def rawLimit (p h t z : ℤ) : ℤ := (p*t - (ceilRoot z.toNat : ℤ)) / h

/--
id: F0557
from: [I0133, F0556]
keywords: [vocabulary projection, norm buckets, floor division, score threshold]

Integer floor division implements the largest admissible representative score for a positive multiplier.
-/
theorem exactThreshold (p h t z u : ℤ) (positive : 0 < h) (pos : 0 ≤ z) :
    u ≤ rawLimit p h t z ↔ 0 ≤ p*t-h*u ∧ z ≤ (p*t-h*u)^2 := by
  rw [← rootInt z _ pos]
  unfold rawLimit
  rw [Int.le_ediv_iff_mul_le positive, mul_comm u h]
  omega

/--
id: F0558
from: [I0133, F0557]
keywords: [vocabulary projection, norm buckets, tight threshold]

Increasing the computed threshold by a single unit exceeds the certificate budget.
-/
theorem sharp (p h t z : ℤ) (positive : 0 < h) (pos : 0 ≤ z) :
    let s := rawLimit p h t z
    (0 ≤ p*t-h*s ∧ z ≤ (p*t-h*s)^2) ∧
      ¬ (0 ≤ p*t-h*(s+1) ∧ z ≤ (p*t-h*(s+1))^2) := by
  dsimp only
  rw [← exactThreshold _ _ _ _ _ positive pos, ← exactThreshold _ _ _ _ _ positive pos]
  omega

/--
id: F0559
from: [I0133, F0545, F0557]
keywords: [vocabulary projection, norm buckets, implicit bound]

No empirical upper score is needed if the representative is bounded by the computed threshold.
-/
theorem noAdvice (w x a : D → ℤ) (r p h t u : ℤ)
    (norm : HeadCover.sq w ≤ r) (hp : 0 < p) (hh : 0 < h)
    (anchor : dot w a ≤ u) (threshold : u ≤ rawLimit p h t (r * HeadCover.sq (diff p h x a))) :
    dot w x ≤ t := by
  have nr : 0 ≤ r := (show 0 ≤ HeadCover.sq w from sum_nonneg (fun _ _ => sq_nonneg _)).trans norm
  have nv : 0 ≤ HeadCover.sq (diff p h x a) := sum_nonneg (fun _ _ => sq_nonneg _)
  obtain ⟨s,b⟩ := (exactThreshold _ _ _ _ _ hh (mul_nonneg nr nv)).mp threshold
  exact transfer _ _ _ _ _ _ _ _ norm hp hh.le anchor s b

/--
id: F0560
from: [I0133, F0559]
keywords: [vocabulary projection, norm buckets, minimum threshold]

The minimum used for one bucket enforces precisely the source and every destination bound.
-/
theorem minimum [DecidableEq I] (s : Finset I) (u : I → ℤ) (t z : ℤ) :
    z ≤ s.fold min t u ↔ z ≤ t ∧ ∀ i ∈ s, z ≤ u i := by
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    simp only [fold_insert ha, le_min_iff, ih, forall_mem_insert]
    tauto

/--
id: F0561
from: [I0133, F0559, F0560]
keywords: [vocabulary projection, norm buckets, one-step assignment]

A one-step assignment and verified roots bound all unlisted vocabulary candidates.
-/
theorem oneStep (x : I → D → ℤ) (w : D → ℤ) (r p : ℤ) (t u h : I → ℤ) (owner : I → I)
    (norm : HeadCover.sq w ≤ r) (hp : 0 < p)
    (root : ∀ i, owner (owner i) = owner i)
    (self : ∀ i, owner i = i → dot w (x i) ≤ u i ∧ u i ≤ t i)
    (link : ∀ i, owner i ≠ i → 0 < h i ∧
      u (owner i) ≤ rawLimit p (h i) (t i) (r * HeadCover.sq (diff p (h i) (x i) (x (owner i))))) :
    ∀ i, dot w (x i) ≤ t i := by
  intro i
  by_cases hi : owner i = i
  · exact (self i hi).1.trans (self i hi).2
  obtain ⟨pos,cut⟩ := link i hi
  exact noAdvice _ _ _ _ _ _ _ _ norm hp pos (self _ (root i)).1 cut

/--
id: F0562
from: [I0133, F0561]
keywords: [vocabulary projection, norm buckets, cycle counterexample]

A cycle with no checked representative would incorrectly certify a false claim on identical inputs.
-/
theorem missingRoot :
    ∃ (x : Bool → Fin 1 → ℤ) (w : Fin 1 → ℤ) (owner : Bool → Bool),
    (∀ i, owner i ≠ i ∧ rawLimit 1 1 0 (HeadCover.sq w * HeadCover.sq (diff 1 1 (x i) (x (owner i)))) = 0) ∧
    (∀ i, owner i = i → dot w (x i) ≤ 0) ∧ 0 < dot w (x false) := by
  refine ⟨fun _ _ => 1,fun _ => 1,not,?_,?_,?_⟩
  · intro i
    cases i <;> norm_num [rawLimit,ceilRoot,diff,HeadCover.sq]
  · intro i
    cases i <;> simp
  · norm_num [dot]

/--
id: F0563
from: [I0133, F0543]
keywords: [vocabulary projection, norm buckets, distance computation]

The screening distance obtained from three scalar products is identical to the squared residual.
-/
theorem distance (x a : D → ℤ) (p h : ℤ) :
    HeadCover.sq (diff p h x a) = p^2 * HeadCover.sq x + h^2 * HeadCover.sq a - 2*p*h * dot a x := by
  unfold HeadCover.sq diff dot
  simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl (fun _ _ => by ring)

/--
id: F0564
from: [I0133, F0551]
keywords: [vocabulary projection, norm buckets, representative weights]

Zero the weights of nonrepresentatives while keeping each original global row coordinate.
-/
theorem ownerRows [Fintype I] (owner : I → I) [DecidableEq I] [CommRing K]
    (b x : I → K) :
    (∑ i, (if owner i = i then b i else 0) * x i) =
      ∑ i ∈ univ.filter (fun i => owner i = i), b i * x i := by
  simp only [sum_filter,ite_mul,zero_mul]

/--
id: F0565
from: [I0133, F0551, F0564]
keywords: [vocabulary projection, norm buckets, bucket aggregation]

The right side can pre-sum each vocabulary bucket independently of the representative.
-/
theorem regroup [CommRing K] [Fintype G] [DecidableEq G] (s : Finset I)
    (bucket : I → G) (c : I → K) (u : G → K) :
    (∑ g, (∑ i ∈ s.filter (fun i => bucket i = g), c i) * u g) =
      ∑ i ∈ s, c i * u (bucket i) := by
  simp only [sum_mul, sum_filter]
  rw [sum_comm]
  simp

/--
id: F0566
from: [I0133, F0551]
keywords: [vocabulary projection, norm buckets, known rows]

Bias cancels when a known product is substituted and its nonnegative gap is encoded as zero.
-/
theorem maskedDigits [CommRing K] (w u q d : K) (actual : q = w) (zero : d = 0) :
    (q - u) - (d - u) = w := by rw [actual,zero];ring

/--
id: F0567
from: [I0133, F0504, F0541]
keywords: [vocabulary projection, norm buckets, 714 representatives]

Exactly 714 representatives fit with a multiple of six packed slabs. The transcript still has two groups.
-/
theorem shape :
    (28 * 42 * 1024 + 714 * 9 * 149 : ℕ) ≤ 132 * 16384 ∧
    132 * 16384 < (28 * 42 * 1024 + 715 * 9 * 149 : ℕ) ∧
    (132+114:ℕ) = 41*6 ∧ (156-132:ℕ)*2^24*3/8=150994944 ∧
    308 * 151936 * (1024:ℕ) = 47919398912 ∧
    (9510 - 1001 - 24 : ℕ) = 8485 ∧
    (10696 - 1001 - 24 : ℕ) = 9671 ∧
    (123104 - 16*24 : ℕ) = 122720 := by decide

/--
id: F0568
from: [I0133, F0557]
keywords: [vocabulary projection, norm buckets, integer overflow]

For the registered range of multipliers the integer products fit the threshold arithmetic and a signed residual below the field modulus.
-/
theorem integerCap :
    let span := (1024 + 2048) * 2^23
    let d := (1024:ℤ) * span^2
    d < 2^80 ∧ (1536:ℤ)^2*d < (2^51)^2 ∧
    1024 * (2^31+1024) + 2^51 < (2:ℤ)^52 ∧
    (2:ℤ)^52+2^27+1024*2^11*2^23 < 18446744073709551557 := by norm_num

end Akita.HeadThreshold
