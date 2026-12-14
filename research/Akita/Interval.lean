import Akita.Parity

/-! Integer interval decoding when a Fold has more inputs than outputs.
Steps are listed in decoding order, from the last generator to the first. -/

namespace Akita.Interval

variable {J : Type*} [Fintype J]

def dot (s x : J → ℤ) := ∑ j, s j * x j

structure Step (J : Type*) where
  v : J → ℤ
  s : J → ℤ
  top : ℤ

def generated : List (Step J) → (J → ℤ) → Prop
  | [], u => u = 0
  | r :: rs, u => ∃ a : ℤ, generated rs (u - a • r.v)

def valid (D : Set (J → ℤ)) : List (Step J) → Prop
  | [] => True
  | r :: rs =>
    (∀ x ∈ D, 0 ≤ r.top - dot r.s x ∧ r.top - dot r.s x < dot r.s r.v) ∧
    (∀ t ∈ rs, dot r.s t.v = 0) ∧ valid D rs

def decode : List (Step J) → (J → ℤ) → (J → ℤ)
  | [], x => x
  | r :: rs, x =>
    let a := (r.top - dot r.s x) / dot r.s r.v
    decode rs (x + a • r.v)

private theorem pairing (s x y : J → ℤ) : dot s (x - y) = dot s x - dot s y := by
  simp only [dot, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]

private theorem scale (s x : J → ℤ) (a : ℤ) : dot s (a • x) = a * dot s x := by
  simp only [dot, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => mul_left_comm _ _ _

private theorem annihilates (s x : J → ℤ) (rs : List (Step J))
    (orth : ∀ t ∈ rs, dot s t.v = 0) (span : generated rs x) : dot s x = 0 := by
  induction rs generalizing x with
  | nil =>
    have hx : x = 0 := span
    simp [hx, dot]
  | cons r rs ih =>
    obtain ⟨a, ha⟩ := span
    have z := ih _ (fun t ht => orth t (List.mem_cons_of_mem _ ht)) ha
    rwa [pairing, scale, orth r List.mem_cons_self, mul_zero, sub_zero] at z

/--
id: F0062
from: [I0059, F0059, F0060]
keywords: [interval decoding, integer kernel, interval division]

Interval division recovers each integer kernel coefficient from any
representative of the received image, then moves on to the next step.
-/
theorem decode_correct {D : Set (J → ℤ)} {rs : List (Step J)} (ok : valid D rs)
    {x : J → ℤ} (hx : x ∈ D) (base : J → ℤ) (diff : generated rs (x - base)) :
    decode rs base = x := by
  induction rs generalizing base with
  | nil =>
    exact (sub_eq_zero.mp (show x - base = 0 from diff)).symm
  | cons r rs ih =>
    obtain ⟨box, orth, ok'⟩ := ok
    obtain ⟨a, ha⟩ := diff
    have z := annihilates _ _ _ orth ha
    rw [pairing, pairing, scale] at z
    obtain ⟨lo, hi⟩ := box x hx
    have div : (r.top - dot r.s base) / dot r.s r.v = a := by
      rw [show r.top - dot r.s base = r.top - dot r.s x + a * dot r.s r.v by omega,
        Int.add_mul_ediv_right _ _ (by omega), Int.ediv_eq_zero_of_lt lo hi, zero_add]
    simp only [decode, div]
    exact ih ok' _ (by rw [← sub_sub]; exact ha)

/--
id: F0063
from: [I0059, F0054, F0058, F0062]
keywords: [interval decoding, integer kernel, difference generators]

An integral generating set of all differences with equal images suffices.
The images can be tuples of residues, provided wrap has been excluded.
-/
theorem lossless {Y : Type*} (A : (J → ℤ) → Y) {D : Set (J → ℤ)}
    (rs : List (Step J)) (ok : valid D rs)
    (span : ∀ x ∈ D, ∀ y ∈ D, A x = A y → generated rs (x - y)) :
    Set.InjOn A D := by
  intro x hx y hy e
  exact (decode_correct ok hx y (span x hx y hy e)).symm.trans
    (decode_correct ok hy y (span y hy y hy rfl))

def ceiling (s l u : J → ℤ) := ∑ j, max (s j * l j) (s j * u j)

/--
id: F0064
from: [I0035, I0059, F0062]
keywords: [interval decoding, integer kernel, coordinate bounds]

Check each decoder row directly from per-coordinate integer intervals.
Different channels may have different allowed widths.
-/
theorem box (s l u v x : J → ℤ) (hx : ∀ j, l j ≤ x j ∧ x j ≤ u j)
    (gap : (∑ j, |s j| * (u j - l j)) < dot s v) :
    0 ≤ ceiling s l u - dot s x ∧ ceiling s l u - dot s x < dot s v := by
  have each (j : J) :
      0 ≤ max (s j * l j) (s j * u j) - s j * x j ∧
      max (s j * l j) (s j * u j) - s j * x j ≤ |s j| * (u j - l j) := by
    obtain ⟨a,b⟩ := hx j
    rcases le_total 0 (s j) with h|h
    · have f := mul_le_mul_of_nonneg_left a h
      have g := mul_le_mul_of_nonneg_left b h
      rw [max_eq_right (f.trans g), abs_of_nonneg h, mul_sub]
      omega
    · have f := mul_le_mul_of_nonpos_left a h
      have g := mul_le_mul_of_nonpos_left b h
      rw [max_eq_left (g.trans f), abs_of_nonpos h, neg_mul, mul_sub]
      omega
  unfold ceiling dot at *
  rw [← Finset.sum_sub_distrib]
  exact ⟨Finset.sum_nonneg (fun j _ => (each j).1),
    lt_of_le_of_lt (Finset.sum_le_sum fun j _ => (each j).2) gap⟩

end Akita.Interval
