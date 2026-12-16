import Akita.VirtualMass

/-! I0442. A chain of B-ary range checks for a block of mixed-precision
quotients. The list of pairs contains (radix, shifted numerator). The
witness gives the first word, then one (quotient, next word) per row. -/
namespace Akita.CoupledRounding
open Finset

abbrev Rows := List (ℤ × ℤ)
def span : Rows → ℤ
  | [] => 1
  | (b,_)::s => b * span s

def anchor : Rows → ℤ
  | [] => 0
  | (b,u)::s => u - b * anchor s

def valid : Rows → Prop
  | [] => True
  | (b,_)::s => 0 < b ∧ valid s

def box (B x : ℤ) := 0 ≤ x ∧ x < B
def fits (B : ℤ) : Rows → ℤ → Rows → Prop
  | [], x, [] => box B x
  | (b,u)::s, x, (o,y)::w => box B x ∧ u = b*B*o + x + b*y ∧ fits B s y w
  | _, _, _ => False

/--
id: F3009
from: [I0442, E03103]
keywords: [modular representative, bounded digits, integer lift]

Two representatives in the same half-open box cannot differ by a
nonzero multiple of its size. -/
theorem uniqueWord {B x y t : ℤ} (hx : box B x) (hy : box B y)
    (h : x = y + B*t) : x = y ∧ t = 0 := by
  unfold box at hx hy
  have hb : 0 ≤ B := by omega
  rcases lt_trichotomy t 0 with ht|ht|ht
  · have := mul_le_mul_of_nonneg_left (show t ≤ -1 by omega) hb
    rw [mul_neg_one] at this
    omega
  · simp [ht] at h
    exact ⟨h,ht⟩
  · have := mul_le_mul_of_nonneg_left (show 1 ≤ t by omega) hb
    rw [mul_one] at this
    omega

/--
id: F3010
from: [I0442, E03103, E03107]
keywords: [signed radix, telescoping, integer divisibility, virtual digits]

Every feasible suffix starts at its alternating sum modulo the product
of the suffix radices. -/
theorem necessary {B x : ℤ} {s w : Rows} (d : span s ∣ B) (h : fits B s x w) :
    box B x ∧ ∃ t, x = anchor s + span s*t := by
  induction s generalizing x w with
  | nil =>
    cases w with
    | nil => exact ⟨h,x,by simp [anchor,span]⟩
    | cons => exact False.elim h
  | cons p s ih =>
    obtain ⟨b,u⟩ := p
    cases w with
    | nil => exact False.elim h
    | cons q w =>
      obtain ⟨o,y⟩ := q
      rw [fits] at h
      obtain ⟨k,hk⟩ := dvd_trans (show span s ∣ span ((b,u)::s) from
        ⟨b,by simp [span, mul_comm]⟩) d
      obtain ⟨t,ht⟩ := (ih ⟨k,hk⟩ h.2.2).2
      refine ⟨h.1, -k*o-t, ?_⟩
      rw [anchor,span]
      linear_combination -h.2.1 - b*ht - b*o*hk

/--
id: F3011
from: [I0442, E03103, E03107]
keywords: [mixed radix, carry, Euclidean division, rounding witness]

Any starting word in that class extends to a valid path. The Euclidean
quotient used at each step may have either sign. -/
theorem extend {B x : ℤ} {s : Rows} (hb : 0 < B) (d : span s ∣ B)
    (hx : box B x) (a : ∃ t, x = anchor s + span s*t) : ∃ w, fits B s x w := by
  induction s generalizing x with
  | nil => exact ⟨[],hx⟩
  | cons p s ih =>
    obtain ⟨b,u⟩ := p
    obtain ⟨k,hk⟩ := dvd_trans (show span s ∣ span ((b,u)::s) from
      ⟨b,by simp [span, mul_comm]⟩) d
    obtain ⟨t,ht⟩ := a
    rw [anchor,span] at ht
    let z := anchor s - span s*t
    have hdiv : z % B + B*(z/B) = anchor s - span s*t := Int.emod_add_mul_ediv z B
    have hy : box B (z%B) := ⟨Int.emod_nonneg _ hb.ne', Int.emod_lt_of_pos _ hb⟩
    have ha : z%B = anchor s + span s*(-t-k*(z/B)) := by
      linear_combination hdiv - (z/B)*hk
    obtain ⟨w,hw⟩ := ih ⟨k,hk⟩ hy ⟨_,ha⟩
    refine ⟨(z/B,z%B)::w,hx,?_,hw⟩
    linear_combination -ht - b*hdiv

private theorem firstBox {B x : ℤ} {s w : Rows} (h : fits B s x w) : box B x := by
  cases s <;> cases w <;> simp only [fits] at h
  all_goals first | exact h | exact h.1

/--
id: F3012
from: [I0442, F3009, E03103]
keywords: [unique carry, bounded word, mixed radix, quotient]

A fixed starting word determines every subsequent word and quotient. -/
theorem onePath {B x : ℤ} {s w v : Rows} (p : valid s)
    (h : fits B s x w) (g : fits B s x v) : w = v := by
  induction s generalizing x w v with
  | nil =>
    cases w <;> cases v <;> simp only [fits] at h g
    all_goals first | contradiction | rfl
  | cons a s ih =>
    obtain ⟨b,u⟩ := a
    cases w with
    | nil => exact False.elim h
    | cons q w =>
      obtain ⟨o,y⟩ := q
      cases v with
      | nil => exact False.elim g
      | cons r v =>
        obtain ⟨t,z⟩ := r
        rw [fits] at h g
        rw [valid] at p
        have eq : y = z + B*(t-o) := by
          apply mul_left_cancel₀ p.1.ne'
          linear_combination g.2.1 - h.2.1
        obtain ⟨rfl,he⟩ := uniqueWord (firstBox h.2.2) (firstBox g.2.2) eq
        rw [sub_eq_zero.mp he, ih p.2 h.2.2 g.2.2]

/--
id: F3013
from: [I0442, F3009, F3010, F3011, F3012, E03107]
keywords: [coupled rounding, mixed radix, totality, uniqueness, residue tiling]

For positive radices of product B there is one and only one encoding
of every list of shifted numerators, with its exact integer quotients. -/
theorem canonical {B : ℤ} {s : Rows} (hb : 0 < B) (p : valid s) (d : span s = B) :
    ∃! r : ℤ × Rows, fits B s r.1 r.2 := by
  have hx : box B (anchor s % B) :=
    ⟨Int.emod_nonneg _ hb.ne', Int.emod_lt_of_pos _ hb⟩
  have a : ∃ t, anchor s % B = anchor s + span s*t := by
    refine ⟨-(anchor s / B), ?_⟩
    rw [d, mul_neg, ← sub_eq_add_neg]
    exact Int.emod_def _ _
  obtain ⟨w,h⟩ := extend hb (dvd_of_eq d) hx a
  refine ⟨(anchor s%B,w),h,?_⟩
  rintro ⟨x,v⟩ g
  change fits B s x v at g
  obtain ⟨hy,t,ht⟩ := necessary (dvd_of_eq d) g
  obtain ⟨k,hk⟩ := a
  rw [d] at ht hk
  have eq : x = anchor s%B + B*(t-k) := by linear_combination ht - hk
  have e := (uniqueWord hy hx eq).1
  rw [e] at g ⊢
  exact congrArg (fun u => (anchor s%B,u)) (onePath p g h)

/--
id: F3014
from: [I0442, F0058, F2968, E03104]
keywords: [modular lift, local residual, short representative, Akita]

For a 16-bit word and an extra radix through 16 bits, a local field
equality certifies its exact integer version, regardless of block size. -/
theorem liftRow (N o x y b C : ℤ) (hn : |N| ≤ 2^62) (ho : |o| ≤ 2^23)
    (hx : box 65536 x) (hy : box 65536 y) (hb : 0 < b ∧ b ≤ 65536)
    (hc : 0 ≤ C ∧ C ≤ 2^32)
    (e : (N : ZMod RoundTie.P) = ((b*65536*o+x+b*y-C : ℤ) : ZMod RoundTie.P)) :
    N + C = b*65536*o+x+b*y := by
  have h : |b*65536*o| ≤ 2^55 := by
    rw [abs_mul,abs_mul,abs_of_pos hb.1]
    exact (mul_le_mul (mul_le_mul_of_nonneg_right hb.2 (abs_nonneg _)) ho
      (abs_nonneg _) (by positivity)).trans (by norm_num)
  unfold box at hx hy
  have t : 0 ≤ b*y := mul_nonneg hb.1.le hy.1
  have u := mul_le_mul hb.2 hy.2.le hy.1 (by decide)
  rw [abs_le] at h
  have he := Parity.no_wrap (M:=2^62) hn (by rw [abs_le]; omega) (by decide) e
  omega

/--
id: F3015
from: [I0442, F3013, F3014, E03103]
keywords: [rounding error, nearest rounding, tie window, signed input]

The largest absolute error in numerator units is at most C. Except
in the two extra edge bands ordinary rounding gives the same result. -/
theorem error {B b N C o x y : ℤ} (hx : box B x) (hy : box B y) (hb : 0 < b)
    (hc : 2*C = b*B + B - b) (e : N + C = b*B*o + x + b*y) :
    |N - b*B*o| ≤ C ∧ N - b*B*o < C ∧
    ((B-b ≤ 2*(x+b*y) ∧ 2*(x+b*y) < 2*(b*B)+B-b) ↔
      -b*B ≤ 2*(N-b*B*o) ∧ 2*(N-b*B*o) < b*B) := by
  unfold box at hx hy
  have hlo := mul_nonneg hb.le hy.1
  have hhi := mul_le_mul_of_nonneg_left (show y ≤ B-1 by omega) hb.le
  rw [mul_sub,mul_one] at hhi
  rw [abs_le,neg_mul]
  omega

/--
id: F3016
from: [I0442, F2969, E03104]
keywords: [linear terminal, reversed carry, virtual remainder, mixed radix]

One terminal word suffices for the range product endpoint. The
coefficients of the other words telescope against local residuals. -/
theorem endpoint {F : Type*} [CommRing F] (a b x β : ℕ → F)
    (n : ℕ) (start : β 0 = a 0)
    (step : ∀ i < n, β (i+1) = a (i+1) - b i * β i) :
    ∑ i ∈ range (n+1), a i * x i =
      β n * x n + ∑ i ∈ range n, β i * (x i + b i * x (i+1)) := by
  induction n with
  | zero => simp [start]
  | succ n ih =>
    rw [sum_range_succ, ih (fun i h => step i (by omega)), sum_range_succ, step n (by omega)]
    ring

/--
id: F3017
from: [I0442, F3013, E03103]
keywords: [residue count, information bound, range alphabet, radix packing]

The n+1 words have exactly the residue capacity, and fewer B-ary
words would have strictly fewer codes for n independent residues. -/
theorem capacity (b B n k : ℕ) (hb : 1 < B) (h : b^n = B) (hk : k < n+1) :
    B^k < (b*B)^n ∧ (b*B)^n = B^(n+1) := by
  have e : (b*B)^n = B^(n+1) := by rw [mul_pow,h,pow_succ,mul_comm]
  rw [e]
  exact ⟨Nat.pow_lt_pow_right hb hk,rfl⟩

end Akita.CoupledRounding
