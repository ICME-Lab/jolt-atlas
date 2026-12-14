import Akita.Causal
import Akita.Octal
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-! Integer meaning of the common signed digit table in the multi-token
experiment. The checks of the PCS, the random oracle, the Rust codec and
the nonlinear replay are outside these theorems. -/

namespace Akita.RoundedRows
open Finset RoundTie Causal

def raw : List ℤ → ℤ
  | [] => 0
  | d :: ds => d + 8 * raw ds

def validDigits (ds : List ℤ) := ∀ d ∈ ds, box d

def offset : ℕ → ℤ
  | 0 => 0
  | n+1 => 4 + 8*offset n

def unpack (ds : List ℤ) := offset ds.length + raw ds

private theorem split (d : ℤ) (ds : List ℤ) :
    unpack (d :: ds) = d+4+8*unpack ds := by
  simp only [unpack,raw,offset,List.length_cons]
  ring

/--
id: F0193
from: [I0085, I0086, F0166]
keywords: [signed octal, integer comparison, nonnegative gap]

Every sequence of signed octal cells decodes to a nonnegative
gap with the exact advertised bit capacity.
-/
theorem bounded (ds : List ℤ) (h : validDigits ds) :
    0 ≤ unpack ds ∧ unpack ds < 8^ds.length := by
  induction ds with
  | nil => decide
  | cons d ds ih =>
    have hd := h d (by simp)
    have ht := ih (fun i hi => h i (List.mem_cons_of_mem d hi))
    rw [split,List.length_cons,pow_succ]
    unfold box at hd
    omega

/--
id: F0194
from: [I0085, I0086, F0193]
keywords: [signed octal, integer comparison, representation completeness]

An integer in that interval always has a valid representation.
-/
theorem complete (n : ℕ) (x : ℤ) (h : 0 ≤ x ∧ x < 8^n) :
    ∃ ds : List ℤ, ds.length = n ∧ validDigits ds ∧ unpack ds = x := by
  induction n generalizing x with
  | zero =>
    rw [pow_zero] at h
    exact ⟨[],rfl, by simp [validDigits], by simp [unpack,offset,raw]; omega⟩
  | succ n ih =>
    rw [pow_succ] at h
    obtain ⟨ds,eq,v,e⟩ := ih (x/8) (by omega)
    refine ⟨(x%8-4)::ds,by simp [eq],?_,?_⟩
    · intro d hd
      rcases List.mem_cons.mp hd with rfl | h
      · unfold box
        omega
      · exact v d h
    · rw [split,e]
      omega

/--
id: F0195
from: [I0042, I0086, F0193]
keywords: [signed octal, integer comparison, digit uniqueness]

Distinct legal digits of the same length cannot represent the
same integer. The challenge field is not used to infer shortness.
-/
theorem unique (xs ys : List ℤ) (hx : validDigits xs) (hy : validDigits ys)
    (len : xs.length = ys.length) (h : unpack xs = unpack ys) : xs = ys := by
  induction xs generalizing ys with
  | nil => simpa using len.symm
  | cons x xs ih =>
    cases ys with
    | nil => simp at len
    | cons y ys =>
      have a := hx x (by simp)
      have b := hy y (by simp)
      unfold box at a b
      rw [split,split] at h
      have e : x = y := by omega
      subst y
      exact congrArg (List.cons x) (ih ys (fun i hi => hx i (List.mem_cons_of_mem x hi))
        (fun i hi => hy i (List.mem_cons_of_mem x hi)) (by simpa using len) (by omega))

/--
id: F0196
from: [I0035, I0086, F0159]
keywords: [signed octal, integer comparison, projection bound]

One bound covers down, the split output and the vocabulary head.
The largest permitted input here is a signed 30-bit gated activation.
-/
theorem projection {n : ℕ} (hn : n ≤ 3072) (w x : Fin n → ℤ)
    (hw : ∀ j, |w j| ≤ 2048) (hx : ∀ j, |x j| ≤ 536870912) :
    |∑ j, w j * x j| ≤ 2^52 := by
  apply (abs_sum_le_sum_abs _ _).trans
  calc
    _ ≤ ∑ _ : Fin n, (2048:ℤ)*536870912 :=
      sum_le_sum fun j _ => by
        rw [abs_mul]
        exact mul_le_mul (hw j) (hx j) (abs_nonneg _) (by decide)
    _ = n * (2048:ℤ)*536870912 := by simp [mul_assoc]
    _ ≤ _ := by omega

/--
id: F0197
from: [I0086, F0160, F0193, F0196]
keywords: [signed octal, integer comparison, rounding remainder]

Read the same balanced word for the ten-bit or sixteen-bit rounding
remainder. Only the top cell is binary.
-/
theorem exact_round (ds : List ℤ) (b a y : ℤ)
    (v : validDigits ds) (width : ds.length = 3 ∨ ds.length = 5)
    (bit : -1 ≤ b ∧ b ≤ 0) (ha : |a| ≤ 2^52) (hy : |y| ≤ 8388608)
    (eq : (a : ZMod P) = ((2*8^ds.length*y + offset ds.length + raw ds +
      8^ds.length*b : ℤ) : ZMod P)) :
    let half : ℤ := 8^ds.length
    y = (a+half)/(2*half) ∧ unpack ds + half*(b+1) = (a+half)%(2*half) := by
  have h := bounded ds v
  have f : 8^ds.length = (512:ℤ) ∨ 8^ds.length = (32768:ℤ) := by
    rcases width with w|w <;> rw [w] <;> decide
  unfold unpack at h
  dsimp [unpack]
  rw [abs_le] at hy
  have q := Parity.no_wrap ha (by rw [abs_le]; rcases f with e|e <;> simp only [e] at h ⊢ <;> omega)
    (by decide) eq
  rcases f with e|e <;> simp only [e] at h q ⊢ <;> omega

/--
id: F0198
from: [I0086, F0193]
keywords: [signed octal, integer comparison, comparison constants]

Exact constants shared by the signed rounding and comparison reads.
-/
theorem constants : offset 3 = 292 ∧ offset 5 = 18724 ∧ offset 9 = 76695844 := by
  decide

/--
id: F0199
from: [I0085, I0086, F0193, F0196]
keywords: [signed octal, integer comparison, modular wraparound]

If the raw matrix row and its signed gap word agree modulo p,
the integer difference is uniquely fixed.
-/
theorem exact_gap (ds : List ℤ) (a y : ℤ) (i w : ℕ)
    (h : validDigits ds) (width : ds.length = 9)
    (ha : |a| ≤ 2^52) (hy : |y| ≤ 8388608)
    (eq : (unpack ds : ZMod P) = (gap y a i w : ZMod P)) :
    unpack ds = gap y a i w := by
  have h₁ := bounded ds h
  rw [width] at h₁
  rw [abs_le] at ha hy
  apply Parity.no_wrap (M:=2^53) _ _ (by decide) eq
  · rw [abs_le]
    omega
  · rw [abs_le]
    unfold gap
    split <;> omega

/--
id: F0200
from: [I0085, I0086, F0190, F0199]
keywords: [signed octal, integer comparison, greedy vocabulary head]

Ordinary field tests on each of the candidates and the winning
entry imply first-maximum greedy decoding on the rounded logits.
-/
theorem head (a : ℕ → ℤ) (ds : ℕ → List ℤ) (n w : ℕ) (hw : w < n) (y z : ℤ)
    (ha : ∀ i < n, |a i| ≤ 2^52) (hy : |y| ≤ 8388608)
    (v : ∀ i < n, validDigits (ds i)) (width : ∀ i < n, (ds i).length = 9)
    (eq : ∀ i < n, (unpack (ds i) : ZMod P) = (gap y (a i) i w : ZMod P))
    (hz : 0 ≤ z ∧ z < 1024) (hit : (unpack (ds w) : ZMod P) = (z : ZMod P)) :
    y = logit (a w) ∧ (∀ i < n, logit (a i) ≤ y) ∧ (∀ i < w, logit (a i) < y) := by
  have step (i) (hi : i < n) := exact_gap (ds i) (a i) y i w
    (v i hi) (width i hi) (ha i hi) hy (eq i hi)
  apply (greedy a n w hw y).mp
  refine ⟨fun i hi => (step i hi) ▸ (bounded _ (v i hi)).1,?_⟩
  have cap := bounded _ (v w hw)
  rw [width w hw] at cap
  have e := Parity.no_wrap (M:=2^27) (by rw [abs_le];omega)
    (by rw [abs_le];omega) (by decide) hit
  rw [← step w hw,e]
  exact hz.2

/--
id: F0201
from: [I0081, I0086, F0175, F0178, F0185]
keywords: [signed octal, integer comparison, interactive soundness]

All 498 tagged errors have arity at most 24. Five challenge
messages precede the 24 degree-nine rounds.
-/
theorem interactive_budget :
    (25 + 24*9 : ℚ) / (18446744073709551557^2) + 29/2^161 < 1/2^120 := by
  norm_num

end Akita.RoundedRows
