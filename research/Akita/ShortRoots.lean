import Akita.DeviceAuthor
import Akita.TraceBias

/-! I0596. Dense signed prefixes at the physical Akita root.
All addresses refer to the original logical domain. -/
namespace Akita.ShortRoots
open Finset
abbrev P : ℤ := 2^64-59
def lift (x : ℤ) := if x < 0 then P+x else x
def center (x : ℤ) := if x > P/2 then x-P else x
def fits (x : ℤ) := -32768 ≤ x ∧ x < 32768

/--
id: F3986
from: [I0596]
keywords: [int16, unsigned limb, centered word, negative endpoint]

Subtracting the bias in a wide type fits the entire signed interval
including the negative endpoint. -/
theorem limb (x : ℤ) (lo : 0 ≤ x) (hi : x < 65536) :
    fits (x-32768) ∧ (x-32768)+32768 = x := by
  unfold fits
  omega

/--
id: F3987
from: [I0596]
keywords: [canonical residue, int16, signed lift, centered inverse]

One conditional addition gives the canonical representative and
centering it recovers the same signed integer. -/
theorem canonical (x : ℤ) (h : fits x) :
    0 ≤ lift x ∧ lift x < P ∧ lift x = x % P ∧ center (lift x) = x := by
  unfold fits at h
  unfold lift center P
  split <;> split <;> omega

def read (live : ℕ) (v : ℕ → ℤ) (i : ℕ) := if i < live then lift (v i) else 0

/--
id: F3988
from: [I0596, F3987]
keywords: [implicit zero, prefix, dense polynomial, arbitrary consumer]

An on-demand prefix reader gives the same result as canonicalizing
the full padded vector, even with a nonlinear consumer. -/
theorem reader {A : Type*} (use : (ℕ → ℤ) → A) (v : ℕ → ℤ) (live : ℕ)
    (h : ∀ i < live, fits (v i)) :
    use (read live v) = use (fun i => (if i < live then v i else 0) % P) := by
  apply congrArg use
  funext i
  by_cases hi : i < live
  · exact (if_pos hi : read live v i = lift (v i)).trans
      (by rw [(canonical _ (h i hi)).2.2.1,if_pos hi])
  · simp [read,hi]

/--
id: F3989
from: [I0596, F3944]
keywords: [missing plane, zero padding, signed bias, counterexample]

A missing physical coefficient and an uncentered raw zero carry
different field values, even at an omitted trailing position. -/
theorem missing (v : ℕ → ℤ) (i live : ℕ) (hi : live ≤ i) :
    read live v i = lift 0 ∧ read live v i ≠ lift (0-32768) := by
  rw [read, if_neg (by omega)]
  decide

/--
id: F3990
from: [I0596]
keywords: [partial block, live block count, prefix, off by one]

For a nonempty prefix the last visited block contains its final word.
All later blocks begin outside the live prefix. -/
theorem cover (n w : ℕ) (hn : 0 < n) (hw : 0 < w) :
    let k := (n-1)/w
    k*w < n ∧ n ≤ (k+1)*w := by
  dsimp only
  have a := Nat.div_mul_le_self (n-1) w
  have b := Nat.mod_lt (n-1) hw
  have c := Nat.mod_add_div (n-1) w
  rw [Nat.mul_comm w] at c
  rw [Nat.add_mul, Nat.one_mul]
  omega

/--
id: F3991
from: [I0596, F3990]
keywords: [zero block, commitment image, zero preserving digit, implicit suffix]

A whole omitted block contributes zero to every linear inner product
after any zero-preserving digit extraction. -/
theorem omitted {R : Type*} [Semiring R] (v : ℕ → ℤ) (d : ℤ → R) (hz : d 0 = 0)
    (weight : ℕ → R) {n w b : ℕ} (hn : 0 < n) (hw : 0 < w)
    (skip : (n-1)/w+1 ≤ b) :
    ∑ j ∈ range w, weight j * d (read n v (b*w+j)) = 0 := by
  have e : n ≤ b*w := (cover n w hn hw).2.trans (Nat.mul_le_mul_right _ skip)
  refine sum_eq_zero fun j _ => ?_
  rw [read,if_neg (by omega),hz,mul_zero]

/--
id: F3992
from: [I0596]
keywords: [partial block, truncation, live coefficient, physical padding]

Flooring the block count discards a live word whenever the width
does not divide the prefix length. -/
theorem truncation (n w : ℕ) (h : n%w ≠ 0) :
    n/w*w < n ∧ read n (fun _ => 1) (n/w*w) = 1 := by
  have a := Nat.mod_add_div n w
  rw [Nat.mul_comm w] at a
  have e : n/w*w < n := by omega
  rw [read,if_pos e]
  exact ⟨e,by decide⟩

end Akita.ShortRoots
