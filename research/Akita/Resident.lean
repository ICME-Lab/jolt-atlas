import Akita.Aligned
import Akita.Limbs

/-! A packed weight has two simultaneous users. Account for every
index read by either side, including the padded final tile. -/
namespace Akita.Resident
open Finset

def address (r c : ℕ) :=
  (c / 128)*131072 + (r % 128)*1024 + (c/2 % 64)*16 + (r/128)*2 + c%2

def row (x : ℕ) := x/1024%128 + 128*(x/2%8)
def col (x : ℕ) := 2*(x/16%64) + 128*(x/131072) + x%2

/--
id: F0294
from: [I0105, F0290]
keywords: [resident weights, packed layout, direct lookup]

Read any input id or matrix entry directly at its packed address.
-/
theorem lookup (r c : ℕ) (hr : r < 1024) (hc : c < 1024) :
    address r c < 1048576 ∧ row (address r c) = r ∧ col (address r c) = c := by
  let i := address r c
  have b : i%2 = c%2 := by unfold i address; omega
  have u : i/131072 = c/128 := by unfold i address; omega
  have l : i/1024 = c/128*128 + r%128 := by unfold i address; omega
  have m : i/16 = (i/1024)*64 + c/2%64 := by rw [l]; unfold i address; omega
  have h : i/2 = (i/16)*8 + r/128 := by rw [m,l]; unfold i address; omega
  have c' : c/2/64 = c/128 := by rw [Nat.div_div_eq_div_mul]
  change i < _ ∧ row i = r ∧ col i = c
  unfold row col
  have lr : i/1024%128 = r%128 := by rw [l]; simp
  have hr' : i/2%8 = r/128 := by
    have lim : r/128 < 8 := by omega
    rw [h]
    simp [Nat.mod_eq_of_lt lim]
  have mc : i/16%64 = c/2%64 := by rw [m]; simp
  rw [lr,hr',mc,u,b]
  omega

/--
id: F0295
from: [I0105, F0294]
keywords: [resident weights, packed layout, tile coverage]

Every slot in one physical tile is covered, including the zero extension.
-/
theorem cover (x : ℕ) (hx : x < 1048576) :
    row x < 1024 ∧ col x < 1024 ∧ address (row x) (col x) = x := by
  have h₁ : x/2/8 = x/16 := by rw [Nat.div_div_eq_div_mul]
  have h₂ : x/16/64 = x/1024 := by rw [Nat.div_div_eq_div_mul]
  have h₃ : x/1024/128 = x/131072 := by rw [Nat.div_div_eq_div_mul]
  have h₄ : row x / 128 = x/2%8 := by unfold row; omega
  have h₅ : col x / 128 = x/131072 := by unfold col; omega
  have h₆ : col x/2 = x/16%64 + 64*(x/131072) := by unfold col; omega
  have h₇ : col x/2/64 = x/131072 := by rw [Nat.div_div_eq_div_mul]; exact h₅
  unfold address
  unfold row col at *
  omega

/--
id: F0296
from: [I0105, F0294, F0295]
keywords: [resident weights, packed layout, row stride]

Consecutive low rows stay at a fixed stride for the chosen band.
-/
theorem stride (h l u m b : ℕ) (hl : l < 128) (hm : m < 64) (hb : b < 2) :
    address (128*h+l) (128*u+2*m+b) =
      131072*u + 1024*l + 16*m + 2*h + b := by
  unfold address
  omega

variable {A B L J : Type*} [Field A] [Fintype B] [Fintype L]

/--
id: F0297
from: [I0105, F0252, F0253]
keywords: [resident weights, packed layout, projection reuse]

A selected tile can be skipped by the later projection
when every needed low-row partial already has the right value.
-/
theorem route (selected : Bool) (w : B → L → J → A)
    (low : L → A) (high : B → A) (prev : B → J → A) (j : J)
    (ok : selected = true → ∀ b, prev b j = ∑ l, low l * w b l j) :
    (if selected then ∑ b, high b * prev b j else
      ∑ b, ∑ l, (high b * low l) * w b l j) =
    ∑ b, ∑ l, (high b * low l) * w b l j := by
  cases selected with
  | false => rfl
  | true =>
    simp only [↓reduceIte, ok rfl]
    exact (SharedRows.split w low high j).symm

/--
id: F0298
from: [I0105, F0293, F0297]
keywords: [resident weights, packed layout, padding cost]

One physical copy covers 569 tiles including 640 final padded rows.
The selected tile sets in the two requests leave 557 and 565 tiles.
-/
theorem size (n : ℕ) (h : n ≤ 569) :
    (28*15 + 9*16 + 5 : ℕ) = 569 ∧
    (149*1024 - 151936 : ℕ) = 640 ∧
    (569*1024^2*2 : ℕ) = 1138*2^20 ∧
    n*1024^2 + (569-n)*1024^2 = 569*1024^2 ∧
    (569-12 : ℕ) = 557 ∧ (569-4 : ℕ) = 565 := by omega

end Akita.Resident
