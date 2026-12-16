import Akita.DigitAxis

/-! I0402. Exact support of all signed finite E4M3 magnitudes for the
radix-32 action. Use ties toward positive 16 on positive magnitudes. -/
namespace Akita.FpMask
open Finset
set_option maxRecDepth 4096
set_option maxHeartbeats 1300000

abbrev Word := Fin 4 → ℤ
def mag (n : Fin 127) : ℤ :=
  if n.val < 8 then n.val else (8 + (n.val%8:ℕ))*(2:ℤ)^(n.val/8-1)
def low (z : ℤ) := (z+15)%32-15
def high (z : ℤ) := (z+15)/32
def digits (n : Fin 127) : Word :=
  let z := mag n
  ![low z,low (high z),low (high (high z)),high (high (high z))]

def index : Fin 8 → Fin 127 := ![16,56,96,126,47,87,125,119]
def vertex (v : Fin 8) : Word := digits (index v)

abbrev Cert := Fin 8 × Fin 8 × ℤ × ℤ × ℤ

def pair (i j k : Fin 8) (x y : ℤ) : Cert :=
  if x < 0 then (i,j,x,y,16)
  else if 16*y ≤ 7*x then (i,k,7*x-16*y,16*y,112)
  else (j,k,16*y-7*x,16*x,256)

def last (x y : ℤ) : Cert :=
  if x < 0 then
    if 2*y ≤ -x then (2,7,x+2*y,4*y,16)
    else (3,7,8*y+4*x,-7*x,56)
  else if 16*y ≤ 6*x then (2,6,6*x-16*y,16*y,96)
  else (3,6,16*y-6*x,7*x,112)

def cert (w : Word) : Cert :=
  if w 0 ≠ 0 then pair 0 1 4 (w 0) (w 1)
  else if w 1 ≠ 0 then pair 1 2 5 (w 1) (w 2)
  else last (w 2) (w 3)

/--
id: F2698
from: [I0402, F2156, E02791, E02796]
keywords: [E4M3, finite alphabet, balanced radix, quantization, short digits]

Radix 32 uses four positions with total absolute mass at most 23.
An alternative low three-bit residue vanishes above exponent three. -/
theorem alphabet : ∀ n : Fin 127, 0 ≤ mag n ∧ mag n ≤ 229376 ∧
    (∑ i : Fin 4, 32^i.val * digits n i) = mag n ∧
    (∑ i : Fin 4, |digits n i|) ≤ 23 ∧
    |(mag n+4)/8| ≤ 28672 ∧ (32 ≤ n.val → mag n % 8 = 0) := by
  simp only [Fin.sum_univ_succ]
  decide +kernel

/--
id: F2699
from: [I0402, F2698, E02799]
keywords: [convex hull, signed alphabet, two vertices, E4M3]

Every vector is a mixture of at most two signed vertices and
zero. The vertices are themselves actual digit vectors. -/
theorem certificate : ∀ n : Fin 127,
    let (i,j,a,b,d) := cert (digits n)
    0 < d ∧ |a|+|b| ≤ d ∧ ∀ t, d*digits n t = a*vertex i t + b*vertex j t := by
  decide +kernel

def read (w v : Word) := ∑ i, w i*v i

/--
id: F2700
from: [I0402, F2699, E02799]
keywords: [support function, public mask, exact envelope, E4M3, radix 32]

Checking exactly eight absolute forms is necessary and
sufficient for a cap uniform over all magnitudes. -/
theorem support (v : Word) (M : ℤ) :
    (∀ n, |read (digits n) v| ≤ M) ↔ ∀ i, |read (vertex i) v| ≤ M := by
  refine ⟨fun h i => h (index i),fun h n => ?_⟩
  have pos := (abs_nonneg _).trans (h 0)
  have ok := certificate n
  generalize cert (digits n) = t at ok
  obtain ⟨i,j,a,b,d⟩ := t
  obtain ⟨hd,hab,coord⟩ := ok
  have lin : d * read (digits n) v = a * read (vertex i) v + b * read (vertex j) v := by
    simp only [read,mul_sum,← sum_add_distrib]
    refine sum_congr rfl fun t _ => ?_
    linear_combination v t * coord t
  apply (mul_le_mul_iff_right₀ hd).mp
  rw [← abs_of_pos hd,← abs_mul,lin,abs_of_pos hd]
  apply (abs_add_le ..).trans
  rw [abs_mul,abs_mul]
  calc
    _ ≤ |a| * M + |b| * M := add_le_add
      (mul_le_mul_of_nonneg_left (h i) (abs_nonneg _))
      (mul_le_mul_of_nonneg_left (h j) (abs_nonneg _))
    _ ≤ _ := by rw [← add_mul]; exact mul_le_mul_of_nonneg_right hab pos

variable {J : Type*} [Fintype J]

def window (u : Fin 13 → ℤ) (h : ℕ) : Word :=
  fun a => ∑ b, if a.val+b.val=h then u b else 0

/--
id: F2701
from: [I0402, F2154, F2155, F2700, E02796, E02799]
keywords: [aligned inner map, signed coefficient, E4M3, Akita, image registration]

One public envelope check suffices for every signed source
row and every addressed block using these public digits. -/
theorem cap (z : J → Fin 127) (s : J → ℤ) (u : J → Fin 13 → ℤ)
    (h : ℕ) (M : J → ℤ) (sign : ∀ j, |s j| = 1)
    (ok : ∀ j i, |read (vertex i) (window (u j) h)| ≤ M j) (size : ∑ j, M j ≤ 32767) :
    |DigitAxis.diag (fun j a => s j * digits (z j) a) u h| ≤ 32767 := by
  have eq : DigitAxis.diag (fun j a => s j * digits (z j) a) u h =
      ∑ j, s j * read (digits (z j)) (window (u j) h) := by
    simp only [DigitAxis.diag,read,window,mul_sum,mul_ite,mul_zero,mul_assoc]
  rw [eq]
  apply (abs_sum_le_sum_abs ..).trans
  apply le_trans _ size
  apply sum_le_sum
  intro j _
  rw [abs_mul,sign,one_mul]
  exact (support _ _).mpr (ok j) (z j)

/--
id: F2702
from: [I0402, F2700, F2701, E02799]
keywords: [support function, extremal row, signed weights, tight envelope]

A row can attain the sum of the individual supports at any
one degree. Different degrees may require different rows. -/
theorem sharp (u : J → Fin 13 → ℤ) (h : ℕ) (i : J → Fin 8) :
    ∃ (z : J → Fin 127) (s : J → ℤ), (∀ j, |s j| = 1) ∧
      DigitAxis.diag (fun j a => s j * digits (z j) a) u h =
        ∑ j, |read (vertex (i j)) (window (u j) h)| := by
  let r := fun j => read (vertex (i j)) (window (u j) h)
  let s := fun j => if 0 ≤ r j then (1:ℤ) else -1
  refine ⟨fun j => index (i j),s,fun j => ?_,?_⟩
  · unfold s
    split <;> norm_num
  have eq : DigitAxis.diag (fun j a => s j * digits (index (i j)) a) u h =
      ∑ j, s j * r j := by
    simp only [DigitAxis.diag,r,vertex,read,window,mul_sum,mul_ite,mul_zero,mul_assoc]
  rw [eq]
  apply sum_congr rfl
  intro j _
  change s j * r j = |r j|
  unfold s
  split
  · exact (one_mul _).trans (abs_of_nonneg (by assumption)).symm
  · rw [neg_one_mul,abs_of_neg (by omega)]

end Akita.FpMask
