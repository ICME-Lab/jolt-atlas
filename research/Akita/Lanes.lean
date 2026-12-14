import Akita.Columns

/-! Sparse shifts of a single centered weight digit. A row of 2048 words
has sixteen disjoint lanes. Bounds apply to any partial sum, including
arbitrary subsets of the chosen terms. -/
namespace Akita.Lanes
open Finset

abbrev Pos := Fin 128
abbrev Addr := Fin 8 × Pos

def source (i j : Pos) : Pos := ⟨(i.val + 128 - j.val) % 128, by omega⟩

def rot (i : Pos) (a : Addr) : Addr := (a.1, source i a.2)

def start (negative : Bool) (j : Pos) : ℕ :=
  (if negative then 256 else 128) - j.val

def read (x : Pos → ℤ) (h : ℕ) : ℤ :=
  let w := x ⟨h % 128, by omega⟩
  if 128 ≤ h ∧ h < 256 then w else -w

def term (x : Pos → ℤ) (i j : Pos) (negative : Bool) : ℤ :=
  let w := x (source i j)
  (if negative then -1 else 1) * (if i.val < j.val then -w else w)

/--
id: F0370
from: [I0112, F0125]
keywords: [sparse response, negacyclic convolution, lane preservation]

An embedded shift preserves each of the sixteen residues and its wrap sign.
-/
theorem lanes (i j : Pos) (k : Fin 16) :
    (16*i.val + k.val + 2048 - 16*j.val) % 2048 =
      16*(source i j).val + k.val ∧
    (16*i.val + k.val < 16*j.val ↔ i.val < j.val) := by
  unfold source
  dsimp
  omega

/--
id: F0371
from: [I0112, F0370]
keywords: [sparse response, negacyclic convolution, signed windows]

Every signed read stays inside three windows and selects the same lane index.
-/
theorem address (i j : Pos) (k : Fin 16) (negative : Bool) :
    16*(start negative j + i.val) + k.val < 3*2048 ∧
    (start negative j + i.val) % 128 = (source i j).val := by
  cases negative <;> simp [start, source] <;> omega

/--
id: F0372
from: [I0112, F0371]
keywords: [sparse response, negacyclic convolution, signed shift]

Indexing the signed triple gives exactly a signed negacyclic term.
-/
theorem window (x : Pos → ℤ) (i j : Pos) (negative : Bool) :
    read x (start negative j + i.val) = term x i j negative := by
  have h : (⟨(start negative j + i.val) % 128, by omega⟩ : Pos) = source i j :=
    Fin.ext (address i j 0 negative).2
  simp only [read, term, h]
  cases negative <;> simp [start] <;> split_ifs <;> omega

/--
id: F0373
from: [I0112, F0079]
keywords: [sparse response, negacyclic convolution, distinct sources]

At a fixed output, distinct block and shift pairs select distinct addresses.
-/
theorem injective (i : Pos) : Function.Injective (rot i) := by
  rintro ⟨a, u⟩ ⟨b, v⟩ he
  simp only [rot, Prod.mk.injEq] at he
  have e := congrArg Fin.val he.2
  dsimp [source] at e
  exact Prod.ext he.1 (Fin.ext (by dsimp; omega))

/--
id: F0374
from: [I0112, F0372]
keywords: [sparse response, negacyclic convolution, sparse summation]

The window result equals the direct sparse sum for any selected terms.
-/
theorem response (x : Addr → ℤ) (i : Pos) (negative : Addr → Bool) (S : Finset Addr) :
    (∑ a ∈ S, read (fun p => x (a.1,p)) (start (negative a) a.2 + i.val)) =
    ∑ a ∈ S, term (fun p => x (a.1,p)) i a.2 (negative a) := by
  exact sum_congr rfl fun a _ => window _ _ _ _

def excess (x : Addr → ℤ) (c : ℤ) (a : Addr) := max (|x a| - c) 0

def bound (x : Addr → ℤ) (c : ℤ) := 248*c + ∑ a, excess x c a

/--
id: F0375
from: [I0112]
keywords: [sparse response, negacyclic convolution, magnitude bound]

A single threshold bounds every subset of at most 248 magnitudes.
-/
theorem cap (x : Addr → ℤ) (c : ℤ) (hc : 0 ≤ c)
    (T : Finset Addr) (n : T.card ≤ 248) :
    ∑ a ∈ T, |x a| ≤ bound x c := by
  calc
    _ ≤ ∑ a ∈ T, (c + excess x c a) := by
      refine sum_le_sum fun a _ => ?_
      unfold excess
      omega
    _ = (T.card : ℤ)*c + ∑ a ∈ T, excess x c a := by
      rw [sum_add_distrib, sum_const, nsmul_eq_mul]
    _ ≤ bound x c := by
      refine add_le_add (mul_le_mul_of_nonneg_right (by exact_mod_cast n) hc) ?_
      exact sum_le_sum_of_subset_of_nonneg (subset_univ T) fun a _ _ => le_max_right _ _

/--
id: F0376
from: [I0112, F0373, F0375]
keywords: [sparse response, negacyclic convolution, registration certificate]

Each signed partial response inherits the registration certificate.
-/
theorem subtotal (x : Addr → ℤ) (i : Pos) (negative : Addr → Bool)
    (S : Finset Addr) (n : S.card ≤ 248)
    (c : ℤ) (hc : 0 ≤ c) :
    |∑ a ∈ S, term (fun p => x (a.1,p)) i a.2 (negative a)| ≤ bound x c := by
  calc
    _ ≤ ∑ a ∈ S, |term (fun p => x (a.1,p)) i a.2 (negative a)| :=
      abs_sum_le_sum_abs _ _
    _ = ∑ a ∈ S.image (rot i), |x a| := by
      rw [sum_image (injective i).injOn]
      refine sum_congr rfl fun a _ => ?_
      unfold term rot
      dsimp
      split_ifs <;> simp
    _ ≤ bound x c := cap x c hc _ (card_image_le.trans n)

/--
id: F0377
from: [I0112]
keywords: [sparse response, negacyclic convolution, 31 taps]

Eight blocks with at most 31 distinct terms each supply at most 248 terms.
-/
theorem groups (shifts : Fin 8 → Finset Pos)
    (size : ∀ b, (shifts b).card ≤ 31)
    (S : Finset Addr) (hS : ∀ a ∈ S, a.2 ∈ shifts a.1) :
    S.card ≤ 248 := by
  have h : S ⊆ univ.biUnion (fun b => (shifts b).image (fun j => (b,j))) := by
    intro a ha
    exact mem_biUnion.mpr ⟨a.1, mem_univ _, mem_image.mpr ⟨a.2, hS a ha, rfl⟩⟩
  apply (card_le_card h).trans
  apply card_biUnion_le.trans
  exact (sum_le_sum (fun b _ => card_image_le.trans (size b))).trans (by simp)

/--
id: F0378
from: [I0112, F0374, F0376, F0377]
keywords: [sparse response, negacyclic convolution, narrow accumulator]

The excess test at 48 puts every intermediate sum, in any order, within signed 16-bit range.
-/
theorem narrow (x : Addr → ℤ) (i : Pos) (negative : Addr → Bool)
    (shifts : Fin 8 → Finset Pos) (size : ∀ b, (shifts b).card ≤ 31)
    (S : Finset Addr) (hS : ∀ a ∈ S, a.2 ∈ shifts a.1)
    (cert : (∑ a, excess x 48 a) ≤ 20863) :
    |∑ a ∈ S, read (fun p => x (a.1,p)) (start (negative a) a.2 + i.val)| ≤ 32767 := by
  rw [response]
  apply (subtotal x i negative S (groups shifts size S hS) 48 (by norm_num)).trans
  unfold bound
  omega

/--
id: F0379
from: [I0112, F0378]
keywords: [sparse response, negacyclic convolution, wide accumulator]

The sum across any subset of the 36 certified columns fits a signed 32-bit word.
-/
theorem wide {α : Type*} (S : Finset α) (n : S.card ≤ 36)
    (z : α → ℤ) (h : ∀ j ∈ S, |z j| ≤ 32767) :
    |∑ j ∈ S, z j| ≤ 1179612 := by
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum h).trans ?_)
  rw [sum_const, nsmul_eq_mul]
  omega

/--
id: F0380
from: [I0112]
keywords: [sparse response, negacyclic convolution, Q10 fallback]

Without the excess certificate, the original Q10 envelope still permits signed 32-bit accumulation.
-/
theorem fallback {α : Type*} (S : Finset α) (n : S.card ≤ 36*8*31)
    (z : α → ℤ) (h : ∀ j ∈ S, |z j| ≤ 2048) :
    |∑ j ∈ S, z j| ≤ 18284544 := by
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum h).trans ?_)
  rw [sum_const, nsmul_eq_mul]
  omega
end Akita.Lanes
