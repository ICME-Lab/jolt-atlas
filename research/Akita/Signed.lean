import Akita.Selector
import Mathlib.Algebra.CharP.Basic

/-! One signed monomial encodes one four-bit key. All identities here
are over the original Boolean row index, before multilinear extension. -/

namespace Akita.Signed
open Finset Orbit

abbrev Key := Fin 16
abbrev Lane := Fin 8

def key (j : Lane) (s : Bool) : Key := if s then ⟨8+j.val, by omega⟩ else ⟨7-j.val, by omega⟩

/--
id: F0081
from: [I0065]
keywords: [signed selector, lookup, key recovery]

The lane and sign recover the entire key, including both central values.
-/
theorem bijective : Function.Bijective (fun a : Lane × Bool => key a.1 a.2) := by
  constructor
  · rintro ⟨j,s⟩ ⟨k,t⟩ h
    have e := congrArg Fin.val h
    cases s <;> cases t <;> simp only [key, Bool.false_eq_true, ↓reduceIte] at e <;>
      first | omega | exact Prod.ext (Fin.ext (by dsimp; omega)) rfl
  · intro d
    by_cases h : d.val < 8
    · exact ⟨(⟨7-d.val, by omega⟩, false), Fin.ext (by simp [key]; omega)⟩
    · exact ⟨(⟨d.val-8, by omega⟩, true), Fin.ext (by simp [key]; omega)⟩

variable {R : Type*} [CommRing R]

def row (j : Lane) (s : Bool) (i : Lane) : R :=
  if i = j then if s then 1 else -1 else 0

/--
id: F0082
from: [I0065, F0081]
keywords: [signed selector, lookup, affine digit]

A digit or packed address is affine in a live signed row.
-/
theorem digit (j : Lane) (s : Bool) :
    15 + ∑ i : Lane, (2 * (i.val : R) + 1) * row j s i = 2 * ((key j s).val : R) := by
  rw [sum_eq_single j]
  · cases s <;> simp [row, key, Nat.cast_sub (show j.val ≤ 7 by omega)] <;> ring
  · intro i _ ne
    simp [row, ne]
  · simp

def read (f : Key → R) (y : Lane → R) : R := ∑ j,
  ((f (key j true) - f (key j false)) * y j +
  (f (key j true) + f (key j false)) * y j ^ 2)

/--
id: F0083
from: [I0024, I0065, F0081]
keywords: [signed selector, lookup, odd and even parts]

The odd and even parts give twice any requested lookup, including width masks.
-/
theorem lookup (f : Key → R) (j : Lane) (s : Bool) :
    read f (row j s) = 2 * f (key j s) := by
  unfold read
  rw [sum_eq_single j]
  · cases s <;> simp [row] <;> ring
  · intro i _ ne
    simp [row, ne]
  · simp

variable {F : Type*} [Field F] {p : ℕ} [CharP F p]

def Valid (live : Bool) (y : Lane → F) :=
  (live = false ∧ y = 0) ∨ (live = true ∧ ∃ j s, y = row j s)

private theorem roots (z : F) (h : z^3 = z) : z = 0 ∨ z = 1 ∨ z = -1 := by
  have e : z * ((z-1)*(z+1)) = 0 := by linear_combination h
  simpa only [mul_eq_zero, sub_eq_zero, add_eq_zero_iff_eq_neg] using e

/--
id: F0084
from: [I0020, I0065]
keywords: [signed selector, lookup, cubic membership]

Cubic membership and the row mass characterize both live keys and empty padding.
-/
theorem cubic (hp : 8 < p) (live : Bool) (y : Lane → F) :
    ((∀ i, y i ^ 3 = y i) ∧ (∑ i, y i ^ 2) = if live then 1 else 0) ↔ Valid live y := by
  classical
  constructor
  · rintro ⟨h, m⟩
    let S := univ.filter fun i => y i ≠ 0
    have sq (i : Lane) : y i ^ 2 = if y i ≠ 0 then (1:F) else 0 := by
      rcases roots _ (h i) with e|e|e <;> simp [e]
    have count : (∑ i, y i ^ 2) = (S.card : F) := by simp only [sq, sum_boole, S]
    have small : S.card ≤ 8 := by simpa [Lane] using card_filter_le univ (fun i => y i ≠ 0)
    have c : S.card = if live then 1 else 0 := by
      apply CharP.natCast_injOn_Iio F p (lt_of_le_of_lt small hp)
      · change (if live then 1 else 0) < p
        split <;> omega
      · rw [← count, m]
        split <;> simp
    cases live
    · left
      refine ⟨rfl, funext fun i => ?_⟩
      have z : S = ∅ := card_eq_zero.mp (by simpa using c)
      by_contra ne
      have : i ∈ S := mem_filter.mpr ⟨mem_univ _, ne⟩
      simp [z] at this
    · right
      obtain ⟨j, hj⟩ := card_eq_one.mp (show S.card = 1 by simpa using c)
      have nz (i : Lane) : y i ≠ 0 ↔ i = j := by
        have e : i ∈ S ↔ i = j := by rw [hj, mem_singleton]
        simpa [S] using e
      have rep (s : Bool) (e : y j = if s then 1 else -1) : y = row j s := by
        funext i
        by_cases he : i = j
        · simp [row, he, e]
        · simp [row, he, not_ne_iff.mp (mt (nz i).mp he)]
      refine ⟨rfl, j, ?_⟩
      rcases roots _ (h j) with e|e|e
      · exact ((nz j).mpr rfl e).elim
      · exact ⟨true, rep true e⟩
      · exact ⟨false, rep false e⟩
  · rintro (⟨rfl,rfl⟩|⟨rfl,j,s,rfl⟩)
    · simp
    · constructor
      · intro i
        cases s <;> by_cases e : i = j <;> norm_num [row, e]
      · rw [sum_eq_single j]
        · cases s <;> simp [row]
        · intro i _ he
          simp [row, he]
        · simp

/--
id: F0085
from: [I0065, F0084]
keywords: [signed selector, lookup, quadratic constraints]

A linear row sum replaces the cubic test with quadratics. An independent
constraint must tie that sum to the very same committed table.
-/
theorem quadratic (hp : 8 < p) (live : Bool) (y : Lane → F) :
    ((∀ i, y i ^ 2 = (∑ j, y j) * y i) ∧
      (∑ i, y i ^ 2) = if live then 1 else 0) ↔ Valid live y := by
  constructor
  · rintro ⟨h, m⟩
    apply (cubic hp live y).mp
    refine ⟨fun i => ?_, m⟩
    let t := ∑ j, y j
    have ht : t^2 = if live then 1 else 0 := by
      rw [← m]
      simp only [h, ← mul_sum, t, sq]
    change y i ^ 3 = y i
    have e : y i ^ 3 = t^2 * y i := by
      dsimp [t]
      linear_combination (y i + ∑ j, y j) * h i
    rw [e, ht]
    cases live
    · have tz : t = 0 := eq_zero_of_pow_eq_zero (by simpa using ht : t^2 = 0)
      have yz : y i = 0 := eq_zero_of_pow_eq_zero (by rw [h i]; change t * _ = 0; rw [tz, zero_mul] :
        y i ^ 2 = 0)
      simp [yz]
    · simp
  · intro v
    refine ⟨?_, ((cubic hp live y).mpr v).2⟩
    rcases v with ⟨rfl,rfl⟩|⟨rfl,j,s,rfl⟩
    · simp
    · intro i
      cases s <;> by_cases h : i = j <;> simp [row, h, sq]

abbrev Indices := Key → Option (Lane × Bool)
def physical (g : Key) (u a : Lane) : Fin 1024 := ⟨64*g.val + 8*a.val + u.val, by omega⟩

/--
id: F0086
from: [I0062, I0065, F0077]
keywords: [signed selector, lookup, lane permutation]

Reorder the three lane bits and three intra-ring row bits without changing capacity.
-/
theorem reindex : Function.Bijective
    (fun t : Key × Lane × Lane => physical t.1 t.2.1 t.2.2) := by
  constructor
  · rintro ⟨g,u,a⟩ ⟨h,v,b⟩ e
    have eq := congrArg Fin.val e
    dsimp [physical] at eq
    exact Prod.ext (Fin.ext (by dsimp; omega))
      (Prod.ext (Fin.ext (by dsimp; omega)) (Fin.ext (by dsimp; omega)))
  · intro i
    exact ⟨(⟨i.val / 64, by omega⟩, ⟨i.val % 8, by omega⟩,
      ⟨i.val / 8 % 8, by omega⟩), Fin.ext (by dsimp [physical]; omega)⟩

def group (i : Pos) : Key := ⟨i.val / 8, by omega⟩
def lane (i : Pos) : Lane := ⟨i.val % 8, by omega⟩

def weight (x : Indices) (r i : Pos) : ℤ :=
  match x (group (r-i)) with
  | none => 0
  | some (a,s) => (if i ≤ r then 1 else -1) * row a s (lane (r-i))

/--
id: F0087
from: [I0065, F0079, F0086]
keywords: [signed selector, lookup, monomial count]

At most sixteen signed monomials per block can reach a fixed output coefficient.
-/
theorem good (x : Indices) (r : Pos) :
    (∀ i, |weight x r i| ≤ 1) ∧ (active (weight x r)).card ≤ 16 := by
  constructor
  · intro i
    unfold weight
    split
    · simp
    · unfold row
      split_ifs <;> norm_num
  · have on (i : Pos) (hi : i ∈ active (weight x r)) :
        (x (group (r-i))).map Prod.fst = some (lane (r-i)) := by
      have h := (mem_filter.mp hi).2
      cases e : x (group (r-i)) with
      | none => simp [weight, e] at h
      | some a =>
        by_contra n
        have neq : lane (r-i) ≠ a.1 := by simpa [eq_comm] using n
        simp [weight, e, row, neq] at h
    have le : (active (weight x r)).card ≤ (univ : Finset Key).card := by
      apply card_le_card_of_injOn (fun i => group (r - i)) (fun _ _ => mem_univ _)
      intro i hi j hj e
      change group (r - i) = group (r - j) at e
      have f := on i hi
      rw [e, on j hj] at f
      have g := congrArg Fin.val e
      have l := congrArg Fin.val (Option.some.inj f)
      dsimp [group, lane] at g l
      have he : r - i = r - j := Fin.ext (by omega)
      exact sub_right_inj.mp he
    simpa [Key] using le

end Akita.Signed
