import Mathlib.Algebra.CharP.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fin.VecNotation
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! A signed two-coordinate alphabet for a four-bit key. Rows of this
table are in Newton interpolation order rather than numeric order. -/

namespace Akita.PairGrid
open Finset

abbrev Index := Fin 16

def point : Index → ℤ × ℤ :=
  ![(0,-2),(0,-1),(0,0),(0,1),(0,2),(-1,-2),(-1,-1),(-1,0),
    (-1,1),(1,-1),(1,0),(1,1),(-2,-1),(-2,0),(2,0),(2,1)]

def key : Index → Index := ![2,5,8,11,14,0,3,6,9,7,10,13,1,4,12,15]

def axis {R : Type*} [CommRing R] (x : R) := x*(x^2-1)*(x^2-4)
def first {R : Type*} [CommRing R] (x y : R) := x*(x^2-1)*y*(2*y-x)
def second {R : Type*} [CommRing R] (x y : R) := y*(y^2-1)*x*(4*x-y+2)

def Allowed {R : Type*} [CommRing R] (x y : R) :=
  axis x = 0 ∧ axis y = 0 ∧ first x y = 0 ∧ second x y = 0

/--
id: F0119
from: [I0052, I0065, I0071]
keywords: [4-bit lookup, coordinate pair, affine encoding]

Every key occurs once and the numeric read is affine over the integers.
-/
theorem code : Function.Bijective key ∧
    ∀ i, ((key i).val : ℤ) = 8 + 2*(point i).1 + 3*(point i).2 := by
  have inv : ∀ i j, key i = key j → i = j := by decide
  exact ⟨⟨fun i j => inv i j, Finite.surjective_of_injective (fun {i j} => inv i j)⟩,
    by decide⟩

/--
id: F0120
from: [I0037, I0071, F0119]
keywords: [4-bit lookup, coordinate pair, balanced octal]

The two coordinates fit balanced octal digits and have joint energy at most five.
-/
theorem small : ∀ i, |(point i).1| ≤ 2 ∧ |(point i).2| ≤ 2 ∧
    (point i).1 ^ 2 + (point i).2 ^ 2 ≤ 5 ∧
    first (point i).1 (point i).2 = 0 ∧ second (point i).1 (point i).2 = 0 := by decide

variable {F : Type*} [Field F] {p : ℕ}

def lift (j : Fin 5) := (j.val : ℤ) - 2

private theorem roots (x : F) : axis x = 0 ↔ ∃ i, x = (lift i : F) := by
  have fac : axis x = x * (x-1) * (x-(-1)) * (x-2) * (x-(-2)) := by
    unfold axis
    ring
  rw [fac]
  simp only [mul_eq_zero, sub_eq_zero]
  constructor
  · rintro ((((e|e)|e)|e)|e)
    · exact ⟨2, by norm_num [lift,e]⟩
    · exact ⟨3, by norm_num [lift,e]⟩
    · exact ⟨1, by norm_num [lift,e]⟩
    · exact ⟨4, by norm_num [lift,e]⟩
    · exact ⟨0, by norm_num [lift,e]⟩
  · rintro ⟨i,rfl⟩
    have cases' : ∀ k, lift k = 0 ∨ lift k = 1 ∨ lift k = -1 ∨ lift k = 2 ∨ lift k = -2 :=
      by decide
    rcases cases' i with h|h|h|h|h <;> norm_num [h]

variable [CharP F p]

private theorem reflect (hp : 144 < p) (z : ℤ) (hz : |z| ≤ 144) :
    (z : F) = 0 ↔ z = 0 := by
  constructor
  · intro h
    have lt : |z| < (p:ℤ) := lt_of_le_of_lt hz (by exact_mod_cast hp)
    have dvd := (CharP.intCast_eq_zero_iff F p z).mp h
    exact abs_eq_zero.mp (Int.eq_zero_of_dvd_of_nonneg_of_lt (abs_nonneg _) lt
      (by rcases le_total 0 z with h|h
          · rwa [abs_of_nonneg h]
          · rwa [abs_of_nonpos h, dvd_neg]))
  · intro h
    simp [h]

set_option maxRecDepth 2048 in
private theorem grid : ∀ i j : Fin 5,
    |first (lift i) (lift j)| ≤ 144 ∧ |second (lift i) (lift j)| ≤ 144 ∧
    ((first (lift i) (lift j) = 0 ∧ second (lift i) (lift j) = 0) ↔
      ∃ k, (lift i, lift j) = point k) := by decide

/--
id: F0121
from: [I0020, I0071, F0120]
keywords: [4-bit lookup, coordinate pair, quintic membership]

The four quintics are exact even on malicious field inputs. The
characteristic bound suffices to reflect both cross terms on the grid.
-/
theorem membership (hp : 144 < p) (x y : F) :
    Allowed x y ↔ ∃ k, x = ((point k).1 : F) ∧ y = ((point k).2 : F) := by
  constructor
  · rintro ⟨hx,hy,h,k⟩
    obtain ⟨i,rfl⟩ := (roots x).mp hx
    obtain ⟨j,rfl⟩ := (roots y).mp hy
    obtain ⟨l,r,iff'⟩ := grid i j
    have h₁ : first (lift i) (lift j) = 0 :=
      (reflect (F := F) hp _ l).mp (by simpa [first] using h)
    have h₂ : second (lift i) (lift j) = 0 :=
      (reflect (F := F) hp _ r).mp (by simpa [second] using k)
    obtain ⟨z,ez⟩ := iff'.mp ⟨h₁,h₂⟩
    exact ⟨z, by rw [← ez], by rw [← ez]⟩
  · rintro ⟨k,rfl,rfl⟩
    have ok : ∀ i, axis (point i).1 = 0 ∧ axis (point i).2 = 0 := by decide
    refine ⟨?_, ?_, ?_, ?_⟩
    · simpa [axis] using congrArg (fun z : ℤ => (z:F)) (ok k).1
    · simpa [axis] using congrArg (fun z : ℤ => (z:F)) (ok k).2
    · simpa [first] using congrArg (fun z : ℤ => (z:F)) (small k).2.2.2.1
    · simpa [second] using congrArg (fun z : ℤ => (z:F)) (small k).2.2.2.2

def row (k : Index) : ℕ :=
  if k.val < 5 then 0 else if k.val < 9 then 1 else if k.val < 12 then 2 else
    if k.val < 14 then 3 else 4

def col (k : Index) : ℕ := k.val - ([0,5,9,12,14] : List ℕ).getD (row k) 0

def previousX (k : Index) := ([0,-1,1,-2] : List ℤ).take (row k)
def previousY (k : Index) :=
  ([-2,-1,0,1] : List ℤ).drop (if row k < 2 then 0 else if row k < 4 then 1 else 2)
    |>.take (col k)

def newton {R : Type*} [CommRing R] (k : Index) (x y : R) : R :=
  ((previousX k).map (fun t : ℤ => x - (t:R))).prod *
  ((previousY k).map (fun t : ℤ => y - (t:R))).prod

/--
id: F0122
from: [I0025, I0071]
keywords: [4-bit lookup, coordinate pair, interpolation degree]

At most five affine factors occur in each interpolation basis element.
-/
theorem degree : ∀ k, (previousX k).length + (previousY k).length ≤ 5 := by decide

set_option maxRecDepth 2048 in
private theorem basis_check : ∀ i j : Index,
    (i < j → newton j (point i).1 (point i).2 = 0) ∧
    (i = j → newton j (point i).1 (point i).2 ≠ 0 ∧
      |newton j (point i).1 (point i).2| ≤ 144) := by decide

private theorem base_change (k : Index) (x y : ℤ) :
    ((newton k x y : ℤ) : F) = newton k (x:F) (y:F) := by
  simp [newton, Int.cast_list_prod, List.map_map, Function.comp_def]

private theorem triangular (hp : 144 < p) (i j : Index) :
    (i < j → newton j ((point i).1:F) ((point i).2:F) = 0) ∧
    (i = j → newton j ((point i).1:F) ((point i).2:F) ≠ 0) := by
  rw [← base_change j (point i).1 (point i).2]
  obtain ⟨lo,hi⟩ := basis_check i j
  exact ⟨fun l => by rw [lo l, Int.cast_zero],
    fun e nz => (hi e).1 ((reflect hp _ (hi e).2).mp nz)⟩

/--
id: F0123
from: [I0071, F0110, F0119, F0122]
keywords: [4-bit lookup, coordinate pair, forbidden keys, LUT]

Every lookup, including a forbidden-key mask, uses the same two
variables and sixteen public coefficients.
-/
theorem lookup (hp : 144 < p) (f : Index → F) :
    ∃ a : Index → F, ∀ i, ∑ j, a j * newton j ((point i).1:F) ((point i).2:F) = f (key i) := by
  let M (i j : Index) := newton j ((point i).1:F) ((point i).2:F)
  have step (k : ℕ) : ∃ a : Index → F, ∀ i : Index, i.val < k →
      ∑ j, a j * M i j = f (key i) := by
    induction k with
    | zero => exact ⟨0, fun i hi => by omega⟩
    | succ k ih =>
      obtain ⟨a,ha⟩ := ih
      by_cases e : k < 16
      · let t : Index := ⟨k,e⟩
        let c := (f (key t) - ∑ j, a j * M t j) / M t t
        refine ⟨fun j => a j + if j = t then c else 0, ?_⟩
        intro i hi
        simp only [add_mul, sum_add_distrib, ite_mul, zero_mul, sum_ite_eq', mem_univ,
          ↓reduceIte]
        by_cases h : i = t
        · subst i
          dsimp only [c]
          rw [div_mul_cancel₀ _ ((triangular hp t t).2 rfl)]
          ring
        · have ne : i.val ≠ k := fun a => h (Fin.ext a)
          have lt : i < t := show i.val < k by omega
          rw [show M i t = 0 from (triangular hp i t).1 lt, mul_zero, add_zero]
          exact ha i lt
      · exact ⟨a, fun i _ => ha i (by omega)⟩
  obtain ⟨a,ha⟩ := step 16
  exact ⟨a, fun i => ha i i.isLt⟩

/--
id: F0124
from: [I0071, F0123]
keywords: [4-bit lookup, coordinate pair, dimension lower bound]

Fifteen public coefficients cannot specify every table on sixteen
keys over a finite field. In particular this rules out degree four in
two fixed coordinates, with no auxiliary value or adaptive code.
-/
theorem lower [Fintype F] (interpret : (Fin 15 → F) → Index → F) :
    ¬ Function.Surjective interpret := by
  intro h
  have few := Fintype.card_le_of_surjective interpret h
  simp only [Fintype.card_fun, Fintype.card_fin, Index] at few
  exact (pow_lt_pow_right₀ (Fintype.one_lt_card : 1 < Fintype.card F)
    (by decide : 15 < 16)).not_ge few

end Akita.PairGrid
