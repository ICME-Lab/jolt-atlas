import Akita.Orbit

/-! A 1024-coefficient selector ring acted on by U = X^8.
One variable of a 16-way lookup is a choice of a lane, not its value. -/

namespace Akita.Selector
open Orbit Finset

abbrev Chunk := Fin 8
abbrev Lane := Fin 16
abbrev Indices := Chunk → Option Lane

def physical (g u : Chunk) (a : Lane) : Fin 1024 := ⟨128*g.val + 8*a.val + u.val, by omega⟩

/--
id: F0077
from: [I0056, I0062]
keywords: [one-hot selector, ring layout, index permutation]

The new hot indices form a permutation of the 1024 ring coefficients.
-/
theorem reindex : Function.Bijective
    (fun t : Chunk × Chunk × Lane => physical t.1 t.2.1 t.2.2) := by
  constructor
  · rintro ⟨g,u,a⟩ ⟨h,v,b⟩ eq
    have e := congrArg Fin.val eq
    dsimp [physical] at e
    exact Prod.ext (Fin.ext (by dsimp; omega))
      (Prod.ext (Fin.ext (by dsimp; omega)) (Fin.ext (by dsimp; omega)))
  · intro i
    refine ⟨(⟨i.val / 128, by omega⟩, ⟨i.val % 8, by omega⟩,
      ⟨i.val / 8 % 16, by omega⟩), Fin.ext ?_⟩
    dsimp [physical]
    omega

/--
id: F0078
from: [I0056, I0062, F0077]
keywords: [one-hot selector, ring layout, axis exchange]

The table and evaluation weights use the same exchange of axes.
All other axes can be fixed or summed outside this identity.
-/
theorem read {R : Type*} [CommRing R] (t : Chunk → Chunk → Lane → R)
    (G U : Chunk → R) (A : Lane → R) :
    (∑ g, ∑ u, ∑ a, G g * U u * A a * t g u a) =
      ∑ g, ∑ a, ∑ u, G g * A a * U u * t g u a := by
  refine sum_congr rfl fun g _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun a _ => sum_congr rfl fun u _ => by ring

def group (i : Pos) : Chunk := ⟨i.val / 16, by omega⟩
def lane (i : Pos) : Lane := ⟨i.val % 16, by omega⟩

/-- For fixed output r and shift i the source is at r-i modulo 128.
If i exceeds r the wrap through U^128 = -1 contributes a minus sign. -/
def weight (x : Indices) (r i : Pos) : ℤ :=
  if x (group (r - i)) = some (lane (r - i)) then if i ≤ r then 1 else -1 else 0

/--
id: F0079
from: [I0024, I0062, I0063, F0073, F0077]
keywords: [one-hot selector, ring layout, active shifts]

Each active shift identifies a different source chunk, for any digit
assignment. A missing entry is allowed for an unused chunk.
-/
theorem good (x : Indices) (r : Pos) : Good (weight x r) := by
  constructor
  · intro i
    unfold weight
    split_ifs <;> norm_num
  · have on (i : Pos) (hi : i ∈ active (weight x r)) :
        x (group (r - i)) = some (lane (r - i)) := by
      by_contra ne
      exact (mem_filter.mp hi).2 (by simp [weight, ne])
    have le : (active (weight x r)).card ≤ (univ : Finset Chunk).card := by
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
    simpa [Chunk] using le

/--
id: F0080
from: [I0038, I0063, F0076]
keywords: [one-hot selector, ring layout, balanced octal]

Exact asymmetric reach of three balanced octal digits, including
negative endpoints. The offset below is the sum of the three digit biases.
-/
theorem octal (z : ℤ) : (-292 ≤ z ∧ z ≤ 219) ↔
    ∃ a b c : ℤ, (-4 ≤ a ∧ a ≤ 3) ∧ (-4 ≤ b ∧ b ≤ 3) ∧ (-4 ≤ c ∧ c ≤ 3) ∧
      z = a + 8*b + 64*c := by
  constructor
  · intro h
    exact ⟨(z+292)%8-4, (z+292)/8%8-4, (z+292)/64-4, by omega⟩
  · rintro ⟨a,b,c,ha,hb,hc,e⟩
    omega

end Akita.Selector
