import Akita.Q4Contraction
import Akita.PrefixProduct

/-! I0792. Twenty entries price three entire tables with a common
multilinear point and the actual coefficients b, b*z and g. -/
namespace Akita.Q4Triple
open Finset Suffix RowCheck ChallengeRuns
open EntryPrices (oneBlock)
noncomputable section
variable {F : Type} [Field F] [Fintype F] [DecidableEq F] {n : ℕ}

omit [DecidableEq F] in
/--
id: F6173
from: [I0792, F5484, F1520]
keywords: [single tag, offset, linear, arbitrary section]

One nonzero coefficient is protected against any fixed offset.
-/
theorem tag (a : F) (nz : a≠0) : protectedAt 1 (fun x => x*a) := by
  intro c s eq
  have h : s.card≤1 := card_le_one.mpr fun x hx y hy =>
    PrefixProduct.separate a c x y (.inl nz) (eq _ hx) (eq _ hy)
  exact Nat.mul_le_mul_right _ h

def combo (c n j : F) (a : F × F × F) :=
  a.2.1*(c+a.1*n)+a.2.2*j

/--
id: F6174
from: [I0792, F6173, F5484, F1520, F0534]
keywords: [three statistics, two scalar tags, repeated tag, cancellation]

Even if the norm and cross cancel at one z, mixing with the
jump statistic incurs at most one further unit.
-/
theorem scalar (c h j : F) (nz : ¬(h=0 ∧ c=0 ∧ j=0)) :
    protectedAt 2 (combo c h j) := by
  intro k s ok
  let rare := univ.filter fun z => c+z*h=0 ∧ j=0
  have price : bound (Q F) 1 rare := by
    apply Nat.mul_le_mul_right
    apply card_le_one.mpr
    intro x hx y hy
    obtain ⟨u,e⟩ := (mem_filter.mp hx).2
    exact PrefixProduct.separate h c x y (by by_contra! g; exact nz ⟨g.1,g.2,e⟩)
      u (mem_filter.mp hy).2.1
  apply Suffix.join s rare _ 1 1 price
  intro z hz
  have diff : c+z*h≠0 ∨ j≠0 := by
    by_contra! f
    exact hz (mem_filter.mpr ⟨mem_univ _,f⟩)
  apply disjoint (a:=1) (b:=1) (fun x => x*(c+z*h)) (fun y => y*j)
    (diff.imp (tag _) (tag _)) k
  exact fun y hy => ok (z,y) (mem_filter.mp hy).2

abbrev Sample (F : Type) (n : ℕ) := V F n × F × F × F
def eval (c h j : Row n → F) (a : Sample F n) :=
  combo (EntryPrices.project c a.1) (EntryPrices.project h a.1)
    (EntryPrices.project j a.1) a.2

/--
id: F6175
from: [I0792, F6174, F1487, F0534]
keywords: [common projected point, whole rows, at most n plus two, all budgets]

Any wrong cell in the three arrays suffices, so the charge uses
one common point and no factor for the number of arrays.
-/
theorem price (c h j : Row n → F) (bad : ∃ i, ¬(h i=0 ∧ c i=0 ∧ j i=0)) :
    protectedAt (n+2) (eval c h j) := by
  intro k s ok
  obtain ⟨i,ne⟩ := bad
  let rare := univ.filter fun x =>
    EntryPrices.project h x=0 ∧ EntryPrices.project c x=0 ∧ EntryPrices.project j x=0
  have bound' : bound (Q F) n rare := by
    by_cases v : h i=0
    · by_cases w : c i=0
      · exact oneBlock j i (fun e => ne ⟨v,w,e⟩) (Equiv.refl _) _ fun _ a => (mem_filter.mp a).2.2.2
      exact oneBlock c i w (Equiv.refl _) _ fun _ a => (mem_filter.mp a).2.2.1
    exact oneBlock h i v (Equiv.refl _) _ fun _ a => (mem_filter.mp a).2.1
  apply Suffix.join s rare _ _ _ bound'
  intro x hx
  exact scalar _ _ _ (fun h => hx (mem_filter.mpr ⟨mem_univ _,h⟩))
    k _ fun y hy => ok (x,y) (mem_filter.mp hy).2

end
end Akita.Q4Triple
