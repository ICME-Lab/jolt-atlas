import Akita.TernaryGain
import Akita.ScoreProjection

/-! I0711. Degree-eleven normalization using one product.
Ranges and a common preselected guard are still required. -/
namespace Akita.TernaryProjection
open Finset RatioDirection TernaryRow CeilingEnergy CeilingPacket
open ScorePacket SignedCount
open RoundTie (P)
noncomputable section
variable {I : Type*} [Fintype I]
variable (F : Type*) [Field F]

def run {n : ℕ} (a : I → Word n) (x z : I → Row) (d t s v w : I → ℤ) (g : ℤ) :=
  TernaryGain.charge a (src F x d) (hi F z) (lo F z d) (goalHi F d s v) (goalLo F d s w)
    (ScoreCast.pooled F t g)

/--
id: F5271
from: [I0706, I0709, I0711, F5218, F5261, E05072]
keywords: [ten variables, eleven degree, paired ternary labels, pooled normalization]

Every permitted group admits one labelling independent of the field.
-/
theorem labels (x : I → Row) (d t c r : I → ℤ) (cfg : setup x d t c r) :
    ∃ a : I → Word 10, ∀ (K : Type*) [Field K], SharpProduct.built I K 11 a := by
  have b := cfg.1.1
  rw [card_univ] at b
  exact SharpProduct.ten I (by omega)

variable [CharP F P]

/--
id: F5272
from: [I0708, I0709, I0711, F5191, F5217, F5219, F5269, E05056]
keywords: [honest normalization, common guard, completeness, ternary test]

Fix all witnesses once. The intended scale and direction then
pass for every draw.
-/
theorem honest {n : ℕ} (a : I → Word n)
    (x h y : I → Row) (d t c r p q : I → ℤ) (cfg : setup x d t c r)
    (opt : ∀ i, cert (x i) (y i) 8192 (p i) (q i))
    (ok : ∀ i, ((d i-1)*q i<p i ∧ p i≤d i*q i) ∧ code (x i) (d i) 1=h i) :
    ∃ z u s v w g, ranges x z u d c r s v w g ∧ (∀ i, current (z i)=h i) ∧
      ∀ ρ, run F a x z d t s v w g ρ=0 := by
  obtain ⟨z,u,s,v,w,acc,e⟩ := (JointPacket.semantics _ _ _ _ _ _ _ _ _ cfg opt).mpr ok
  obtain ⟨g,b,yes⟩ := (equivalence F _ _ _ _ _ _ _ _ _ _ cfg.2.1).mp acc
  exact ⟨z,u,s,v,w,g,b,e,TernaryGain.honest a _ _ _ _ _ _ yes⟩

/--
id: F5273
from: [I0706, I0708, I0709, I0711, F5191, F5217, F5220, F5270, F5271, E05056, E05072]
keywords: [incorrect normalization, wrong divisor, fixed guard, degree eleven, alphabet fraction]

A fixed bad scale or output with separately checked ranges passes
on at most eleven over the alphabet size of a nonempty uniform grid.
-/
theorem wrong [DecidableEq F] (a : I → Word 10) (ha : SharpProduct.built I F 11 a)
    (x y z u : I → Row) (d t c r p q s v w : I → ℤ)
    (g : ℤ) (cfg : setup x d t c r) (opt : ∀ i, cert (x i) (y i) 8192 (p i) (q i))
    (b : ranges x z u d c r s v w g)
    (bad : ¬∀ i, ((d i-1)*q i<p i ∧ p i≤d i*q i) ∧ code (x i) (d i) 1=current (z i))
    (S : Finset F) :
    #{ρ ∈ Fintype.piFinset (fun _ : Fin 10 => S) | run F a x z d t s v w g ρ=0} /
      (#S^10 : ℚ≥0) ≤ (11 : ℚ≥0) / #S := by
  have no : ¬data F x z d t s v w g := by
    intro e
    have ck := (equivalence F _ _ _ _ _ _ _ _ _ _ cfg.2.1).mpr ⟨g,b,e⟩
    exact bad ((JointPacket.semantics _ _ _ _ _ _ _ _ _ cfg opt).mp
      ⟨z,u,s,v,w,ck,fun _ => rfl⟩)
  exact TernaryGain.count a 11 ha _ _ _ _ _ _ no S

end
end Akita.TernaryProjection
