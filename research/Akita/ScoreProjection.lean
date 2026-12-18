import Akita.ScorePacket

/-! I0709. The guard and every word must precede evaluation.
Only the arithmetic projection is counted here. -/
namespace Akita.ScoreProjection
open Finset RatioDirection TernaryRow CeilingEnergy CeilingPacket
open ScorePacket MirrorSlots
open RoundTie (P)
noncomputable section
variable {I : Type*} [Fintype I]
variable (F : Type*) [Field F] [CharP F P]

/--
id: F5218
from: [I0706, I0709, F5157, F5158, F5194, E05047]
keywords: [row count, fourteen variables, pooled bracket, zero padding]

Every permitted group has a disjoint complementary labelling in fourteen bits.
-/
theorem labels (x : I → Row) (d t c r : I → ℤ) (cfg : setup x d t c r) :
    ∃ a : I → RowCheck.Row 14, Function.Injective (addr a) := by
  apply (width I 13).mpr
  have h := cfg.1.1
  rw [card_univ] at h
  omega

/--
id: F5219
from: [I0708, I0709, F5191, F5209, F5217, E05056]
keywords: [honest normalization, prior choice, projection completeness, common witness]

The intended normalized outputs admit fixed witnesses that pass at
every evaluation point, with no challenge-dependent choice of words.
-/
theorem honest {n : ℕ} (a : I → RowCheck.Row n)
    (x h y : I → Row) (d t c r p q : I → ℤ) (cfg : setup x d t c r)
    (opt : ∀ i, cert (x i) (y i) 8192 (p i) (q i))
    (ok : ∀ i, ((d i-1)*q i<p i ∧ p i≤d i*q i) ∧ code (x i) (d i) 1=h i) :
    ∃ z u s v w g, ranges x z u d c r s v w g ∧ (∀ i, current (z i)=h i) ∧
      ∀ ρ, test F a x z d t s v w g ρ=0 := by
  obtain ⟨z,u,s,v,w,acc,e⟩ := (JointPacket.semantics _ _ _ _ _ _ _ _ _ cfg opt).mpr ok
  obtain ⟨g,b,yes⟩ := (equivalence F _ _ _ _ _ _ _ _ _ _ cfg.2.1).mp acc
  exact ⟨z,u,s,v,w,g,b,e,MirrorScore.honest a _ _ _ _ _ _ yes⟩

/--
id: F5220
from: [I0706, I0708, I0709, F5191, F5210, F5213, F5217, E05056]
keywords: [wrong direction, wrong scale, fixed witness, alphabet fraction, projection error]

Fix every attempted word, including the guard, before sampling.
A wrong scale or output with valid ranges passes the one-product
test on at most 2n divided by the nonempty alphabet size of the grid.
-/
theorem wrong [DecidableEq F] {n : ℕ} (hn : 0<n) (a : I → RowCheck.Row n)
    (ha : Function.Injective (addr a)) (x y z u : I → Row) (d t c r p q s v w : I → ℤ)
    (g : ℤ) (cfg : setup x d t c r) (opt : ∀ i, cert (x i) (y i) 8192 (p i) (q i))
    (b : ranges x z u d c r s v w g)
    (bad : ¬∀ i, ((d i-1)*q i<p i ∧ p i≤d i*q i) ∧ code (x i) (d i) 1=current (z i))
    (S : Finset F) :
    #{ρ ∈ Fintype.piFinset (fun _ : Fin n => S) | test F a x z d t s v w g ρ=0} /
      (#S^n : ℚ≥0) ≤ ((2*n : ℕ) : ℚ≥0) / #S := by
  have no : ¬data F x z d t s v w g := by
    intro e
    have ck := (equivalence F _ _ _ _ _ _ _ _ _ _ cfg.2.1).mpr ⟨g,b,e⟩
    exact bad ((JointPacket.semantics _ _ _ _ _ _ _ _ _ cfg opt).mp
      ⟨z,u,s,v,w,ck,fun _ => rfl⟩)
  have two : (2:F)≠0 := by
    simpa using ScoreCast.nz F 2 (by decide) (by decide)
  exact MirrorScore.count two hn a ha _ _ _ _ _ _ no S

end
end Akita.ScoreProjection
