import Akita.TernaryProduct

/-! I0711. Exact answer for any number of rows. -/
namespace Akita.SharpProduct
open SignedCount SignedMirror ScoreWeights ScoreLimit TernaryProduct MvPolynomial
noncomputable section
variable (I F : Type*) [Fintype I] [Field F]

def built {n : ℕ} (d : ℕ) (p : I → Word n) :=
  single (left F ∘ p) (right F ∘ p) (centre F n) d

/--
id: F5259
from: [I0710, I0711, F5250, F5258, E05052, E05067]
keywords: [central trinomial capacity, field independent construction, single product]

The same choice of ternary labels meets the degree bound over every field.
-/
theorem attain (d : ℕ) (room : 2*Fintype.card I+1≤ways d 0) :
    ∃ p : I → Word (d-1), ∀ (K : Type*) [Field K], built I K d p := by
  obtain ⟨p,inj,b⟩ := labels I d room
  exact ⟨p,fun K _ => assemble K p d inj b⟩

/--
id: F5260
from: [I0710, I0711, F5242, F5259, E05064]
keywords: [exact capacity, arbitrary variables, total degree, one product]

An arbitrary polynomial product with formal error separation exists
exactly up to the central trinomial count. The converse needs D−1
variables at most.
-/
theorem sharp (two : (2:F)≠0) (d : ℕ) :
    (∃ (n : ℕ) (a b : I → MvPolynomial (Fin n) F) (m : MvPolynomial (Fin n) F),
      single a b m d) ↔ 2*Fintype.card I+1≤ways d 0 := by
  constructor
  · rintro ⟨n,a,b,m,h⟩
    exact capacity a b m two d h
  · intro h
    obtain ⟨p,hp⟩ := attain I d h
    exact ⟨d-1,left F ∘ p,right F ∘ p,centre F (d-1),hp F⟩

/--
id: F5261
from: [I0706, I0711, F5229, F5259, E05060]
keywords: [degree eleven, ten variables, row budget, paired score test]

Up to 12826 pairs, ten variables and degree eleven suffice.
-/
theorem ten (room : Fintype.card I≤12826) :
    ∃ p : I → Word 10, ∀ (K : Type*) [Field K], built I K 11 p := by
  exact attain I 11 (by rw [levels.2]; omega)

/--
id: F5262
from: [I0706, I0710, I0711, F5243, F5261, E05064]
keywords: [sharp degree eleven, exact interval, one product per entry]

From 4477 to 12826 rows the least degree is eleven, attained by a
ternary test over ten variables.
-/
theorem interval (two : (2:F)≠0) (lo : 4477≤Fintype.card I) (hi : Fintype.card I≤12826) :
    IsLeast {d : ℕ | ∃ (n : ℕ) (a b : I → MvPolynomial (Fin n) F)
      (m : MvPolynomial (Fin n) F), single a b m d} 11 := by
  obtain ⟨p,h⟩ := ten I hi
  refine ⟨⟨10,left F ∘ p,right F ∘ p,centre F 10,h F⟩,?_⟩
  rintro d ⟨n,a,b,m,ok⟩
  exact eleven a b m two d ok lo

end
end Akita.SharpProduct
