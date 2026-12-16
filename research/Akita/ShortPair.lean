import Akita.MeanPatterns
import Akita.GuardedPair

/-! I0496. A complete 24-bit pair with a sparse escape path. -/
namespace Akita.ShortPair
open Finset SparseMean
noncomputable section
def rem24 (r : ℤ) := 0 ≤ r ∧ r < 16777216
def ordinary (r t : ℤ) :=
  ∃ x y z : ℤ, word x ∧ word y ∧ word z ∧ r=x+255*y ∧ t=y+255*z

/--
id: F3365
from: [I0496, F1749, F3284, E03527]
keywords: [interval test, shared middle digit, stride 255, congruence]

The exact feasibility test for a particular orientation.
-/
theorem feasible (r t : ℤ) :
    ordinary r t ↔ ∃ y : ℤ, word y ∧ r-65535 ≤ 255*y ∧ 255*y ≤ r ∧
      t-255*65535 ≤ y ∧ y ≤ t ∧ (t-y)%255=0 := by
  unfold ordinary word B
  constructor
  · rintro ⟨x,y,z,hx,hy,hz,rfl,rfl⟩
    exact ⟨y,by omega⟩
  · rintro ⟨y,h⟩
    exact ⟨r-255*y,y,(t-y)/255,by omega⟩

/--
id: F3366
from: [I0496, F3282, F3365, E03525, E03526]
keywords: [fallback, canonical interval, ordered pair, virtual digit]

The second public byte has only 255 legitimate values.
-/
theorem escape (r t : ℤ) :
    rem24 r ∧ rem24 t ↔ ordinary r t ∨
      ∃ x z a c e : ℤ, word x ∧ word z ∧ 0 ≤ a ∧ a < 256 ∧
        0 ≤ c ∧ c < 255 ∧ (e=0 ∨ e=1) ∧ r=x+65536*a ∧ t=c+255*z+65536*e := by
  unfold rem24 ordinary word B
  constructor
  · intro h
    right
    by_cases a : t < 255*65536
    · exact ⟨r%65536,t/255,r/65536,t%255,0,by omega⟩
    · exact ⟨r%65536,(t-65536)/255,r/65536,(t-65536)%255,1,by omega⟩
  · rintro (⟨x,y,z,h⟩|⟨x,z,a,c,e,h⟩) <;> omega

abbrev Triple := ℕ × ℕ × ℕ
def cube : Finset Triple := range 65536 ×ˢ (range 65536 ×ˢ range 65536)
def copies : Finset Triple := range 511 ×ˢ (Ico 255 65536 ×ˢ range 65535)
def decode (w : Triple) := (w.1+255*w.2.1,w.2.1+255*w.2.2)
def target := range 16777216 ×ˢ range 16777216

/--
id: F3367
from: [I0496, F3017, F3284, E03528]
keywords: [collision kernel, residue pair, redundant triples, carry]

The triples with a second encoding of higher first digit are
exactly a rectangular box.
-/
theorem partner (w : Triple) :
    w ∈ copies ↔ w ∈ cube ∧ ∃ v ∈ cube, decode v=decode w ∧ w.1 < v.1 := by
  rcases w with ⟨x,y,z⟩
  simp only [copies,cube,mem_product,mem_range,mem_Ico]
  constructor
  · intro h
    refine ⟨by omega,(x+65025,y-255,z+1),?_,?_⟩
    · dsimp; omega
    · simp only [decode,Prod.mk.injEq]
      omega
  · rintro ⟨h,⟨i,j,k⟩,a,r,e⟩
    simp only [decode,Prod.mk.injEq] at r
    dsimp at a e
    omega

attribute [local irreducible] cube copies target

set_option maxHeartbeats 1200000 in
/--
id: F3368
from: [I0496, F3017, F3367, E03528]
keywords: [uniform residues, exact image size, uncovered pairs, finite counting]

The equal nominal capacities do not imply that the ordinary decoder
covers the full square. Count the holes without expanding the cube.
-/
theorem holes : (target \ cube.image decode).card = 2186155261185 := by
  have sub : copies ⊆ cube := by
    intro w hw
    exact ((partner w).mp hw).1
  have inside : cube.image decode ⊆ target := by
    intro p hp
    obtain ⟨⟨x,y,z⟩,a,rfl⟩ := mem_image.mp hp
    simp only [cube,mem_product,mem_range] at a
    simp only [target,decode,mem_product,mem_range]
    omega
  have hit : cube.image decode = (cube \ copies).image decode := by
    refine le_antisymm ?_ (image_mono decode sdiff_subset)
    intro p hp
    obtain ⟨⟨x,y,z⟩,a,rfl⟩ := mem_image.mp hp
    by_cases b : (x,y,z) ∈ copies
    · refine mem_image.mpr ⟨(x+65025,y-255,z+1),?_,?_⟩
      · simp only [copies,cube,mem_sdiff,mem_product,mem_Ico,mem_range] at b ⊢
        omega
      · simp only [copies,mem_product,mem_Ico,mem_range] at b
        simp only [decode,Prod.mk.injEq]
        omega
    · exact mem_image.mpr ⟨_,mem_sdiff.mpr ⟨a,b⟩,rfl⟩
  have inj : Set.InjOn decode ↑(cube \ copies) := by
    rintro ⟨x,y,z⟩ a ⟨i,j,k⟩ b eq
    have a' := mem_sdiff.mp (show (x,y,z) ∈ cube \ copies from a)
    have b' := mem_sdiff.mp (show (i,j,k) ∈ cube \ copies from b)
    have pos : ¬ x < i := fun h => a'.2 ((partner (x,y,z)).mpr ⟨a'.1,(i,j,k),b'.1,eq.symm,h⟩)
    have neg : ¬ i < x := fun h => b'.2 ((partner (i,j,k)).mpr ⟨b'.1,(x,y,z),a'.1,eq,h⟩)
    simp only [decode,Prod.mk.injEq] at eq ⊢
    omega
  rw [card_sdiff_of_subset inside,hit,card_image_of_injOn inj,card_sdiff_of_subset sub]
  simp only [target,cube,copies,card_product,card_range,Nat.card_Ico]

/--
id: F3369
from: [I0496, F2282, F3282, E03528]
keywords: [field tag, unscaled residual, orientation, typed dictionary]

A deterministic nonbase tag separates two prime-field alphabets.
-/
theorem separate {K L : Type*} [Field K] [Field L] (f : K →+* L)
    (tag : L) (outside : ∀ x, f x ≠ tag) (x y : K) (i j : Bool)
    (eq : f x+(if i then tag else 0)=f y+(if j then tag else 0)) :
    i=j ∧ x=y := by
  cases i <;> cases j <;> simp at eq ⊢
  · exact f.injective eq
  · exact (outside (x-y) (by rw [map_sub,eq]; ring)).elim
  · exact (outside (y-x) (by rw [map_sub,←eq]; ring)).elim
  · exact f.injective eq

end
end Akita.ShortPair
