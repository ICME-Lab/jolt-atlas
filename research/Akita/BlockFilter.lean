import Akita.OrderedFilter
import Akita.Reciprocals

/-! I0504. A single challenge alphabet and disjoint output lanes. -/
namespace Akita.BlockFilter
open Finset ShortRectangle
noncomputable section
variable {I J U A F : Type} [Fintype I] {p : ℕ}

def block (R : I → J → ZMod p) (C : I → A → U → ℤ) (f : I → A) (u : U) (j : J) :=
  ∑ i, (C i (f i) u : ZMod p) * R i j

def fits (R : I → J → ZMod p) (C : I → A → U → ℤ) (K : ℤ) (f : I → A) :=
  ∃ y : U → J → ℤ, (∀ u j, |y u j| ≤ K) ∧ ∀ u j, (y u j : ZMod p) = block R C f u j

def distinct (C : I → A → U → ℤ) :=
  ∀ i a b, a ≠ b → ∃ u, |C i a u - C i b u| = 1

/--
id: F3404
from: [I0504, F3334, F3403, E03561]
keywords: [row difference, disjoint lanes, cancellation, field matrix]

Holding every other row word fixed isolates one scalar per lane.
-/
theorem isolate (R : I → J → ZMod p) (C : I → A → U → ℤ) (f g : I → A)
    (i : I) (rest : ∀ k, k ≠ i → f k = g k) (u : U) (j : J) :
    block R C f u j - block R C g u j =
      ((C i (f i) u - C i (g i) u : ℤ) : ZMod p) * R i j := by
  unfold block
  rw [← sum_sub_distrib, sum_eq_single_of_mem i (mem_univ _), Int.cast_sub, sub_mul]
  intro k _ hk
  rw [rest k hk, sub_self]

/--
id: F3405
from: [I0504, F3335, F3404, E03561]
keywords: [signed representative, adaptive response, loose bound, binary support]

Two passing replies suffice even for an arbitrary field input.
-/
theorem recover (R : I → J → ZMod p) (C : I → A → U → ℤ) (K : ℤ) (dc : distinct C)
    (f g : I → A) (i : I) (rest : ∀ k, k ≠ i → f k = g k) (ne : f i ≠ g i)
    (a : fits R C K f) (b : fits R C K g) (j : J) : near (2*K) (R i j) := by
  obtain ⟨u, hu⟩ := dc i _ _ ne
  obtain ⟨x, hx, ex⟩ := a
  obtain ⟨y, hy, ey⟩ := b
  let d := C i (f i) u - C i (g i) u
  have sq : d*d=1 := by
    change |d|=1 at hu
    rw [← sq, ← sq_abs, hu, one_pow]
  refine ⟨d*(x u j-y u j),?_,?_⟩
  · rw [abs_mul,show |d|=1 from hu,one_mul]
    have q := abs_le.mp (hx u j)
    have r := abs_le.mp (hy u j)
    rw [abs_le]
    omega
  have e0 : ((x u j-y u j : ℤ) : ZMod p) = (d : ZMod p) * R i j := by
    rw [Int.cast_sub,ex,ey,isolate R C f g i rest]
  rw [Int.cast_mul,e0]
  rw [← mul_assoc,← Int.cast_mul,sq,Int.cast_one,one_mul]



/--
id: F3406
from: [I0504, F3160, F3405, E03561, E03564]
keywords: [erasure counting, single alphabet, adaptive support, injectivity]

An arbitrary passing set with a bad entry loses a whole row symbol.
-/
theorem count [Fintype A] [DecidableEq I] (R : I → J → ZMod p) (C : I → A → U → ℤ) (K : ℤ) (dc : distinct C)
    (i : I) (j : J) (bad : ¬near (2*K) (R i j))
    (s : Finset (I → A)) (yes : ∀ f ∈ s, fits R C K f) :
    s.card * Fintype.card A ≤ Fintype.card (I → A) := by
  classical
  let enc : ↥s × A → I → A := fun z => Function.update z.1.val i z.2
  have inj : Function.Injective enc := by
    rintro ⟨⟨f,hf⟩,x⟩ ⟨⟨g,hg⟩,y⟩ eq
    dsimp only [enc] at eq
    have xy : x=y := by simpa using congrFun eq i
    have rest (k : I) (hk : k ≠ i) : f k=g k := by simpa [hk] using congrFun eq k
    have fg : f=g := by
      funext k
      by_cases h : k=i
      · subst k
        by_contra ne
        exact bad (recover R C K dc f g i rest ne (yes f hf) (yes g hg) j)
      exact rest k h
    subst g y
    rfl
  simpa only [Fintype.card_prod,Fintype.card_coe] using Fintype.card_le_of_injective enc inj

variable [Field F] [Fintype J] [Fintype U]

def read (φ : ZMod p →+* F) (R : I → J → ZMod p) (C : I → A → U → ℤ)
    (f : I → A) (v : J → F) (w : U → F) :=
  ∑ i, (∑ u, w u * φ (C i (f i) u)) * ∑ j, v j * φ (R i j)

/--
id: F3407
from: [I0504, F0431, F3168, E03562, E03563]
keywords: [rank-one test, transposed challenge, source read, lookup bucket]

One public row direction and one independent lane direction suffice.
-/
theorem transpose (φ : ZMod p →+* F) (R : I → J → ZMod p) (C : I → A → U → ℤ)
    (f : I → A) (v : J → F) (w : U → F) :
    (∑ u, w u * ∑ j, v j * φ (block R C f u j)) = read φ R C f v w := by
  calc
    _ = ∑ u, ∑ i, (w u * φ (C i (f i) u)) * ∑ j, v j * φ (R i j) := by
      unfold block
      simp only [map_sum, map_mul, mul_sum]
      apply sum_congr rfl
      intro u _
      rw [sum_comm]
      apply sum_congr rfl
      intro i _
      apply sum_congr rfl
      intro j _
      ring
    _ = _ := by
      rw [sum_comm]
      simp only [read,sum_mul]

variable [Fintype A] [DecidableEq I] [Fintype F] [DecidableEq F] [DecidableEq U] [DecidableEq J] [DecidableEq A]

/--
id: F3408
from: [I0504, F0534, F0946, F2662, F3406, F3407, E03563, E03564]
keywords: [conditional error, Freivalds, field extension, decommitment, adaptive response]

The whole short response can depend on all support words. Fix it before
drawing the two dense vectors. The ideal error is at most 1/M + 2/Q.
-/
theorem risk (φ : ZMod p →+* F) (inj : Function.Injective φ)
    (R : I → J → ZMod p) (C : I → A → U → ℤ) (K : ℤ) (dc : distinct C)
    (i : I) (j : J) (bad : ¬near (2*K) (R i j))
    (ans : (I → A) → U → J → ℤ) (short : ∀ f u t, |ans f u t| ≤ K)
    (s : Finset ((I → A) × ((J → F) × (U → F))))
    (ok : ∀ z ∈ s, (∑ u, z.2.2 u * ∑ t, z.2.1 t * φ (ans z.1 u t)) =
      read φ R C z.1 z.2.1 z.2.2) :
    Suffix.bound (Fintype.card A * Fintype.card F) (Fintype.card F + 2*Fintype.card A) s := by
  classical
  let B := univ.filter (fits R C K)
  apply Suffix.join s B
  · have h := count R C K dc i j bad B (fun _ hf => (mem_filter.mp hf).2)
    unfold Suffix.bound
    rw [← mul_assoc, mul_comm (Fintype.card F)]
    exact Nat.mul_le_mul_right _ h
  intro f hf
  let D := fun u t => φ (ans f u t) - φ (block R C f u t)
  have ne : ∃ u t, D u t ≠ 0 := by
    by_contra! e
    apply hf
    exact mem_filter.mpr ⟨mem_univ _,ans f,short f,
      fun u t => inj (sub_eq_zero.mp (e u t))⟩
  obtain ⟨u,t,h⟩ := ne
  have later : Suffix.bound (Suffix.Q F) 2 (Suffix.sectionAt s f) := by
    apply Reciprocals.rankOne 0 D u t h
    intro w hw
    have eq := ok (f,w) (mem_filter.mp hw).2
    rw [← transpose] at eq
    simp only [D,mul_sub,sum_sub_distrib,zero_add]
    exact sub_eq_zero.mpr eq
  unfold Suffix.bound at later ⊢
  unfold Suffix.Q at later
  calc
    _ = (Suffix.sectionAt s f).card * Fintype.card F * Fintype.card A := by ring
    _ ≤ _ := Nat.mul_le_mul_right _ later
    _ = _ := by ring

/--
id: F3409
from: [I0504, E03562, E03563]
keywords: [subset sum, binary digits, histogram folding, vector addition]

A single pairing of buckets removes the bit just read for all remaining slots.
-/
theorem foldBit {B : Type} [Fintype B] (x : B × Bool → ℤ) (g : B → ℤ) :
    (∑ v : B × Bool, (if v.2 then x v else 0)) = (∑ i, x (i,true)) ∧
    (∑ v : B × Bool, g v.1 * x v) = (∑ i, g i * (x (i,true) + x (i,false))) := by
  simp [Fintype.sum_prod_type,mul_add]

end
end Akita.BlockFilter
