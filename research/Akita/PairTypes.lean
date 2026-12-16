import Akita.ShortPair

/-! I0497. Exact interval cover with one shape shared across a block. -/
namespace Akita.PairTypes
open Finset RoundTie SparseMean ShortPair
noncomputable section
abbrev top : ℤ := 16777215
abbrev last : ℤ := 65535

def codes (r t : ℤ) : Prop :=
  ∃ x y z a c : ℤ, word x ∧ word y ∧ word z ∧ (a=0 ∨ a=255) ∧
    0 ≤ c ∧ c ≤ 255 ∧ r=x+255*y+a ∧ (t=y+255*z+c ∨ t=last-y+255*z+c)

/--
id: F3370
from: [I0497, F3365, F3366, F3368, E03530]
keywords: [24-bit rounding, endpoint distance, shared digit, interval cover]

Two ordered distances to the nearer endpoints have a direct code.
-/
theorem distances (u v : ℤ) (hu : 0 ≤ u) (h : u ≤ v) (hv : v < 2^23) :
    codes u v := by
  unfold codes word B
  refine ⟨u%255,u/255,(v-u/255)/255,0,(v-u/255)%255,?_⟩
  omega

/--
id: F3371
from: [I0497, F3370, E03530]
keywords: [reflect digit, complementary endpoint, signed orientation]

A reflection can be applied to either coordinate independently.
-/
theorem mirrors (u v : ℤ) (h : codes u v) :
    codes (top-u) v ∧ codes u (top-v) := by
  unfold codes word B top last at *
  obtain ⟨x,y,z,a,c,h⟩ := h
  exact ⟨⟨65535-x,65535-y,z,255-a,c,by omega⟩,
    ⟨x,y,65535-z,a,255-c,by omega⟩⟩

def near (u : ℤ) := min u (top-u)

/--
id: F3372
from: [I0497, F3370, F3371, E03530]
keywords: [residue pair, sorted distances, first orientation, coverage]

Take the coordinate closer to either end first.
-/
theorem sorted (r t : ℤ) (hr : rem24 r) (ht : rem24 t) (le : near r ≤ near t) :
    codes r t := by
  unfold rem24 at hr ht
  have d := distances _ _ (show 0 ≤ near r by unfold near top; omega) le
    (show near t < 2^23 by unfold near top; omega)
  have p : codes r (near t) := by
    by_cases e : r ≤ top-r
    · rwa [show near r=r from min_eq_left e] at d
    · have k : near r=top-r := min_eq_right (by omega)
      simpa [k] using (mirrors _ _ d).1
  by_cases e : t ≤ top-t
  · rwa [show near t=t from min_eq_left e] at p
  · have k : near t=top-t := min_eq_right (by omega)
    simpa [k] using (mirrors _ _ p).2

/--
id: F3373
from: [I0497, F3017, F3368, F3372, E03530]
keywords: [binary type, exact image, 24-bit residual, three range words]

The union over 2·2·2·256 types has exactly the intended image.
-/
theorem image (r t : ℤ) :
    rem24 r ∧ rem24 t ↔ codes r t ∨ codes t r := by
  constructor
  · rintro ⟨a,b⟩
    rcases le_total (near r) (near t) with h|h
    · exact Or.inl (sorted r t a b h)
    · exact Or.inr (sorted t r b a h)
  · unfold rem24 codes word B last
    rintro (⟨x,y,z,a,c,h⟩|⟨x,y,z,a,c,h⟩) <;> omega

/--
id: F3374
from: [I0497, F0058, F0344, F3345, F3350, F3373, E03531]
keywords: [normalization, pair lift, virtual word, sparse selector, exact rounding]

Only the final equality is lifted. A field inverse of 255
can therefore be used for the virtual last range word.
-/
theorem checked (r t x y z a c : ℤ) (hr : |r| ≤ 2^54) (ht : |t| ≤ 2^54)
    (hx : word x) (hy : word y) (hz : word z)
    (ha : a=0 ∨ a=255) (hc : 0 ≤ c ∧ c ≤ 255)
    (p : (r : ZMod P)=((x+255*y+a:ℤ) : ZMod P))
    (q : (t : ZMod P)=((y+255*z+c:ℤ) : ZMod P) ∨
         (t : ZMod P)=((last-y+255*z+c:ℤ) : ZMod P)) :
    rem24 r ∧ rem24 t := by
  apply (image r t).mpr
  refine Or.inl ⟨x,y,z,a,c,hx,hy,hz,ha,hc.1,hc.2,?_,?_⟩
  · apply Parity.no_wrap hr _ (by decide) p
    unfold word B at hx hy
    rw [abs_le]
    omega
  · unfold word B at hy hz
    unfold last at *
    rcases q with h|h
    · left
      apply Parity.no_wrap ht _ (by decide) h
      rw [abs_le]
      omega
    · right
      apply Parity.no_wrap ht _ (by decide) h
      rw [abs_le]
      omega

/--
id: F3375
from: [I0497, F1748, F1967, F3364, E03531]
keywords: [block type, private orientation, weighted lookup, transpose, range terminal]

Contract a block before reading any of its four public label functions.
Both weight vectors may be arbitrary and need not have equal sums.
-/
theorem projection {R I : Type*} [CommRing R] [Fintype I]
    (p q r t y : I → R) (o s a c : R) :
    (∑ i, (p i*(r i+o*(t i-r i)-255*y i-255*a) +
           q i*(t i+o*(r i-t i)-y i-s*(65535-2*y i)-c))) =
      (∑ i, (p i*(r i-255*y i)+q i*(t i-y i))) +
      o*(∑ i, (p i-q i)*(t i-r i)) +
      s*(∑ i, q i*(2*y i-65535)) -
      255*a*(∑ i, p i) - c*(∑ i, q i) := by
  simp only [mul_sum,← sum_add_distrib,← sum_sub_distrib]
  exact sum_congr rfl fun _ _ => by ring

end
end Akita.PairTypes
