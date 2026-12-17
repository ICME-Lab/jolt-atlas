import Akita.CoarseWinner
import Akita.GridPrefix
import Akita.MomentTail
import Akita.PolicyPrefix

/-! I0563. One calibrated integer query controls disjoint arithmetic
and comparison blocks in a full ordered vocabulary claim. -/
namespace Akita.VocabularyBlocks
open Finset HeadCover FoldedCover

/--
id: F3802
from: [I0563, F0544, E03954]
keywords: [tied output, gain scaling, signed query, Q10]

The final registered gain and direction yield a uniform Euclidean bound.
-/
theorem gained (g h : Row) (hg : ∀ i, |g i| ≤ 15680) (hh : HeadCover.sq h ≤ 32786^2) :
    HeadCover.sq (fun i => g i*h i) ≤ (2^29)^2 := by
  calc
    _ ≤ ∑ i, 15680^2 * (h i)^2 := by
      apply sum_le_sum
      intro i _
      rw [mul_pow]
      have b := pow_le_pow_left₀ (abs_nonneg _) (hg i) 2
      rw [sq_abs] at b
      exact mul_le_mul_of_nonneg_right b (sq_nonneg _)
    _ = 15680^2*HeadCover.sq h := by rw [← mul_sum]; rfl
    _ ≤ _ := (mul_le_mul_of_nonneg_left hh (sq_nonneg 15680)).trans (by decide)

/--
id: F3803
from: [I0563, F0058, F1354, F3302, F3766, E03954]
keywords: [integer lift, auxiliary query, coarse projection, residual norm]

The auxiliary square sum is lifted first. After that the actual residual
fits below half the field even at scale 2²¹.
-/
theorem residual (y q : Row) (s t a : ℤ) (hy : HeadCover.sq y ≤ (2^29)^2)
    (small : ∀ i, |q i| ≤ 1024) (hs : 0 < s ∧ s ≤ 2^21)
    (ta : 0 ≤ t ∧ t ≤ 1024^2) (aa : 0 ≤ a ∧ a ≤ 2^60)
    (eq : (t : ZMod P) = (HeadCover.sq q : ZMod P))
    (ea : (a : ZMod P) = (HeadCover.sq (diff 1 s y q) : ZMod P)) :
    a = HeadCover.sq (diff 1 s y q) := by
  have b : ∀ i, |q i| ≤ 2^23 := fun i => (small i).trans (by decide)
  have te : t = HeadCover.sq q := by
    have e : HeadCover.sq q = dot q q := by simp only [HeadCover.sq,dot,pow_two]
    rw [e] at eq ⊢
    exact liftDot q q b b t (by rw [abs_le]; omega) eq
  let z : Row := fun i => -(s*q i)
  have zz : HeadCover.sq z ≤ (2^31)^2 := by
    have e : HeadCover.sq z=s^2*HeadCover.sq q := by simp [HeadCover.sq,z,mul_pow,mul_sum]
    rw [e,← te]
    have u := pow_le_pow_left₀ hs.1.le hs.2 2
    exact (mul_le_mul u ta.2 ta.1 (sq_nonneg _)).trans (by decide)
  have idn : diff 1 s y q = fun i => y i+z i := by
    funext i
    simp [diff,z,sub_eq_add_neg]
  have h : HeadCover.sq (diff 1 s y q) ≤ (2^29+2^31)^2 := by
    rw [idn]
    exact GridPrefix.combine y z _ _ (by decide) (by decide) hy zz
  have nn : 0 ≤ HeadCover.sq (diff 1 s y q) := sum_nonneg fun _ _ => sq_nonneg _
  exact Parity.no_wrap (M:=(2^29+2^31)^2) (by rw [abs_le]; omega)
    (by rw [abs_le]; omega) (by decide) ea

/--
id: F3804
from: [I0563, F0544, F3301]
keywords: [small query, vocabulary matrix, dot product, score lift]

A radius of 2048 covers the registered embedding rows in this control.
-/
theorem product (w q : Row) (hw : HeadCover.sq w ≤ 2048^2) (hq : HeadCover.sq q ≤ 1024^2) :
    |dot w q| ≤ 2^21 := by
  have h : dot w q^2 ≤ HeadCover.sq w*HeadCover.sq q := sum_mul_sq_le_sq_mul_sq univ w q
  have nn : 0 ≤ HeadCover.sq q := sum_nonneg fun _ _ => sq_nonneg _
  have b := h.trans (mul_le_mul hw hq nn (sq_nonneg _))
  rw [abs_le]
  constructor <;> nlinarith only [b]

variable {I : Type*}

/--
id: F3805
from: [I0563, F1881, F1882, F1885, F3804]
keywords: [triangular number, adaptive block, exact lifting, weighted scores]

The modular moment test implies every ordinary coarse upper bound.
One 32-bit slack suffices in any successful block.
-/
theorem block (set : Finset I) (w : I → Row) (q : Row) (L : I → ℤ) (c a : ℤ)
    (size : set.card ≤ 128) (hc : 0 ≤ c ∧ c ≤ 65535)
    (hw : ∀ i ∈ set, HeadCover.sq (w i) ≤ 2048^2) (hq : HeadCover.sq q ≤ 1024^2)
    (hl : ∀ i ∈ set, |L i| ≤ 2^23)
    (ha : 0 ≤ a ∧ a < 2^32)
    (test : (∑ i ∈ set, (MomentTail.tri (L i - dot (w i) q - c):ZMod P)) + a =
      (MomentTail.tri (-1-c):ZMod P)-1) :
    ∀ i ∈ set, dot (w i) q ≤ L i := by
  have b (i : I) (hi : i ∈ set) : |L i - dot (w i) q - c| ≤ 2^24 := by
    have x := abs_le.mp (hl i hi)
    have y := abs_le.mp (product _ _ (hw i hi) hq)
    rw [abs_le]
    omega
  have u := MomentTail.envelope (r:=65536) (x:= -1-c) (by rw [abs_le]; omega)
  have cap : (set.card:ℤ)*MomentTail.tri (-(2^24)) + 2^32-1 < P := by
    have z : (set.card : ℤ) ≤ 128 := by exact_mod_cast size
    have t := mul_le_mul_of_nonneg_right z (MomentTail.pos (-(2^24)))
    exact lt_of_le_of_lt (sub_le_sub (add_le_add_left t (2^32)) le_rfl) (by decide)
  have a' := MomentTail.lift set (fun i => L i - dot (w i) q) c (2^24) (2^32) a hc.1
    b ha (u.trans_lt (by decide)) cap test
  exact fun i hi => sub_nonneg.mp (a' i hi)

/--
id: F3806
from: [I0563, F1881, F1882, F3805, E03960]
keywords: [dyadic partition, nonnegative moment, honest slack, refinement]

At a common center every subset of a successful node has a nonnegative
slack representable in two words, even when the parent barely passed.
-/
theorem descendant (s t : Finset I) (d : I → ℤ) (c : ℤ)
    (hc : 0 ≤ c ∧ c ≤ 65535) (sub : t ⊆ s)
    (ok : 0 < MomentTail.margin s d c) :
    0 ≤ MomentTail.margin t d c - 1 ∧ MomentTail.margin t d c - 1 < 2^32 := by
  have b := sum_le_sum_of_subset_of_nonneg sub
    (f:=fun i => MomentTail.tri (d i-c)) (fun i _ _ => MomentTail.pos _)
  have n : 0 ≤ ∑ i ∈ t, MomentTail.tri (d i-c) := sum_nonneg fun _ _ => MomentTail.pos _
  have u := MomentTail.envelope (r:=65536) (x:= -1-c) (by rw [abs_le]; omega)
  have v : MomentTail.tri (-65536) < 2^32 := by decide
  dsimp only at b
  unfold MomentTail.margin at *
  omega

variable [LinearOrder I]
def cap (u z : ℤ) (w i : I) := (min u (z - if i < w then 1 else 0)+1)*1048576-1-1048576/2

/--
id: F3807
from: [I0563, F3301, F3304, F3779, F3805]
keywords: [ordered list, sampled output, coarse input, sparse read, membership]

Use a mixture of three implications on all outsiders. A proved ordinary
bound, a signed displacement with exact negative rescue, or a direct read.
-/
theorem read (w : I → Row) (y q : Row) (R L : I → ℤ) (s e u : ℤ)
    (f : ℕ → I) (m : ℕ) (z : I → ℤ) (hm : 0 < m)
    (hs : 0 < s) (he : 0 ≤ e) (err : HeadCover.sq (diff 1 s y q) ≤ (s*e)^2)
    (words : ∀ i, 0 ≤ R i ∧ HeadCover.sq (w i) ≤ R i^2)
    (bind : ∀ i, z i = PolicyPrefix.round 1048576 (dot (w i) y))
    (inside : ∀ a b, a < b → b < m → TopSet.precedes z (f a) (f b))
    (sites : ∀ i, (∀ j < m, f j ≠ i) →
      let T := cap u (z (f (m-1))) (f (m-1)) i
      L i ≤ T/s - R i*e ∧
      (dot (w i) q ≤ L i ∨
        (∃ r a, L i - dot (w i) q = r + a ∧ 0 ≤ r ∧ (a < 0 → dot (w i) y ≤ T)) ∨
        dot (w i) y ≤ T)) :
    PolicyPrefix.ordered z f m ∧ ∀ i, (∀ j < m, f j ≠ i) → z i ≤ u := by
  apply PolicyPrefix.leaders (fun i => dot (w i) y) f m 1048576 u (by decide) hm z bind inside
  intro i hi
  change dot (w i) y ≤ cap u (z (f (m-1))) (f (m-1)) i
  obtain ⟨hl,h⟩ := sites i hi
  obtain ⟨hr,hw⟩ := words i
  rcases h with g | ⟨r,a,eq,lo,direct⟩ | exactRead
  · exact CoarseWinner.coarse _ _ _ _ _ _ _ hs hr he hw err (g.trans hl)
  · exact CoarseWinner.edge _ _ _ _ _ _ _ _ _ _ hs hr he hw err eq lo hl direct
  · exact exactRead

end Akita.VocabularyBlocks
