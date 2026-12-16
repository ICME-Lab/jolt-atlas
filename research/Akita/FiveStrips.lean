import Akita.ShortPair
import Akita.FeedbackCover

/-! I0538. Four boundary strips for an asymmetric remainder pair. -/
namespace Akita.FiveStrips
open Finset SharedDivisor IntervalStride
noncomputable section

def core (B A n r s : ℤ) : Prop :=
  ∃ y z, low B y ∧ low B (r-A*y) ∧ low B z ∧ s=y+n*z

/--
id: F3612
from: [I0538, F1737, F3365, E03772, E03775]
keywords: [interior interval, congruent digit, two remainders, rectangular range]

In the interior one interval contains a representative of every
needed residue. A and n need not be powers of two.
-/
theorem interior (B A n r s : ℤ) (ha : 0 < A) (hn : 0 < n) (h : A*n ≤ B)
    (hr : B ≤ r ∧ r < A*B) (hs : B ≤ s ∧ s < n*B) : core B A n r s := by
  let q := r/A
  let d := (q-s)%n
  let y := q-d
  have q₀ : n ≤ q := (Int.le_ediv_iff_mul_le ha).mpr (by linarith)
  have q₁ : q < B := (Int.ediv_lt_iff_lt_mul ha).mpr (by linarith)
  have hd : 0 ≤ d ∧ d < n := ⟨Int.emod_nonneg _ hn.ne',Int.emod_lt_of_pos _ hn⟩
  have hy : low B y := by unfold low y; omega
  have hx : low B (r-A*y) := by
    have ha₀ : A*q ≤ r := by unfold q; linarith [Int.mul_ediv_add_emod r A, Int.emod_nonneg r ha.ne']
    have ha₁ : r < A*(q+1) := by
      unfold q
      linarith [Int.mul_ediv_add_emod r A, Int.emod_lt_of_pos r ha]
    unfold y low
    constructor <;> nlinarith [mul_nonneg ha.le hd.1,
      mul_le_mul_of_nonneg_left (show d+1 ≤ n by omega) ha.le]
  have eq : s=y+n*(-((q-s)/n)) := by
    unfold y d
    linarith [Int.mul_ediv_add_emod (q-s) n]
  refine ⟨y,_,hy,hx,?_,eq⟩
  unfold low at hy ⊢
  exact ⟨nonneg_of_mul_nonneg_right (by omega) hn,lt_of_mul_lt_mul_left (by omega) hn.le⟩

def strips (B A n r s : ℤ) : Prop :=
  core B A n r s ∨
  low B r ∧ enc B (B-1) n s ∨
  low B (r-A*B) ∧ enc B (B-1) n (s-n) ∨
  enc B (B-1) A (r-A) ∧ low B s ∨
  enc B (B-1) A r ∧ low B (s-n*B)

/--
id: F3613
from: [I0538, F1749, F3366, F3374, F3612, E03775]
keywords: [cyclic corner, exact cover, asymmetric rectangle, five types, virtual digit]

Every strip loses at most one short end, always covered by the
next strip. Every admissible triple gives a canonical pair.
-/
theorem cover (B A n r s : ℤ) (ha : 0 < A) (hn : 0 < n) (h : A*n ≤ B) :
    strips B A n r s ↔ low ((A+1)*B) r ∧ low ((n+1)*B) s := by
  have a : A ≤ B := by nlinarith
  have c : n ≤ B := by nlinarith
  have ab : B ≤ A*B := by nlinarith
  have nb : B ≤ n*B := by nlinarith
  have ae (x : ℤ) := IntervalStride.image B (B-1) A x (by omega) ⟨ha,a⟩
  have ne (x : ℤ) := IntervalStride.image B (B-1) n x (by omega) ⟨hn,c⟩
  simp only [strips,ae,ne,low,add_mul,one_mul,mul_sub,mul_one]
  constructor
  · rintro (⟨y,z,hy,hx,hz,rfl⟩|l|r|b|t)
    · unfold low at *
      have := mul_nonneg ha.le hy.1
      have := mul_nonneg hn.le hz.1
      have := mul_lt_mul_of_pos_left hy.2 ha
      have := mul_lt_mul_of_pos_left hz.2 hn
      omega
    all_goals omega
  · intro ok
    by_cases i : (B ≤ r ∧ r < A*B) ∧ B ≤ s ∧ s < n*B
    · exact Or.inl (interior B A n r s ha hn h i.1 i.2)
    right
    omega

/--
id: F3614
from: [I0538, F3039, F3608, F3609, F3613, E03775]
keywords: [Gated DeltaNet, exact divisors, variable gate, nearest rounding, feedback]

The five types jointly test the original independent 25+23 decisions,
including the simultaneous post-write contribution.
-/
theorem feedback (g m l e U Y : ℤ) (p : 1 ≤ g ∧ g ≤ 256) :
    strips 65536 (2*g-1) 127 (m+65536*g-131072*g*U) (l+e*U+4194304-8388608*Y) ↔
      RadiusCrossing.rn m (131072*g) = U ∧ RadiusCrossing.rn (l+e*U) 8388608 = Y := by
  rw [cover _ _ _ _ _ (by omega) (by decide) (by omega),
      ← FeedbackCover.nearestPair g m l e U Y p,FeedbackCover.rectangle _ _ _ p]
  ring_nf

/--
id: F3615
from: [I0538, F3283, F3369, F3375, F3613, E03775, E03776]
keywords: [scaled range class, shared projection, middle digit, variable stride, raw coefficient]

With disjoint strip bits L,H,D,T for left, right, bottom and top,
the second low is nz on vertical and interior sites, z elsewhere.
-/
theorem terminal {K : Type*} [CommRing K] (p q r s A n B y L H D T : K) :
    p*(r-(1-L-H)*A*y-H*A*B-D*A)+q*(s-(1-D-T)*y-H*n-T*n*B) =
      p*r+q*s-(p*(1-L-H)*A+q*(1-D-T))*y-p*A*(H*B+D)-q*n*(H+T*B) := by ring

abbrev Triple := ℕ × ℕ × ℕ
def cube (B : ℕ) : Finset Triple := range B ×ˢ (range B ×ˢ range B)
def copies (B A n : ℕ) : Finset Triple :=
  range (B-A*n) ×ˢ (Ico n B ×ˢ range (B-1))
def decode (A n : ℕ) (w : Triple) := (w.1+A*w.2.1,w.2.1+n*w.2.2)

/--
id: F3616
from: [I0538, F3367, E03774, E03775]
keywords: [lattice shift, redundant triples, collision chain, arbitrary stride]

A triple has a partner higher in z exactly when a single step
of the collision shift stays in the cube.
-/
theorem partner (B A n : ℕ) (w : Triple) :
    w ∈ copies B A n ↔ w ∈ cube B ∧
    ∃ v ∈ cube B, decode A n v=decode A n w ∧ w.2.2 < v.2.2 := by
  rcases w with ⟨x,y,z⟩
  simp only [copies,cube,mem_product,mem_range,mem_Ico]
  constructor
  · intro h
    refine ⟨by omega,(x+A*n,y-n,z+1),?_,?_⟩
    · dsimp; omega
    · simp only [decode,Prod.mk.injEq,Nat.mul_sub,Nat.mul_add,mul_one]
      have := Nat.mul_le_mul_left A (show n ≤ y by omega)
      omega
  · rintro ⟨h,⟨i,j,k⟩,a,r,e⟩
    simp only [decode,Prod.mk.injEq] at r
    dsimp at a e
    have p := Nat.mul_le_mul_left n (show z+1 ≤ k by omega)
    rw [Nat.mul_add,mul_one] at p
    have q := Nat.mul_le_mul_left A (show j+n ≤ y by omega)
    rw [Nat.mul_add] at q
    omega

attribute [local irreducible] cube copies

set_option maxHeartbeats 1200000 in
/--
id: F3617
from: [I0538, F3368, F3616, E03774, E03775]
keywords: [uniform coverage, exact image size, maximal representative, long collision chain]

Even when chains contain more than two triples, removing every
nonterminal point leaves precisely one representative of each image.
Subtractions here are natural-number subtractions.
-/
theorem count (B A n : ℕ) :
    ((cube B).image (decode A n)).card = B^3 - (B-A*n)*(B-n)*(B-1) := by
  have sub : copies B A n ⊆ cube B := fun w hw => ((partner B A n w).mp hw).1
  have hit : (cube B).image (decode A n) = (cube B \ copies B A n).image (decode A n) := by
    refine le_antisymm ?_ (image_mono _ sdiff_subset)
    intro p hp
    obtain ⟨w,a,rfl⟩ := mem_image.mp hp
    let T := (cube B).filter fun v => decode A n v=decode A n w
    obtain ⟨v,b,h⟩ := exists_max_image T (fun x => x.2.2)
      ⟨w,mem_filter.mpr ⟨a,rfl⟩⟩
    obtain ⟨c,d⟩ := mem_filter.mp b
    refine mem_image.mpr ⟨v,mem_sdiff.mpr ⟨c,?_⟩,d⟩
    intro bad
    obtain ⟨_,u,e,f,g⟩ := (partner B A n v).mp bad
    exact g.not_ge (h u (mem_filter.mpr ⟨e,f.trans d⟩))
  have inj : Set.InjOn (decode A n) ↑(cube B \ copies B A n) := by
    intro w hw v hv eq
    obtain ⟨a,b⟩ := mem_sdiff.mp (show w ∈ cube B \ copies B A n from hw)
    obtain ⟨c,d⟩ := mem_sdiff.mp (show v ∈ cube B \ copies B A n from hv)
    have p : ¬w.2.2 < v.2.2 := fun h => b ((partner B A n w).mpr ⟨a,v,c,eq.symm,h⟩)
    have q : ¬v.2.2 < w.2.2 := fun h => d ((partner B A n v).mpr ⟨c,w,a,eq,h⟩)
    have z : w.2.2 = v.2.2 := by omega
    simp only [decode,Prod.mk.injEq,z] at eq
    have y : w.2.1 = v.2.1 := Nat.add_right_cancel eq.2
    exact Prod.ext (Nat.add_right_cancel (y ▸ eq.1 : w.1+A*v.2.1=v.1+A*v.2.1)) (Prod.ext y z)
  rw [hit,card_image_of_injOn inj,card_sdiff_of_subset sub]
  simp only [cube,copies,card_product,card_range,Nat.card_Ico,pow_succ,pow_zero,one_mul,mul_assoc]

end
end Akita.FiveStrips
