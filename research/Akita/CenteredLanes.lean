import Akita.BlockFilter
import Akita.PackedDivision
import Akita.PrefixEnergy

/-! I0516. Center a block response while retaining unit differences. -/
namespace Akita.CenteredLanes
open Finset BlockFilter ShortRectangle WeakDivision
noncomputable section
variable {I J U A : Type} [Fintype I] {p : ℕ}

/--
id: F3470
from: [I0516, F0152, F3410, E03633, E03634]
keywords: [signed lane, public energy, parity, half sign]

Every complete collection of coordinates gives a parity bit from
its squared norm. There is no need for each input to be odd.
-/
theorem parity (x : I → ℤ) : 2 ∣ (∑ i, (x i)^2) - (∑ i, x i) := by
  rw [← sum_sub_distrib]
  apply dvd_sum
  intro i _
  rw [show x i ^ 2 - x i = x i*(x i-1) by ring]
  have h : 2 ∣ x i ∨ 2 ∣ x i-1 := by omega
  rcases h with h|h
  · exact dvd_mul_of_dvd_left h _
  · exact dvd_mul_of_dvd_right h _

/--
id: F3471
from: [I0516, F0152, F0156, F3470, E03633, E03634]
keywords: [half sign, parity offset, integer response, centering]

The correction can use the parity of the squares even with signed input.
-/
theorem answer (x b : I → ℤ) (r : ℤ) (hr : 2 ∣ (∑ i, (x i)^2)-r) :
    ∃ y : ℤ, 2*y = (∑ i, (2*b i-1)*x i) - r := by
  have eq : (∑ i, (2*b i-1)*x i) = 2*(∑ i, b i*x i) - ∑ i, x i := by
    simp_rw [sub_mul,one_mul,mul_assoc,sum_sub_distrib,← mul_sum]
  have h := parity x
  rw [eq]
  refine (show 2 ∣ 2*(∑ i, b i*x i) - (∑ i, x i) - r from by omega).elim ?_
  intro y hy
  exact ⟨y,hy.symm⟩

def fit (R : I → J → ZMod p) (C : I → A → U → ℤ) (K : ℤ)
    (c : U → J → ZMod p) (f : I → A) :=
  ∃ y : U → J → ℤ, (∀ u j, |y u j| ≤ K) ∧
    ∀ u j, (y u j : ZMod p) = block R C f u j - c u j

/--
id: F3472
from: [I0516, F0156, F3404, F3405, E03632, E03633]
keywords: [fixed shift, representative, cancellation, centered filter]

Prebound offsets can be arbitrary. No claim about their true parity
is needed for extracting a representative.
-/
theorem recoverOffset (R : I → J → ZMod p) (C : I → A → U → ℤ) (K : ℤ) (dc : distinct C)
    (f g : I → A) (i : I) (rest : ∀ k, k ≠ i → f k = g k) (ne : f i ≠ g i)
    (c : U → J → ZMod p) (a : fit R C K c f) (b : fit R C K c g) (j : J) : near (2*K) (R i j) := by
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
    rw [Int.cast_sub,ex,ey,sub_sub_sub_cancel_right,isolate R C f g i rest]
  rw [Int.cast_mul,e0]
  rw [← mul_assoc,← Int.cast_mul,sq,Int.cast_one,one_mul]

/--
id: F3473
from: [I0516, F3406, F3472, E03633]
keywords: [conditional count, support symbol, adaptive response, erasure]

Missing even one signed representative loses a whole row symbol.
-/
theorem countOffset [Fintype A] [DecidableEq I] (R : I → J → ZMod p) (C : I → A → U → ℤ) (K : ℤ) (dc : distinct C)
    (i : I) (j : J) (bad : ¬near (2*K) (R i j))
    (c : U → J → ZMod p) (s : Finset (I → A)) (yes : ∀ f ∈ s, fit R C K c f) :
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
        exact bad (recoverOffset R C K dc f g i rest ne c (yes f hf) (yes g hg) j)
      exact rest k h
    subst g y
    rfl
  simpa only [Fintype.card_prod,Fintype.card_coe] using Fintype.card_le_of_injective enc inj

/--
id: F3474
from: [I0516, F3407, F3424, F3471, F3472, E03633, E03634]
keywords: [transpose, public parity, centered projection, half sign]

One row multiplier carries the half-sign correction at a lane point.
Here X and Y are already contracted on the common lane axis.
-/
theorem transpose {F : Type*} [CommRing F] [Fintype U]
    (x : I → F) (b : U → I → F) (y w : U → F) (r : F)
    (eq : ∀ u, 2*y u = (∑ i, (2*b u i-1)*x i)-r) :
    2*(∑ u, w u*y u)+(∑ u, w u)*r =
      ∑ i, (2*(∑ u, w u*b u i) - ∑ u, w u)*x i := by
  rw [mul_sum,sum_mul,← sum_add_distrib]
  calc
    _ = ∑ u, ∑ i, (2*(w u*b u i)-w u)*x i := by
      apply sum_congr rfl
      intro u _
      rw [show 2*(w u*y u)+w u*r=w u*(2*y u+r) by ring,eq,sub_add_cancel,mul_sum]
      apply sum_congr rfl
      intro i _
      ring
    _ = _ := by
      rw [sum_comm]
      apply sum_congr rfl
      intro i _
      rw [mul_sum,← sum_sub_distrib,sum_mul]

/--
id: F3475
from: [I0516, F0049, F3222, F3223, F3240, F3242, F3244, F3245, E03632]
keywords: [packed division, aligned high word, weak opening, common multiplier, recomposed quotient]

Allow the weak product to grow by the sum of the low and high weights.
The small prime leaves room for an unrestricted high source with
the same multiplier. All used coefficients must obey the hypotheses.
-/
theorem aligned (d : ℕ)
    (a b z : Fin (2^(d+1)+2^(d+1)) → ℤ)
    (u : block 18446744073709551557 (2^(d+1)+2^(d+1)))
    (ne : a ≠ 0) (ha : ∑ i, |a i| ≤ 102) (hb : ∀ i, |b i| ≤ 2^40)
    (hz : ∀ i, |z i| ≤ (65537*1108343775))
    (weak : WeakDivision.image 18446744073709551557 a * u = WeakDivision.image 18446744073709551557 z)
    (scale : 65437 * u = WeakDivision.image 18446744073709551557 b) :
    ∀ i, (65437:ℤ) ∣ b i := by
  letI : Fact (Nat.Prime 18446744073709551557) := ⟨Carrier.prime64⟩
  letI : Fact (Nat.Prime 65437) := ⟨SmallNorm.prime⟩
  have hn : ¬65437 ∣ (2:ℕ)^(d+3) := fun h =>
    (by decide : ¬65437 ∣ (2:ℕ)) (SmallNorm.prime.dvd_of_dvd_pow h)
  have h := PackedDivision.clear (q:=65437) d a b z u 102 (2^40) (65537*1108343775) (by decide)
    ⟨8179,by decide⟩ hn 572 SmallNorm.widths.1 ne ha hb hz (by decide) (by decide)
    weak (by norm_num; exact scale)
  simpa only [Nat.cast_ofNat] using h

end
end Akita.CenteredLanes
