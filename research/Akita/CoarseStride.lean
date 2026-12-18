import Akita.CoarseAuthor

/-! I0692. Either factor may stay fixed across a band. The other
one is an ordinary nearest integer with no exact-divisibility test. -/
namespace Akita.CoarseStride
open RadiusCrossing CoarseAuthor

/--
id: F4849
from: [I0692, F4844, E04887]
keywords: [product grid, nearest integer, positive factor, stride choice]

A fixed positive factor C yields a product within C of the
rational scale. A half tie at the first positive output is allowed.
-/
theorem factor (p q C : ℤ) (hq : 0 < q) (hc : 0 < C) (start : C*q ≤ p) :
    0 < rn p (2*C*q) ∧ |p-2*C*rn p (2*C*q)*q| ≤ C*q := by
  have d : 0 < 2*C*q := by positivity
  have a := (nearest p _ (rn p _) d).mp rfl
  have pos : 0 < rn p (2*C*q) := by
    by_contra! bad
    linarith only [start,a.2,mul_nonpos_of_nonneg_of_nonpos d.le bad]
  rw [show 2*C*rn p (2*C*q)*q = 2*C*q*rn p (2*C*q) by ring]
  exact ⟨pos,abs_le.mpr ⟨by linarith only [a.1],by linarith only [a.2]⟩⟩

/--
id: F4850
from: [I0692, F4844, E04884, E04887]
keywords: [integer tolerance, nearest center, product difference, signed bound]

The same integer tolerance bounds the distance between the true
scale rounded to a center and the integer stride product.
-/
theorem integer (p q a C : ℤ) (hq : 0 < q) (fit : |p-a*q| ≤ C*q) :
    |rn p q-a| ≤ C := by
  have c := half p q (rn p q) hq rfl
  have f := abs_le.mp fit
  have z := abs_le.mp c
  rw [abs_le]
  constructor
  · by_contra! bad
    have h := mul_le_mul_of_nonneg_right (show rn p q-a+1 ≤ -C by omega) hq.le
    linarith only [h,z.2,f.1,hq]
  · by_contra! bad
    have h := mul_le_mul_of_nonneg_right (show C+1 ≤ rn p q-a by omega) hq.le
    linarith only [h,z.1,f.2,hq]

/--
id: F4851
from: [I0691, I0692, F4844, F4848, F4849, F4850, E04887, E04888]
keywords: [fixed high factor, scale band, signed alphabet, unconditional author]

With fixed K take B nearest to the scale divided by twice K.
A single upper endpoint for B pays for the entire low alphabet.
-/
theorem fixedHigh {I : Type} [Fintype I] (x h : I → ℤ) (A p q K H M V : ℤ)
    (ok : CoarseCells.valid x h A p q) (hk : 0 < K) (nn : 0 ≤ H)
    (cap : ∀ i, |h i| ≤ H) (start : K*q ≤ p)
    (stop : p < (2*M+1)*K*q) (room : H+K+2*M ≤ 2*V) :
    ∃ B u l, 0 < B ∧ B ≤ M ∧ |rn p q-2*B*K| ≤ K ∧
      witness x h u l A (rn p q) B K K V (H/2) := by
  have hq := ok.2.1
  let B := rn p (2*K*q)
  obtain ⟨hb,err⟩ := factor p q K hq hk start
  have fit : |p-2*B*K*q| ≤ K*q := by
    rw [show 2*B*K=2*K*B by ring]
    exact err
  have stopB : B ≤ M := by
    by_contra! bad
    have bigger := mul_le_mul_of_nonneg_right (show M+1 ≤ B by omega) (mul_pos hk hq).le
    linarith only [bigger,stop,(abs_le.mp fit).1]
  obtain ⟨u,l,uok⟩ := full x h A p q (rn p q) B K H K V ok hk hb nn cap
    (by rw [mul_comm (rn p q) q]; exact half p q _ hq rfl) fit (by omega)
  exact ⟨B,u,l,hb,stopB,integer p q _ _ hq fit,uok⟩

/--
id: F4852
from: [I0691, I0692, F4844, F4848, F4849, F4850, E04887, E04888]
keywords: [fixed stride, variable high factor, signed low range, honest generation]

Fixing B caps the necessary low width independently of the high
factor. The high alphabet itself and the lifts still depend on K.
-/
theorem fixedStride {I : Type} [Fintype I] (x h : I → ℤ) (A p q B H M V : ℤ)
    (ok : CoarseCells.valid x h A p q) (hb : 0 < B) (nn : 0 ≤ H)
    (cap : ∀ i, |h i| ≤ H) (start : B*q ≤ p)
    (stop : p < (2*M+1)*B*q) (room : H+3*B ≤ 2*V) :
    ∃ K u l, 0 < K ∧ K ≤ M ∧ |rn p q-2*B*K| ≤ B ∧
      witness x h u l A (rn p q) B K K V (H/2) := by
  have hq := ok.2.1
  let K := rn p (2*B*q)
  obtain ⟨hk,fit⟩ := factor p q B hq hb start
  have stopK : K ≤ M := by
    by_contra! bad
    have bigger := mul_le_mul_of_nonneg_right (show M+1 ≤ K by omega) (mul_pos hb hq).le
    change |p-2*B*K*q| ≤ B*q at fit
    linarith only [bigger,stop,(abs_le.mp fit).1]
  obtain ⟨u,l,uok⟩ := full x h A p q (rn p q) B K H B V ok hk hb nn cap
    (by rw [mul_comm (rn p q) q]; exact half p q _ hq rfl) fit (by omega)
  exact ⟨K,u,l,hk,stopK,integer p q _ _ hq fit,uok⟩

end Akita.CoarseStride
