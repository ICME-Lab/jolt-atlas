import Akita.ModelOpening

/-! I0254. Wider coefficients and shorter blocks than the model group. -/
namespace Akita.TraceOpening
open Finset Inner ModelOpening
variable {I : Type*}
set_option exponentiation.threshold 256

/--
id: F1655
from: [I0254, E02078, F0576]
keywords: [trace commitment, signed sixteen-bit, centered CRT, negacyclic convolution]

The inner trace product has 4,096 positions of 1,024 terms each.
It permits the full signed sixteen-bit range at the two original primes. -/
theorem oneLimb (s : Finset I) (n : s.card ≤ 2^22) (a w : I → ℤ)
    (ha : ∀ i ∈ s, |a i| ≤ 2^21) (hw : ∀ i ∈ s, |w i| ≤ 32768)
    (u v : ℤ) (hu : dot s a w % p = u) (hv : dot s a w % q = v) :
    liftPair u v = dot s a w ∧ |dot s a w| ≤ 2^58 := by
  have bound : |dot s a w| ≤ 2^58 := by
    unfold dot
    calc
      _ ≤ ∑ i ∈ s, |a i * w i| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i ∈ s, (2:ℤ)^21*32768 := by
        refine sum_le_sum fun i hi => ?_
        rw [abs_mul]
        exact mul_le_mul (ha i hi) (hw i hi) (abs_nonneg _) (by norm_num)
      _ ≤ _ := by rw [sum_const, nsmul_eq_mul]; omega
  rw [←hu, ←hv]
  exact ⟨liftExact _ (bound.trans (by decide)), bound⟩

/--
id: F1656
from: [I0254, F1577, F1655]
keywords: [trace commitment, modular reconstruction, integer bounds, signed sixteen-bit]

For exact residues of all three limbs the reconstructed trace image
coefficient is the desired dot product before reduction. -/
theorem combine (s : Finset I) (n : s.card ≤ 2^22) (a w : I → ℤ)
    (ha : ∀ i ∈ s, 0 ≤ a i ∧ a i < 2^64) (hw : ∀ i ∈ s, |w i| ≤ 32768)
    (u v : (ℤ → ℤ) → ℤ)
    (hu : ∀ f ∈ [low, mid, top], dot s (f ∘ a) w % p = u f)
    (hv : ∀ f ∈ [low, mid, top], dot s (f ∘ a) w % q = v f) :
    let z := fun f => liftPair (u f) (v f)
    z low + 2^22*z mid + 2^43*z top = dot s a w ∧
    |z low| ≤ 2^58 ∧ |2^22*z mid| ≤ 2^80 ∧ |2^43*z top| ≤ 2^101 ∧
    |z low + 2^22*z mid| < 2^81 ∧ |z low + 2^22*z mid + 2^43*z top| < 2^102 := by
  have h := fun i hi => (digits (a i) (ha i hi).1 (ha i hi).2).2
  have first : low ∈ [low,mid,top] := .head _
  have second : mid ∈ [low,mid,top] := .tail _ (.head _)
  have third : top ∈ [low,mid,top] := .tail _ (.tail _ (.head _))
  obtain ⟨el,bl⟩ := oneLimb s n (low ∘ a) w (fun i hi => (h i hi).2.1)
    hw _ _ (hu _ first) (hv _ first)
  obtain ⟨em,bm⟩ := oneLimb s n (mid ∘ a) w (fun i hi => (h i hi).2.2.1)
    hw _ _ (hu _ second) (hv _ second)
  obtain ⟨et,bt⟩ := oneLimb s n (top ∘ a) w (fun i hi => (h i hi).2.2.2)
    hw _ _ (hu _ third) (hv _ third)
  dsimp only
  rw [el,em,et]
  constructor
  · unfold dot
    rw [mul_sum,mul_sum,←sum_add_distrib,←sum_add_distrib]
    refine sum_congr rfl fun i hi => ?_
    simp only [Function.comp_apply, ←mul_assoc, ←add_mul, ←(h i hi).1]
  · simp only [abs_le, abs_lt] at bl bm bt ⊢
    omega

/--
id: F1657
from: [I0254, E02078]
keywords: [Akita, sparse challenge, signed response, overflow, partial sum]

An accumulation of at most 31 signed terms per source ring from
194 polynomials with four blocks each stays inside signed 32 bits
even if a negative endpoint is negated after widening. -/
theorem response (s : Finset I) (n : s.card ≤ 194*4*31)
    (x : I → ℤ) (hx : ∀ i ∈ s, |x i| ≤ 32768) :
    |∑ i ∈ s, x i| < 2^30 := by
  calc
    _ ≤ ∑ i ∈ s, |x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (32768:ℤ) := sum_le_sum hx
    _ < _ := by rw [sum_const, nsmul_eq_mul]; omega

end Akita.TraceOpening
