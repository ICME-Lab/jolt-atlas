import Akita.ScaledWindow

/-! I0484. Vary both the honest alphabet and the cap after recomposition. -/
namespace Akita.RecurrentSources
open PrimeInnovation Finset OrbitDivisor SharedDivisor ScaledWindow

def high (f u : ℤ) := f*((u+32768*f)/(65536*f))
def bound (H : ℤ) := 6400000*2^32+1073741946+2147483893*65536*H

/--
id: F3312
from: [I0484, F3294, E03459]
keywords: [signed source, centered split, quotient diameter, displacement]

The same bound applies at both ends of the signed alphabet, including
an exact half step. It does not force a canonical dishonest split.
-/
theorem split (u f : ℤ) (hu : |u| ≤ 12800000) (hf : 0 < f) :
    -32768*f ≤ u-65536*high f u ∧ u-65536*high f u < 32768*f ∧
    |high f u| ≤ high f 12800000 := by
  have p : 0 < 65536*f := by positivity
  let k := (u+32768*f)/(65536*f)
  have lo : k*(65536*f) ≤ u+32768*f := (Int.le_ediv_iff_mul_le p).mp le_rfl
  have hi : u+32768*f < (k+1)*(65536*f) :=
    (Int.ediv_lt_iff_lt_mul p).mp (show k < k+1 by omega)
  rw [abs_le] at hu
  change _ ≤ u-65536*(f*k) ∧ u-65536*(f*k) < _ ∧ |f*k| ≤ _
  refine ⟨by linarith,by linarith,?_⟩
  rw [abs_mul,abs_of_pos hf]
  apply mul_le_mul_of_nonneg_left _ hf.le
  rw [abs_le]
  constructor
  · have h : -k ≤ (12800000+32768*f)/(65536*f) := by
      rw [Int.le_ediv_iff_mul_le p]
      linarith
    omega
  rw [Int.le_ediv_iff_mul_le p]
  linarith

/--
id: F3313
from: [I0484, F3292, F3299, E03459]
keywords: [adjusted numerator, pre-recovery bound, centered remainder, high correction]

Only the declared high correction and a checked remainder are used
besides the bound on the mathematically correct input.
-/
theorem adjusted (m t r H : ℤ) (hm : |m| ≤ 6400000*2^32)
    (ht : |t| ≤ H) (hr : low 2147483893 r) :
    |m+1073741946-r-2147483893*65536*t| ≤ bound H := by
  unfold low at hr
  unfold bound
  rw [abs_le] at hm ht ⊢
  omega

/--
id: F3314
from: [I0484, F0049, F3258, F3290, F3293, F3313, E03459]
keywords: [signed profile, short product, auxiliary prime, embedded carrier]

A separate cap check for each orbit removes the fixed profile limit.
-/
theorem localRow {h : ℕ} (d : ℕ) (K H B : ℤ)
    (a m t r : Fin (n d) → ℤ) (v z : Lanes (n d) h) (k : Fin h)
    (ne : a ≠ 0) (ha : ∑ i, |a i| ≤ K)
    (hm : ∀ i, |m i| ≤ 6400000*2^32) (ht : ∀ i, |t i| ≤ H)
    (hr : ∀ i, low 2147483893 (r i)) (hz : ∀ i, |z k i| ≤ B)
    (pos : 0 ≤ H) (small : K^2 < (Q:ℤ)) (room : K*bound H+(Q:ℤ)*B < (P:ℤ))
    (weak : embedded P h a * WeakDivision.image P (interleave v) =
        WeakDivision.image P (interleave z))
    (scale : ∀ i, ((m i+1073741946-r i-2147483893*65536*t i : ℤ):ZMod P) =
        (Q:ZMod P) * (v k i:ZMod P)) :
    ∀ i, (Q:ℤ) ∣ m i+1073741946-r i-2147483893*65536*t i := by
  letI : Fact P.Prime := ⟨Carrier.prime64⟩
  letI : Fact Q.Prime := ⟨PrimeInnovation.prime⟩
  have hn : ¬ Q ∣ (2:ℕ)^(d+3) := fun h =>
    (by decide : ¬ Q ∣ (2:ℕ)) (PrimeInnovation.prime.dvd_of_dvd_pow h)
  exact divide (p:=P) (q:=Q) d a (fun i => m i+1073741946-r i-2147483893*65536*t i)
    v z K (bound H) B (by unfold bound; omega) ⟨268435486,by decide⟩ hn
    305933918 (by norm_num [Q]; reduce_mod_char) ne ha
    (fun i => adjusted _ _ _ H (hm i) (ht i) (hr i)) k hz small room weak scale

/--
id: F3315
from: [I0484, F3294, F3299, F3300, F3314, E03459]
keywords: [Gated DeltaNet, adaptive alphabet, prefix recovery, stage order]

Use the per-stage lift without any bound on unrecovered future field values.
-/
theorem prefixRows {d h T : ℕ} (K H B : ℕ → ℤ) (a m t r : ℕ → Fin (n d) → ℤ)
    (v z : ℕ → Lanes (n d) h) (k : ℕ → Fin h)
    (ne : ∀ i < T, a i ≠ 0) (ha : ∀ i < T, ∑ j, |a i j| ≤ K i)
    (hm : ∀ i < T, ∀ j, |m i j| ≤ 6400000*2^32)
    (ht : ∀ i < T, ∀ j, |t i j| ≤ H i)
    (hr : ∀ i < T, ∀ j, SharedDivisor.low 2147483893 (r i j))
    (hz : ∀ i < T, ∀ j, |z i (k i) j| ≤ B i)
    (pos : ∀ i < T, 0 ≤ H i) (small : ∀ i < T, K i ^ 2 < (Q:ℤ))
    (room : ∀ i < T, K i*bound (H i)+(Q:ℤ)*B i < (P:ℤ))
    (weak : ∀ i < T, embedded P h (a i) * WeakDivision.image P (interleave (v i)) =
        WeakDivision.image P (interleave (z i)))
    (scale : ∀ i < T, (∀ s < i, ∀ j,
        ((v s (k s) j+65536*t s j:ℤ):ZMod P) = (rn (m s j):ZMod P)) →
      ∀ j, ((m i j+1073741946-r i j-2147483893*65536*t i j : ℤ):ZMod P) =
        (Q:ZMod P)*(v i (k i) j:ZMod P)) :
    ∀ i < T, ∀ j, ((v i (k i) j+65536*t i j:ℤ):ZMod P) = (rn (m i j):ZMod P) := by
  intro i
  induction i using Nat.strong_induction_on with
  | h i ih =>
    intro hi j
    have eq := scale i hi fun s hs => ih s hs (by omega)
    have dv := localRow d (K i) (H i) (B i) (a i) (m i) (t i) (r i) (v i) (z i) (k i)
      (ne i hi) (ha i hi) (hm i hi) (ht i hi) (hr i hi) (hz i hi)
      (pos i hi) (small i hi) (room i hi) (weak i hi) eq
    exact (recover _ _ _ _ (hm i hi j) (hr i hi j) (dv j) (eq j)).1

end Akita.RecurrentSources
