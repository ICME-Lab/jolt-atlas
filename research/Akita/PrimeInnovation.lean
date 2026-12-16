import Akita.HeadCells
import Akita.WindowEnvelope

/-! I0482. One unweighted alphabet and a single prime for two recurrent reads. -/
namespace Akita.PrimeInnovation
open Finset OrbitDivisor SharedDivisor
abbrev P := HeadCells.P
abbrev Q : ℕ := 2147483893
abbrev n (d : ℕ) := 2^(d+1)+2^(d+1)

/--
id: F3290
from: [I0482, F3202, E03431]
keywords: [auxiliary prime, Lucas certificate, recurrent read, shared denominator]

The common denominator is just above the old gate scale.
-/
theorem prime : Nat.Prime 2147483893 := by
  apply lucas_primality _ 2
  · simp only [Nat.reduceSub]
    reduce_mod_char
  intro p hp h
  rw [show 2147483893 - 1 = 2*(2*(3*(19*(53*(71*2503))))) by decide] at h
  simp only [hp.dvd_mul,Nat.prime_dvd_prime_iff_eq hp Nat.prime_two,
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 3),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 19),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 53),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 71),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 2503)] at h
  rcases h with h|h|h|h|h|h|h <;> subst p <;> simp only [Nat.reduceSub,Nat.reduceDiv] <;>
    reduce_mod_char
  all_goals decide

/--
id: F3291
from: [I0482, F1749, F3290, E03431]
keywords: [shared alphabet, virtual low, stride, exact residue, 31-bit denominator]

The unused codes allow overlapping intervals without any tail label.
-/
theorem digits (r : ℤ) :
    low 2147483893 r ↔ ∃ h, low 47558 h ∧ low 47558 (r-45155*h) := by
  have h := IntervalStride.image 47558 47557 45155 r (by decide) (by decide)
  norm_num [IntervalStride.enc,low] at h ⊢
  rw [←h]
  exact exists_congr fun a => by omega

/--
id: F3292
from: [I0482, F2866, F3243, E03428, E03429]
keywords: [adjusted numerator, high correction, causal bound, weak opening]

The input bound applies before the innovation has been recovered.
The high is checked independently of any low-word claim.
-/
theorem before (m h r : ℤ) (hm : |m| ≤ 6400000*2^32) (hh : |h| ≤ 255)
    (hr : low 2147483893 r) :
    |m+1073741946-r-2147483893*65536*h| ≤ 2^56 := by
  unfold low at hr
  simp only [abs_le] at *
  omega

/--
id: F3293
from: [I0482, F0049, F3244, F3258, F3290, F3292, E03428, E03430, E03431]
keywords: [causal order, interleaved source, recurrent innovation, Akita, quotient divisibility]

Only the selected orbit requires the independently known numerator.
Other orbits can contain values whose time has not been reached.
-/
theorem row {h : ℕ} (d : ℕ)
    (a m t r : Fin (n d) → ℤ) (v z : Lanes (n d) h) (k : Fin h)
    (ne : a ≠ 0) (ha : ∑ i, |a i| ≤ 102)
    (hm : ∀ i, |m i| ≤ 6400000*2^32) (ht : ∀ i, |t i| ≤ 255)
    (hr : ∀ i, low 2147483893 (r i)) (hz : ∀ i, |z k i| ≤ 1108343775)
    (weak : embedded P h a * WeakDivision.image P (interleave v) =
        WeakDivision.image P (interleave z))
    (scale : ∀ i, ((m i+1073741946-r i-2147483893*65536*t i : ℤ):ZMod P) =
        (Q:ZMod P) * (v k i:ZMod P)) :
    ∀ i, (Q:ℤ) ∣ m i+1073741946-r i-2147483893*65536*t i := by
  letI : Fact P.Prime := ⟨Carrier.prime64⟩
  letI : Fact Q.Prime := ⟨prime⟩
  have hn : ¬ Q ∣ (2:ℕ)^(d+3) := fun h =>
    (by decide : ¬ Q ∣ (2:ℕ)) (prime.dvd_of_dvd_pow h)
  exact divide (p:=P) (q:=Q) d a (fun i => m i+1073741946-r i-2147483893*65536*t i)
    v z 102 (2^56) 1108343775 (by decide) ⟨268435486,by decide⟩ hn
    305933918 (by norm_num [Q]; reduce_mod_char) ne ha
    (fun i => before _ _ _ (hm i) (ht i) (hr i)) k hz (by decide) (by decide) weak scale

/--
id: F3294
from: [I0482, F0049, F3201, F3293, E03429, E03430]
keywords: [integer recovery, recombination, signed coding, causal innovation, quotient bound]

No particular split of the quotient is forced. Its recombined value
is unique and its honest canonical high lies in the allowed directory.
-/
theorem recover (m h r v : ℤ) (hm : |m| ≤ 6400000*2^32) (hr : low 2147483893 r)
    (div : (Q:ℤ) ∣ m+1073741946-r-2147483893*65536*h)
    (eqn : ((m+1073741946-r-2147483893*65536*h : ℤ):ZMod P) =
      (Q:ZMod P)*(v:ZMod P)) :
    let u := (m+1073741946)/2147483893
    ((v+65536*h:ℤ):ZMod P) = (u:ZMod P) ∧ |u| ≤ 12800000 ∧
      |(u+32768)/65536| ≤ 196 ∧ m+1073741946=r+2147483893*u := by
  letI : Fact P.Prime := ⟨Carrier.prime64⟩
  have nz : (Q:ZMod P) ≠ 0 := by
    intro e
    have f := ZMod.val_natCast_of_lt (by decide : Q < P)
    rw [e,ZMod.val_zero] at f
    exact (by decide : 0 ≠ Q) f
  obtain ⟨t,ht⟩ := div
  have eq : (v:ZMod P) = (t:ZMod P) := by
    rw [ht, Int.cast_mul,Int.cast_natCast] at eqn
    exact (mul_left_cancel₀ nz eqn).symm
  unfold low at hr
  norm_num [Q] at ht
  have e : m+1073741946=r+2147483893*(t+65536*h) := by omega
  dsimp
  rw [e,Int.add_mul_ediv_left _ _ (by decide),Int.ediv_eq_zero_of_lt hr.1 hr.2,zero_add]
  refine ⟨by push_cast; rw [eq],?_,?_,rfl⟩ <;> rw [abs_le] at hm ⊢ <;> omega

/--
id: F3295
from: [I0482, F2684, F2789, E03428]
keywords: [Gated DeltaNet, rank one update, clock ratio, rescaled innovation]

Interpreting a stored code in the current clock unit gives exactly
the revised gate times the original direction product.
-/
theorem read {F : Type*} [Field F] (i j : ℕ) (M R b u x y D : F)
    (lo : i ≤ j) (hi : j ≤ i+9) (two : (2:F) ≠ 0) (l : (128:F) ≠ 0)
    (mi : M ≠ 0) (rj : R ≠ 0) (dn : D ≠ 0) :
    2^(9+i-j)*b*u*x*y/R =
      (2^i*M/(2^j*R)) * (x/128)*(y/128) * (8388608*b/D) * (D*u/M) := by
  have shift := (DeltaClock.factor two 9 i j (1:F) lo hi).2
  rw [mul_one,mul_one] at shift
  rw [shift]
  field_simp
  ring

/--
id: F3296
from: [I0482, F2866, F3294, E03428, E03429, E03430, E03431]
keywords: [nearest rounding, scaled value, read error, recurrent clock, physical units]

The row conversion never amplifies half a code unit when M≥Q.
-/
theorem units (a M : ℝ) (u : ℤ) (hM : 2147483893 ≤ M)
    (rnd : |a-2147483893*u| ≤ 1073741946) :
    |a/M-2147483893*u/M| ≤ 1/2 := by
  rw [← sub_div,abs_div,abs_of_pos (by linarith : 0 < M)]
  exact (div_le_iff₀ (by linarith : 0 < M)).mpr (by linarith)

end Akita.PrimeInnovation
