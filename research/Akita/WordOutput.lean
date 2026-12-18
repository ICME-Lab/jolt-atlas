import Akita.ShiftedRow
import Akita.SelectedChannels

/-! I0650. Registered output scales for the three rounded attention projections. -/
namespace Akita.WordOutput
open Finset SquaredRadius RoundTie
variable {n : ℕ}

abbrev J : ℤ := 2686977279
def admissible (w : Vec n) := J*energy w < (2147450880:ℤ)^2
def lo (x : ℤ) := (x+32768)%65536-32768
def digit (x : ℤ) := (x+32768)/65536

/--
id: F4448
from: [I0650, F4424]
keywords: [direction budget, 4B, Q10, energy bound]

The passing certificate covers the 4B input to QKV at k=1024.
-/
theorem budget (r : WideDirection.Certificate 2560)
    (h : r.A=2560*1024^2) : energy r.h ≤ J := by
  exact FinePrefix.energyBound r 1024 (by decide) (by norm_num; exact h)

/--
id: F4449
from: [I0650, F4425, E04644]
keywords: [signed accumulator, masked projection, partial sum, half-up bias]

An arbitrary partial sum uses zeros at omitted sites. It can also
restore full values at some sites and smaller magnitudes elsewhere.
Every such sum fits the accumulator before and after the rounding bias.
-/
theorem partialDot (x h w : Vec n) (hx : energy x ≤ J)
    (smaller : ∀ i, |h i| ≤ |x i|) (cap : admissible w) :
    |dot h w| ≤ 2147450879 ∧ |dot h w+32768| ≤ 2147483647 ∧
    |digit (dot h w)| ≤ 32767 := by
  have hh : energy h ≤ J := by
    refine le_trans (sum_le_sum fun i _ => ?_) hx
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (smaller i) 2
  have a := FinePrefix.projection h w J 2147450879 hh cap (by decide)
  refine ⟨a,?_⟩
  rw [abs_le] at a
  unfold digit
  rw [abs_le,abs_le]
  omega

/--
id: F4450
from: [I0650, F4430, E04644]
keywords: [centered digit, sparse correction, signed word, QKV input]

Each centered input can be used in the partial sum until its correction
is available. The high digit, if present, is a sign.
-/
theorem centered (x : Vec n) (hx : energy x ≤ J) (i : Fin n) :
    -32768 ≤ lo (x i) ∧ lo (x i) < 32768 ∧ |lo (x i)| ≤ |x i| ∧
    |digit (x i)| ≤ 1 ∧ x i=lo (x i)+65536*digit (x i) := by
  have a := ShiftedRow.peak x hx i
  unfold lo digit
  rw [abs_le] at a
  have e := Int.emod_add_mul_ediv (x i+32768) 65536
  have p := abs_nonneg (x i)
  have b := abs_le.mp (le_refl |x i|)
  rw [abs_le,abs_le]
  omega

/--
id: F4451
from: [I0650, E04644]
keywords: [sparsity, two corrections, signed word, QKV input]

At most two coordinates need correction, irrespective of their signs.
-/
theorem sparsity (x : Vec n) (hx : energy x ≤ J) :
    (univ.filter fun i => digit (x i) ≠ 0).card ≤ 2 := by
  let s := univ.filter fun i => digit (x i) ≠ 0
  have t : (∑ _i ∈ s, (32768:ℤ)^2) ≤ J := by
    refine le_trans (sum_le_sum fun i hi => ?_) (le_trans
      (sum_le_sum_of_subset_of_nonneg (subset_univ s) (fun i _ _ => sq_nonneg (x i))) hx)
    have v := (mem_filter.mp hi).2
    unfold digit at v
    have m : 32768 ≤ |x i| := by
      have b := abs_le.mp (le_refl |x i|)
      omega
    simpa only [sq_abs] using pow_le_pow_left₀ (by decide) m 2
  rw [sum_const,nsmul_eq_mul] at t
  change s.card ≤ 2
  unfold J at t
  omega

/--
id: F4452
from: [I0650, F3898, F4449]
keywords: [projection quotient, registered bound, signed lift, gap alphabet]

One signed word suffices. Even for an arbitrary extracted word the
old gap membership at either multiplicity gives exactly the quotient.
-/
theorem lift (x w : Vec n) (z m : ℤ) (hx : energy x ≤ J) (cap : admissible w)
    (hz : -32768 ≤ z ∧ z < 32768) (hm : m=1 ∨ m=2) :
    (∃ k : ℤ, (0 ≤ k ∧ k < m*65536) ∧
      (QKVGuard.key m (dot x w) z : ZMod P)=(k : ZMod P)) ↔
      z=digit (dot x w) := by
  have a := (partialDot x x w hx (fun _ => le_rfl) cap).1
  exact QKVGuard.quotient _ _ _ hm (by omega) (by rw [abs_le]; omega)

/--
id: F4453
from: [I0650, E04639]
keywords: [integer predictor, half ties, output correction, exact remainder]

Integer prediction commutes with rounding also on negative ties.
-/
theorem predict (a k z m : ℤ) :
    digit (a+65536*k)=digit a+k ∧
    QKVGuard.key m (a+65536*k) (z+k)=QKVGuard.key m a z := by
  constructor
  · unfold digit; omega
  · unfold QKVGuard.key; ring

/--
id: F4454
from: [I0650, E04643]
keywords: [energy, signed word, output scale, provisional bound]

Independent physical ranges give a weak cap for every logical head
before using the correctness of an individual projection.
-/
theorem weak (z c : HeadDirectory.Head)
    (hz : ∀ i, -32768 ≤ z i ∧ z i < 32768)
    (hc : ∀ i, 1 ≤ c i ∧ c i ≤ 128) :
    SharedDivisor.low (2^53) (HeadDirectory.sq fun i => c i*z i) := by
  have b : HeadDirectory.sq (fun i => c i*z i) ≤ ∑ _ : Fin 128, (128*32768:ℤ)^2 := by
    apply sum_le_sum
    intro i _
    have h := hz i
    have k := hc i
    have cap : |c i*z i| ≤ 128*32768 := by
      rw [abs_mul]
      exact mul_le_mul (by rw [abs_le]; omega) (by rw [abs_le]; omega) (abs_nonneg _) (by decide)
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) cap 2
  exact ⟨sum_nonneg fun _ _ => sq_nonneg _, b.trans_lt (by norm_num)⟩

/--
id: F4455
from: [I0650, F2800, F3787, F4425, E04643]
keywords: [registered QKV, head directory, rounded ceiling, output scale, complete bin]

The stronger sum of registered per-channel ceilings also checks
coverage by the existing grid. The test can use different scales.
-/
theorem directory (x : Vec n) (w : Fin 128 → Vec n)
    (c b : HeadDirectory.Head) (h : ℤ) (hx : energy x ≤ J)
    (hb : ∀ i, 0 ≤ b i)
    (hw : ∀ i, J*energy (w i) < (b i+1)^2)
    (small : 32*(∑ i, (c i*digit (b i))^2)+4295 < (16776961:ℤ)^2)
    (root : h^2 ≤ 32*HeadDirectory.sq (fun i => c i*digit (dot x (w i)))+4295) :
    128*h ≤ 2147450881 ∧ ∃ j : ℕ, j ≤ 14 ∧ MassGrid.bandFits (128*h) (2^j) := by
  have cap : HeadDirectory.sq (fun i => c i*digit (dot x (w i))) ≤
      ∑ i, (c i*digit (b i))^2 := by
    apply sum_le_sum
    intro i _
    have a := FinePrefix.projection x (w i) J (b i) hx (hw i) (hb i)
    rw [abs_le] at a
    have d : |digit (dot x (w i))| ≤ digit (b i) := by
      unfold digit; rw [abs_le]; omega
    rw [mul_pow,mul_pow]
    exact mul_le_mul_of_nonneg_left (by
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) d 2) (sq_nonneg _)
  have t : h < 16776961 := by nlinarith only [root,cap,small]
  exact ⟨by omega,RootGrid.cover _ (by omega)⟩

/--
id: F4456
from: [I0650, F4201, E04643]
keywords: [diagonal, linear read, physical low, moment, output projection]

Fold the two logical factors on the moment side and transpose their
resulting linear reads to the physical coordinate. The old range term
remains at the physical scale.
-/
theorem transpose {K : Type} [CommRing K] {T I : Type} [Fintype T] [Fintype I]
    (c : I → K) (z p r : T → I → K) :
    (∑ t, ∑ i, (p t i*(c i*z t i)+r t i*z t i)) =
      ∑ i, ∑ t, (c i*p t i+r t i)*z t i := by
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F4457
from: [I0650, E04643]
keywords: [fold, diagonal, cross term, failure of commutation]

Separating a pair of varying factors after folding introduces a cross
term. At an interior point both variations can matter.
-/
theorem difference {K : Type} [CommRing K] (a b x y t : K) :
    ((1-t)*a*x+t*b*y)-((1-t)*a+t*b)*((1-t)*x+t*y)=t*(1-t)*(a-b)*(x-y) := by
  ring

end Akita.WordOutput
