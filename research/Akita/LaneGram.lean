import Akita.EnergyWindow
import Akita.CenteredNorm

/-! I0518. Keep the extra energy coefficient outside the short Gram matrix. -/
namespace Akita.LaneGram
open Finset LowProjection EnergyWindow
local notation "ev" => QuotientReads.bind
variable {I J F : Type} [Field F]

/--
id: F3481
from: [I0518, F0792, F0810, E03649, E03652]
keywords: [time window, Gram contraction, separable coefficient, cubic sumcheck]

At any partial time point use the same collapsed direction in both
Gram axes. The energy coefficient is evaluated after this contraction.
The coefficient of each linear read may have any separable rank.
-/
theorem partialTime (s : Finset I) (t : Finset J) (x : I → ℕ → F)
    (a : J → I → F) (b : J → ℕ → F) (h : ℕ → F) (rs : List F) (k : ℕ) :
    (∑ i ∈ s, (ev rs h k * (ev rs (x i) k)^2 +
      ev rs (x i) k * (∑ j ∈ t, a j i * ev rs (b j) k))) =
    ev rs h k * collapse rs (EnergyWindow.cross s (fun _ => 1) x x) k k +
      ∑ j ∈ t, ev rs (fun c => project s (a j) (fun i => x i c)) k * ev rs (b j) k := by
  rw [sum_add_distrib, ChannelCut.separate, many, EnergyWindow.cross, mul_sum]
  simp only [one_mul,sq]

/--
id: F3482
from: [I0518, F0812, F0813, F3481, E03649]
keywords: [time Gram, cubic coefficients, diagonal, curvature, energy]

The three transmitted coefficients use one diagonal pair and their
inner product. The mixed entry contributes with opposite signs.
-/
theorem cubic (a b c l d r : F) :
    (l+d*r) * ((1-r)^2*a+2*r*(1-r)*b+r^2*c) =
      l*a + r*(d*a+2*l*(b-a)) +
        r^2*(l*(a-2*b+c)+2*d*(b-a)) + r^3*d*(a-2*b+c) := by
  ring

/--
id: F3483
from: [I0518, F0816, F3410, E03649]
keywords: [RMSNorm, Gram entry, signed accumulator, partial sum, time pair]

The honest signed source domain permits every partial sum of a
1024-channel time Gram entry in a signed machine word.
-/
theorem partialBound (s : Finset I) (x y : I → ℤ) (n : s.card ≤ 1024)
    (hx : ∀ i ∈ s, |x i| < 2^23) (hy : ∀ i ∈ s, |y i| < 2^23) :
    |∑ i ∈ s, x i*y i| < 2^56 := by
  calc
    _ ≤ ∑ i ∈ s, |x i*y i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _ ∈ s, ((2:ℤ)^23-1)*((2:ℤ)^23-1) := by
      refine sum_le_sum fun i hi => ?_
      have := hx i hi
      have := hy i hi
      rw [abs_mul]
      exact mul_le_mul (by omega) (by omega) (abs_nonneg _) (by decide)
    _ = s.card * (((2:ℤ)^23-1)*((2:ℤ)^23-1)) := by simp
    _ < 2^56 := by omega

/--
id: F3484
from: [I0518, F0784, F0794, F3424, F3474, E03646, E03649]
keywords: [late join, coefficient restore, time lane, high time, projected read]

After a lane point, add arbitrary high-time row weights and restore
the source from the short input. The rest of the folds evaluate the
same polynomial as an ordinary continuation from that point.
-/
theorem late (rs ts : List F) (x f m : ℕ → F) (k : ℕ) :
    ev (rs++ts) x k * ev ts (fun i => ev rs f i + m i) k =
     ev ts (fun j => ∑ i ∈ range (2^rs.length),
       QuotientReads.weight rs i * x (2^rs.length*j+i)) k *
     (ev (rs++ts) f k + ev ts m k) := by
  rw [ChannelCut.append,ChannelCut.append]
  have h : ev rs x = fun j => ∑ i ∈ range (2^rs.length),
       QuotientReads.weight rs i * x (2^rs.length*j+i) := funext (QuotientReads.dense rs x)
  rw [h]
  congr 1
  rw [QuotientReads.dense, QuotientReads.dense ts (ev rs f), QuotientReads.dense ts m]
  simp only [mul_add, sum_add_distrib]

end Akita.LaneGram
