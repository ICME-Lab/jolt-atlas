import Akita.TreeLedger
import Akita.BlockScores

/-! I0196. The first pooled suffix has different equality functionals.
A common suffix in the children makes a second, factored round possible. -/
namespace Akita.SharedSuffix
open Finset WeightedRound TreeEndpoints Polynomial Suffix
variable {I F : Type*} [Field F]

/--
id: F1245
from: [I0196]
keywords: [batch sumcheck, unequal points, equality factor]

The Boolean sum of individually weighted partial quadratics is the mixture of the respective incoming claims.
-/
theorem different (s : Finset I) (p x a b k : I → F) :
    (∑ i ∈ s, p i * factor (x i) 0 * quad 0 (a i) (b i) (k i)) +
    (∑ i ∈ s, p i * factor (x i) 1 * quad 1 (a i) (b i) (k i)) =
    ∑ i ∈ s, p i * ((1-x i)*a i + x i*b i) := by
  rw [← sum_add_distrib]
  refine sum_congr rfl fun _ _ => ?_
  unfold factor quad
  ring

/--
id: F1246
from: [I0196]
keywords: [sumcheck batching, counterexample, distinct points]

Two opposite Boolean addresses recover a sum which no common equality address can reproduce after adding the two quadratics.
-/
theorem invalid :
    let g := fun x : ℚ => (1-x)*1 + x*0
    let h := fun x : ℚ => (1-x)*0 + x*1
    ∀ x, g 0 + h 1 ≠ g x + h x := by
  intro g h x
  dsimp [g,h]
  ring_nf
  norm_num

noncomputable section
def linear (x : F) : F[X] := C (1-x) + X * C (x-(1-x))

/--
id: F1247
from: [I0196, F0729]
keywords: [sumcheck, equality polynomial, interpolation]

Evaluation of a weighted wire polynomial factors as a linear equality evaluation times the degree-two running update.
-/
theorem differentEval (x z d k t : F) :
    (linear x * wire x z d k).eval t =
      factor x t * WeightedRound.update x z d k t := by
  rw [eval_mul,evalWire]
  simp [linear,factor]

/--
id: F1248
from: [I0196, F0730]
keywords: [sumcheck batching, heterogeneous points, degree bound]

A combination of degree-two wires multiplied by individual linear equality factors has degree at most three.
-/
theorem cubic (s : Finset I) (w x z d k : I → F) :
    (∑ i ∈ s, C (w i) * (linear (x i) * wire (x i) (z i) (d i) (k i))).natDegree ≤ 3 := by
  refine natDegree_sum_le_of_forall_le _ _ fun i _ => ?_
  have h : (linear (x i)).natDegree ≤ 1 := by
    exact (natDegree_add_le _ _).trans (max_le (by simp) (natDegree_mul_le.trans (by rw [natDegree_X,natDegree_C])))
  exact natDegree_mul_le.trans (by
    rw [natDegree_C,zero_add]
    exact natDegree_mul_le.trans (Nat.add_le_add h (degreeBound ..)))

/--
id: F1249
from: [I0196]
keywords: [GKR, cubic interpolation, endpoints]

The three transmitted samples at zero, two and three have the difference and curvature representation of the existing cubic codec.
-/
theorem sample (x a b k : F) :
    factor x 0 * quad 0 a b k = (1-x)*a ∧
    factor x 2 * quad 2 a b k = (x+(x-(1-x))) * (a+(b-a)+(b-a)+2*k) ∧
    factor x 3 * quad 3 a b k = (x+2*(x-(1-x))) * (a+3*(b-a)+6*k) := by
  unfold factor quad
  constructor
  · ring
  constructor <;> ring

omit [Field F] in
/--
id: F1250
from: [I0196]
keywords: [sumcheck, address alignment, suffix]

Prepending a fresh child coordinate and keeping a local prefix preserves the last common coordinates exactly.
-/
theorem nextSuffix (u : F) (localPoint suffix : List F) :
    (u :: (localPoint ++ suffix)).drop (localPoint.length+1) = suffix := by
  simp

/--
id: F1251
from: [I0196]
keywords: [weighted sumcheck, linear combination]

When the old address is common the verifier update commutes with combining the individual claims, slopes and curvatures.
-/
theorem common (s : Finset I) (w z d k : I → F) (x t : F) :
    WeightedRound.update x (∑ i ∈ s, w i*z i)
      (∑ i ∈ s, w i*d i) (∑ i ∈ s, w i*k i) t =
      ∑ i ∈ s, w i * WeightedRound.update x (z i) (d i) (k i) t := by
  unfold WeightedRound.update
  rw [mul_sum,mul_sum,← sum_add_distrib,← sum_add_distrib]
  refine sum_congr rfl fun _ _ => ?_
  ring

/--
id: F1252
from: [I0196, F0733, F1251]
keywords: [weighted gate, combined message, quadratic]

Known endpoint weights with a common address give a quadratic aggregate without a degree-three equality factor.
-/
theorem gate (s : Finset I) (w z d k : I → F) (x t : F) :
    WeightedRound.update x (∑ i ∈ s, w i*((1-x)*z i + x*d i))
      (∑ i ∈ s, w i*(d i-z i)) (∑ i ∈ s, w i*k i) t =
      ∑ i ∈ s, w i * quad t (z i) (d i) (k i) := by
  rw [common s w (fun i => (1-x)*z i + x*d i) (fun i => d i-z i) k]
  simp_rw [carry]

/--
id: F1253
from: [I0196]
keywords: [cubic sumcheck, prefix weight]

After a common draw the new equality factor may be accumulated in each lane's multiplier.
-/
theorem retainPrefix (s : Finset I) (p g : I → F) (x r : I → F) :
    (∑ i ∈ s, p i * (factor (x i) (r i) * g i)) =
    ∑ i ∈ s, (p i * factor (x i) (r i)) * g i := by
  simp only [mul_assoc]

open Tagged
variable [Fintype F] [DecidableEq F] {m n : ℕ}

/--
id: F1254
from: [I0196, F0178, F0609]
keywords: [sumcheck soundness, adaptive cubic, root count]

An adaptive cubic sumcheck carrying a false incoming scalar loses the discrepancy at a cost of at most three field units per round.
-/
theorem lostCubic (h : Transcript.Good F 2) (t : Transcript.Messages F 2 n)
    (z : F) (hz : z ≠ 0) (s : Finset (V F n))
    (ok : ∀ r ∈ s, Transcript.run t z r = 0) : bound (Q F) (n*3) s := by
  let a := Transcript.play h t z
  have c : s.card ≤ ∑ r, miss a r := by
    calc
      _ = ∑ _ ∈ s, 1 := by simp
      _ ≤ ∑ r ∈ s, miss a r := sum_le_sum fun r hr => Transcript.lost h t z r hz (ok r hr)
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => Nat.zero_le _)
  unfold bound Q V
  rw [Fintype.card_fun,Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ c).trans (adaptive a)

/--
id: F1255
from: [I0196, F0178, F1224]
keywords: [weighted sumcheck, quadratic, adaptive error]

An adaptive ordinary weighted tail carrying a false incoming scalar costs at most two field units per round.
-/
theorem lostCommon (t : EndpointRisk.Tail F n) (z : F) (hz : z ≠ 0)
    (s : Finset (V F n)) (ok : ∀ r ∈ s, EndpointRisk.run t z r = 0) :
    bound (Q F) (n*2) s := by
  let a := EndpointRisk.game t z
  have c : s.card ≤ ∑ r, miss a r := by
    calc
      _ = ∑ _ ∈ s, 1 := by simp
      _ ≤ ∑ r ∈ s, miss a r := sum_le_sum fun r hr => EndpointRisk.lost t z r hz (ok r hr)
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => Nat.zero_le _)
  unfold bound Q V
  rw [Fintype.card_fun,Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ c).trans (adaptive a)

/--
id: F1256
from: [I0196, F0534, F1191, F1254]
keywords: [sumcheck batching, affine projection, cubic soundness]

If a prefix discrepancy vector is fixed and nonzero before a fresh mixer, losing it through s adaptive cubic rounds costs at most 1+3s units.
-/
theorem batchCubic (h : Transcript.Good F 2) (t : V F m → Transcript.Messages F 2 n)
    (d : V F m) (ne : d ≠ 0) (s : Finset (V F m × V F n))
    (ok : ∀ v r, (v,r) ∈ s → Transcript.run (t v) (AffineBatch.form d v) r = 0) :
    bound (Q F) (1+n*3) s := by
  refine Suffix.join s _ _ _ _ (GateProjection.affineLane 0 d (.inl ne)) ?_
  intro v hv
  refine lostCubic h (t v) (AffineBatch.form d v) ?_ _ (fun r hr => ok v r (mem_filter.mp hr).2)
  exact fun e => hv (mem_filter.mpr ⟨mem_univ _,by simp [e]⟩)

/--
id: F1257
from: [I0196, F0534, F1191, F1255]
keywords: [sumcheck batching, affine projection, quadratic soundness]

The corresponding bound with a fresh mixer and common weighted tail is 1+2s.
-/
theorem batchCommon (t : V F m → EndpointRisk.Tail F n) (d : V F m)
    (ne : d ≠ 0) (s : Finset (V F m × V F n))
    (ok : ∀ v r, (v,r) ∈ s → EndpointRisk.run (t v) (AffineBatch.form d v) r = 0) :
    bound (Q F) (1+n*2) s := by
  refine Suffix.join s _ _ _ _ (GateProjection.affineLane 0 d (.inl ne)) ?_
  intro v hv
  refine lostCommon (t v) (AffineBatch.form d v) ?_ _ (fun r hr => ok v r (mem_filter.mp hr).2)
  exact fun e => hv (mem_filter.mpr ⟨mem_univ _,by simp [e]⟩)

end

/--
id: F1258
from: [I0196]
keywords: [communication, sumcheck batching, GKR]

Pooling the same suffix of two successive levels for m units saves (4m−5)s elements if both keep their other messages.
-/
theorem schedule (m s : ℕ) (h : 2 ≤ m) :
    4*m*s = (3*s+2*s) + (4*m-5)*s := by
  rw [← add_mul,← add_mul, Nat.add_sub_of_le (by omega : 3+2 ≤ 4*m)]

/--
id: F1259
from: [I0196, F1258]
keywords: [causal attention, sumcheck batching, memory]

For the stated ten scalar and seven fraction units with s equal to sixteen the change saves 14,848 bytes and the respective tail buffers require 20 and 28 MiB.
-/
theorem cost :
    ((4*10-5)+(4*7-5))*16*16 = 14848 ∧
    10 * 2^17 * 16 = 20*2^20 ∧ 7 * 2^17 * 32 = 28*2^20 := by decide

end Akita.SharedSuffix
