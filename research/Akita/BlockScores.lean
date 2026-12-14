import Akita.StageProduct
import Akita.GateProjection
import Akita.LinearPlanes
import Akita.Winner

/-! I0193. A score batch uses the range tree's actual weights.
The selected-key proof remains separate. -/
namespace Akita.BlockScores
open Finset QuotientReads Polynomial
variable {I J K F : Type*} [Field F]

/--
id: F1208
from: [I0193]
keywords: [packed forest, address weights, counterexample]

The weight of a gap at address two need not equal the weight obtained by renumbering it as the first gap.
-/
theorem position :
    weight ([1/3,1/5] : List ℚ) 2 = 2/15 ∧
    weight ([1/3,1/5] : List ℚ) 0 = 8/15 := by
  norm_num [weight]

/--
id: F1209
from: [I0193]
keywords: [batched sumcheck, centered key, attention]

Each call and head coefficient can be absorbed into its query in the Boolean score sum.
-/
theorem combine (s : Finset I) (h : Finset J) (c : Finset K)
    (a : I → F) (g : J → F) (q b : I → J → K → F) :
    (∑ i ∈ s, a i * ∑ j ∈ h, g j * ∑ k ∈ c, q i j k * b i j k) =
    ∑ i ∈ s, ∑ j ∈ h, ∑ k ∈ c, (a i * g j * q i j k) * b i j k := by
  simp only [mul_sum,mul_assoc]

/--
id: F1210
from: [I0193]
keywords: [saturation, score gap, quotient remainder]

The signed quotient term and the public correction keep the original weight when a tree's score is moved into one total.
-/
theorem marked (s : Finset I) (w g q m : I → F) (d h lhs target : F) :
    (lhs + ∑ i ∈ s, w i * (g i - d*(q i + (h + m i))) = target) ↔
    lhs + ∑ i ∈ s, (-w i * d) * q i =
      target - (∑ i ∈ s, w i*g i) + ∑ i ∈ s, w i*d*(h + m i) := by
  have step : ∀ i, w i * (g i - d*(q i + (h + m i))) =
      (-w i*d)*q i + w i*g i - w i*d*(h + m i) := by intro i; ring
  simp_rw [step]
  rw [sum_sub_distrib,sum_add_distrib]
  constructor <;> intro e <;> linear_combination e

/--
id: F1211
from: [I0193, F0784]
keywords: [low coordinates, multilinear evaluation, common factor]

A constant query weight may be applied after all channel and time bindings.
-/
theorem delay (x : List F) (a : ℕ → F) (w : F) (k : ℕ) :
    QuotientReads.bind x (fun i => w * a i) k = w * QuotientReads.bind x a k := by
  rw [dense,dense,mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F1212
from: [I0193, F1201]
keywords: [high coordinates, projection, selected key]

Two mixed terminal evaluations over a padded call and head axis expand to separate coefficients on every real query and centered key.
-/
theorem projection (x : List F) (m : ℕ) (hm : m ≤ 2^x.length)
    (a q b : ℕ → F) (p r : F) :
    p * QuotientReads.bind x (StageProduct.zeroTail m (fun j => a j * q j)) 0 +
    r * QuotientReads.bind x (StageProduct.zeroTail m b) 0 =
    ∑ j ∈ range m, ((p * weight x j * a j) * q j + (r * weight x j) * b j) := by
  rw [StageProduct.sparseRead _ _ hm,StageProduct.sparseRead _ _ hm,
      mul_sum,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F1213
from: [I0193, F1184]
keywords: [multilinear extension, counterexample, weights]

Multiplying two separately interpolated factors can give the wrong query projection.
-/
theorem cross :
    let r : ℚ := 1/2
    LowProjection.mix r 0 1 * LowProjection.mix r 1 0 ≠
      LowProjection.mix r (0*1) (1*0) :=
  GateProjection.notSeparate

/--
id: F1214
from: [I0193, F1078]
keywords: [quadratic round, degree, sumcheck]

The simultaneous inner product on the remaining high coordinates has degree at most two per round.
-/
theorem degree (s : Finset I) (a b : I → F × F) :
    (∑ i ∈ s, LinearPlanes.line (a i) * LinearPlanes.line (b i)).natDegree ≤ 2 := by
  apply natDegree_sum_le_of_forall_le
  exact fun _ _ => LinearPlanes.product _ _

/--
id: F1215
from: [I0193, F1076]
keywords: [field evaluation, affine fold, score product]

Evaluating a sum of products of lines at the fresh coordinate gives the sum over folded pairs.
-/
theorem round (s : Finset I) (a b : I → F × F) (x : F) :
    (∑ i ∈ s, LinearPlanes.line (a i) * LinearPlanes.line (b i)).eval x =
    ∑ i ∈ s, LinearPlanes.fold2 x (a i) * LinearPlanes.fold2 x (b i) := by
  rw [eval_finset_sum]
  simp only [eval_mul,LinearPlanes.evalLine]

/--
id: F1216
from: [I0193, F0703]
keywords: [grouped-query attention, shared keys, scatter]

Queries with the same key vector can select different positions if each address correction retains its own weight.
-/
theorem selected {n : ℕ} (p : I → Fin n → Fin n) (w : I → Fin n → F)
    (a : I → F) (v : Fin n → F) (s : Finset I) :
    (∑ i ∈ s, a i * ∑ j, w i j * (v j - v (p i j))) =
      ∑ j, (∑ i ∈ s, a i * (w i j - Readback.scatter (w i) (p i) j)) * v j := by
  simp_rw [Winner.pullSwap,mul_sum]
  rw [sum_comm]
  simp only [sum_mul,mul_assoc]

noncomputable section
open Suffix Tagged Transcript
variable [Fintype F] [DecidableEq F] {n : ℕ}

/--
id: F1217
from: [I0193, F0178, F0609]
keywords: [adaptive sumcheck, quadratic discrepancy, conditional soundness]

Losing a nonzero discrepancy in n successive quadratic rounds costs at most 2n field units.
-/
theorem lostScore (h : Good F 1) (t : Messages F 1 n) (z : F) :
    bound (Q F) (n*2) (univ.filter (fun r => z ≠ 0 ∧ run t z r = 0)) := by
  let s := univ.filter (fun r => z ≠ 0 ∧ run t z r = 0)
  have c : s.card ≤ ∑ x, miss (play h t z) x := by
    calc
      _ = ∑ _ ∈ s, 1 := by simp
      _ ≤ ∑ x ∈ s, miss (play h t z) x := sum_le_sum (fun x hx =>
        lost h t z x (mem_filter.mp hx).2.1 (mem_filter.mp hx).2.2)
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => Nat.zero_le _)
  unfold bound Q
  rw [Fintype.card_fun,Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ c).trans (adaptive (play h t z))

/--
id: F1218
from: [I0193, F0534, F1191, F1217]
keywords: [adaptive sumcheck, endpoint error, conditional soundness]

Under the endpoint and later consistency guards, a false total or endpoint costs at most 2n+1 units for n quadratic rounds and two fresh coefficients.
-/
theorem risk (h : Good F 1) (t : Messages F 1 n) (z : F)
    (d : V F n → V F 2) (c : V F n → F) (s : Finset (V F n × V F 2))
    (bad : ∀ x r, (x,r) ∈ s → z ≠ 0 ∨ d x ≠ 0)
    (ends : ∀ x r, (x,r) ∈ s → d x = 0 → run t z x = 0)
    (later : ∀ x r, (x,r) ∈ s → c x + AffineBatch.form (d x) r = 0) :
    bound (Q F) (n*2+1) s := by
  refine Suffix.join s _ _ _ _ (lostScore h t z) ?_
  intro x hx
  by_cases e : d x = 0
  · have empty : sectionAt s x = ∅ := by
      refine eq_empty_iff_forall_notMem.mpr ?_
      intro r hr
      have hit := (mem_filter.mp hr).2
      exact hx (mem_filter.mpr ⟨mem_univ _,(bad x r hit).resolve_right (by simp [e]),ends x r hit e⟩)
    simp [empty,bound]
  have sub : sectionAt s x ⊆ univ.filter (fun r => c x + AffineBatch.form (d x) r = 0) :=
    fun r hr => mem_filter.mpr ⟨mem_univ _, later x r (mem_filter.mp hr).2⟩
  exact (Nat.mul_le_mul_right _ (card_le_card sub)).trans
    (GateProjection.affineLane _ _ (Or.inl e))

def old (b : ℕ) := 28 * (1 + b*2 + 32)
def now (b k : ℕ) := 3 + 2*(b+4+k)

/--
id: F1219
from: [I0193]
keywords: [Qwen3-0.6B, score reduction, memory lifetime, proof size]

The per-tree layout saves 24,368, 26,656 or 26,064 bytes of arithmetic. The largest tree holds 512 MiB of pairs versus 1,792 MiB for all long layers.
-/
theorem wire :
    old 13 = 1652 ∧ old 15 = 1764 ∧ old 17 = 1876 ∧
    (old 13 - (now 13 3 + now 13 4 + now 13 2))*16 = 24368 ∧
    (old 15 - 2*now 15 4)*16 = 26656 ∧
    (old 17 - (2*now 17 1 + 3*now 17 3))*16 = 26064 ∧
    (2*now 17 1 + 3*now 17 3 - now 17 5)*16 = 3072 ∧
    8*16*1024*128*32 = 536870912 ∧ 28*16*1024*128*32 = 1879048192 := by decide

end
end Akita.BlockScores
