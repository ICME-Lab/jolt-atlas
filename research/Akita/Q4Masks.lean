import Akita.Q4Clean
import Akita.Q4Fit

/-! I0818. The column step can price a list of explanations
for the actual gap. No explanation needs to be sent. -/
namespace Akita.Q4Masks
open Q4Field Q4Delta Q4Histogram Q4Fit Q4Question Q4Answer
  ColumnLookup Polynomial Finset Suffix
open scoped Q4Field Classical
noncomputable section
variable (v : Input)

def agrees (p : Mask) (z : E) :=
  (∀ i ∈ v.s, v.u i ∉ domain v.b → LateResidues.bins v.s v.u (weights v.w z) (v.u i)=0) ∧
  (covered v → v.m.eval z=(message v.s v.u v.w (Q4Labels.values v.b)).eval z+p.p.eval z)

/--
id: F6851
from: [I0818, F1806, F1808, F6434, F6529]
keywords: [masked cubic, prior data, histogram elimination, missing bins]

This test is completely determined before seeing the histogram.
A false claim can meet it at at most three column values.
-/
theorem few (p : Mask) (d : ¬Valid v) (s : Finset E)
    (a : ∀ z ∈ s, agrees v p z) : s.card≤3 := by
  by_cases t : covered v
  · have deg : (v.m-p.p).natDegree≤2*2-1 :=
      (natDegree_sub_le ..).trans (max_le v.cubic p.short)
    have e : (v.m-p.p).coeff 2≠∑ i ∈ v.s, ∑ j, v.w i j * Q4Labels.values v.b (v.u i) j := by
      rw [coeff_sub,p.absent,sub_zero]
      exact fun h => d ⟨t,h⟩
    apply ColumnLookup.early _ _ _ _ _ deg e s
    intro z hz
    rw [eval_sub,(a _ hz).2 t,add_sub_cancel_right]
  unfold covered at t
  push Not at t
  obtain ⟨i,hi,b⟩ := t
  exact (missed v.s v.u v.w (budget v).1 i hi s
    (fun z hz => (a z hz).1 i hi b)).trans (by decide)

structure Forecast (n : ℕ) where
  list : Finset Mask
  zero : linear 0 ∈ list
  count : list.card≤n
  price : n≤77

variable {n : ℕ} (f : Forecast n)
def bad (z : E) := ¬Valid v ∧ ∃ p ∈ f.list, agrees v p z

/--
id: F6852
from: [I0818, F6450, F6851]
keywords: [mask list, forecast, 77 cubics, simultaneous roots]

The upper price is at most 231, below the guarded late pole.
A list can be chosen independently at every fixed candidate.
-/
theorem price : 3*n≤232 ∧ ∀ s : Finset E, (∀ z ∈ s, bad v f z) → bound (Q E) (3*n) s := by
  have t := f.price
  refine ⟨by omega,?_⟩
  intro s e
  let u := fun p => s.filter (agrees v p)
  have h (p : Mask) : (u p).card≤3 := by
    by_cases c : Valid v
    · have y : s=∅ := eq_empty_of_forall_notMem fun z hz => (e z hz).1 c
      simp [u,y]
    exact few v p c _ fun z hz => (mem_filter.mp hz).2
  have a : s ⊆ f.list.biUnion u := by
    intro z hz
    obtain ⟨p,hp,g⟩ := (e z hz).2
    exact mem_biUnion.mpr ⟨p,hp,mem_filter.mpr ⟨hz,g⟩⟩
  have r : s.card≤3*n := by
    apply ((card_le_card a).trans card_biUnion_le).trans
    apply (sum_le_sum fun p _ => h p).trans
    rw [sum_const,smul_eq_mul,mul_comm]
    exact Nat.mul_le_mul_left _ f.count
  exact Nat.mul_le_mul_right _ r

def old := issue 3 (Q4Lookup.stable v → Valid v) (Q4Bridge.Boundary v)

/--
id: F6853
from: [I0818, F6528, F6530, F6852]
keywords: [earlier notes, price change, same verifier, zero polynomial]

Any lost implication of the old question is charged by
the list test. On a clean answer the prior annotations remain usable.
-/
theorem prior (z : E) (e : (old v).lost z) : bad v f z := by
  obtain ⟨st,d⟩ := Classical.not_imp.mp e.2
  refine ⟨d,linear 0,f.zero,e.1.1,?_⟩
  intro c
  rw [e.1.2 c st]
  simp [linear]

def test : Test E (3*n) where
  bad := bad v f
  notes z := Only (old v) z
  price := (price v f).2
  clean z h := by
    intro q x t
    cases t
    exact fun m => h (prior v f z m.2)

/--
id: F6854
from: [I0818, F6432, F6435, F6852, F6853]
keywords: [matched histogram, uncovered key, wrong quadratic, aggregate discrepancy]

On every clean matched path, support holds. An incorrect
coefficient then requires a gap outside every forecast.
-/
theorem necessary {z : E} {h : Lines} (a : matched v z h) (e : ¬(test v f).bad z) :
    covered v ∧ (¬Valid v → ∀ p ∈ f.list, ¬fits v z h p) := by
  have b := Q4Bridge.forget _ _ _ a.1 a.2
  have c : covered v := by
    by_contra ne
    exact e ⟨fun g => ne g.1,linear 0,f.zero,b.1,fun d => (ne d).elim⟩
  refine ⟨c,?_⟩
  intro d p hp g
  apply e
  refine ⟨d,p,hp,b.1,fun _ => ?_⟩
  rw [a.2,Q4Delta.total _ _ _ c a.1,g]

end
end Akita.Q4Masks
