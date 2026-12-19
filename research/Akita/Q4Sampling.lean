import Akita.Q4NormBound

/-! I0811. E1 and E2 accounting. A raw stream item is one
130-bit integer. Its live codes enumerate the chosen sparse
family exactly once. The operator filter applies inside it. -/
namespace Akita.Q4Sampling
open Q4Folds
set_option exponentiation.threshold 2048
noncomputable section

def size := 2^130
def limit := 512
def peak := 1152

/--
id: F6705
from: [I0811, F6595, F6694]
keywords: [sparse family, exact enumeration, rejection, uniform source]

Both enumerations fit. For a subset with at least 2^128 members, a stream item succeeds with probability at least 1/4.
Appendix H supplies this hypothesis for the filtered case.
-/
theorem rawSize :
    small≤size ∧ large≤size ∧
    ∀ n : ℕ, 2^128≤n → (size:ℝ)/4≤n := by
  refine ⟨by decide,by decide,fun n h => ?_⟩
  rw [div_le_iff₀ (by norm_num)]
  exact_mod_cast (show size≤n*4 by
    exact le_trans (by decide : size≤2^128*4) (Nat.mul_le_mul_right _ h))

/--
id: F6706
from: [I0811, F6705]
keywords: [draw limit, conditional sampler, independent stream, exhaustion]

The failure probability on a single indexed key is below
2 to the minus 212. Abort is a possible stream outcome.
-/
theorem exhaust (α : ℝ) (lo : 1/4≤α) (hi : α≤1) :
    (1-α)^limit * 2^212≤1 := by
  have a : 0≤1-α := by linarith
  have b : 1-α≤(3:ℝ)/4 := by linarith
  refine le_trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ a b limit)
    (by positivity : (0:ℝ)≤2^212)) ?_
  rw [div_pow,div_mul_eq_mul_div,div_le_iff₀ (by positivity),one_mul]
  exact_mod_cast (show 3^limit*2^212≤(4:ℕ)^limit by decide)

/--
id: F6707
from: [I0811, F6596, F6698, F6706]
keywords: [conditional tape cost, expected draws, largest round, Lemma 10.2]

One term in (198) is bounded by 513. A single trial over all
blocks has failure probability at most 2 to the minus 201
from exhaustion alone, without treating that as a soundness loss.
-/
theorem tape (α : ℝ) (lo : 1/4≤α) (hi : α≤1) :
    0<1-(1-α)^limit ∧ (limit:ℝ)/(1-(1-α)^limit)≤513 ∧
    (blocks.sum:ℝ)*(1-α)^limit*2^201≤1 := by
  have e := exhaust α lo hi
  norm_num [show blocks.sum=1595 from shape.1] at e ⊢
  have h : 0<1-(1-α)^limit := by linarith
  refine ⟨sub_pos.mp h,?_,by linarith⟩
  rw [div_le_iff₀ h]
  rw [show (limit:ℝ)=512 by norm_num [limit]]
  linarith

/--
id: F6708
from: [I0811, F6596, F6694, F6707]
keywords: [indexed cost, seven checkpoints, exact expected simulation bound]

Each extraction round has its own set of coordinates. This
bound on the maximum in (198) also works for different
acceptance bounds at different coordinates.
-/
theorem work (n : ℕ) (v : n ∈ blocks) (f : Fin n → ℝ)
    (a : ∀ i, 1/4≤f i) (b : ∀ i, f i≤1) :
    (∑ i, (limit:ℝ)/(1-(1-f i)^limit))≤590976 := by
  have e : n≤peak := by
    have u : blocks.all (fun j => decide (j≤peak))=true := by decide
    exact of_decide_eq_true (List.all_eq_true.mp u n v)
  refine le_trans (Finset.sum_le_sum (s:=Finset.univ) fun i _ =>
    (tape _ (a i) (b i)).2.1) ?_
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
  exact_mod_cast (show n*513≤590976 from (Nat.mul_le_mul_right _ e).trans (by decide))

end
end Akita.Q4Sampling
