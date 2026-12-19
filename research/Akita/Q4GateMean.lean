import Akita.Q4Issued

/-! I0815. Sum the per-nonce comparison before taking the
maximum over the outer prover's budget. -/
namespace Akita.Q4GateMean
open Q4Guarded Q4Bundle Q4Issued Finset
open scoped Classical
noncomputable section
variable {Ω K R : Type} (z : Ω ≃ R × (K → Work)) (t : R → Trace K) (l : K → Level)

def ok (x : Ω) (i : K) := (z x).2 i ∈ pass (bits (l i))
def live (x : Ω) := (probe z t x).filter (ok z l x)
def bill (x : Ω) := ∑ i ∈ live z t l x, width (l i)

variable [Fintype K]

/--
id: F6787
from: [I0815, F6781, F6783, F6785]
keywords: [live nonce, repeated reads, indicator, full width]

Even if the author learns only a few components, budget
the entire block family as soon as the work word passes.
-/
theorem sum (x : Ω) :
    bill z t l x=∑ i, if i ∈ probe z t x then units (l i) ((draw z i).get x) else 0 := by
  rw [← sum_filter,filter_mem_eq_inter,univ_inter,bill,live,sum_filter]
  refine sum_congr rfl fun i _ => ?_
  unfold ok units
  by_cases a : (z x).2 i ∈ pass (bits (l i))
  · rw [if_pos a,if_pos (show (draw z i).get x ∈ pass (bits (l i)) from a)]
  rw [if_neg a,if_neg (show (draw z i).get x ∉ pass (bits (l i)) from a)]

variable [Fintype Ω]

/--
id: F6788
from: [I0815, F6784, F6786, F6787]
keywords: [adaptive products, arbitrary nonce count, vector work, coordinate charges]

The expected count is taken before any choice of a successful
packet. In particular it includes failed final statements.
-/
theorem aggregate :
    8*(∑ x, bill z t l x)≤13*∑ x, (probe z t x).card := by
  have u (x : Ω) : (probe z t x).card=∑ i, if i ∈ probe z t x then 1 else 0 := by
    rw [← sum_filter,filter_mem_eq_inter,univ_inter,sum_const,smul_eq_mul,mul_one]
  simp_rw [sum z t l,u]
  rw [sum_comm,mul_sum,sum_comm (s:=univ) (t:=univ) (f:=fun x i =>
    if i ∈ probe z t x then 1 else (0:ℕ)),mul_sum]
  apply sum_le_sum
  intro i _
  have a := visited (fun x => i ∈ probe z t x) (l i) (draw z i) (stable z t i)
  have c (x : Ω) (n : ℕ) : @ite ℕ (i ∈ probe z t x) (Classical.propDecidable _) n 0=
      if i ∈ probe z t x then n else 0 := by
    by_cases e : i ∈ probe z t x <;> simp only [e,if_true,if_false]
  simp only [c] at a
  exact a

end
end Akita.Q4GateMean
