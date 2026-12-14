import Akita.WeightedRound
import Alg.SumCheck

/- Use the pinned FlashProve build without importing it into the graph.
The same bound applies to a first message with d fixed by a previous pair. -/
namespace WeightedCheck
open Akita.WeightedRound

variable {K ι : Type*} [Field K]

noncomputable def form (x : K) : Alg.RoundFormat K (fun b => if b then x else 1-x) 2 where
  cClaim _ := 1
  cMsg t := ![t-x, t*(t-1)]
  scalars p := ![p.eval 1-p.eval 0, p.coeff 2]
  sound s m := by
    refine ⟨wire x s (m 0) (m 1), degreeBound .., functional .., fun t => ?_⟩
    rw [evalWire]
    simp [Fin.sum_univ_two, update, add_assoc]
  complete p hp t := by
    simpa [Fin.sum_univ_two, Alg.lam, update, add_assoc] using complete x t p hp

variable [DecidableEq ι] {d : ι → ℕ} {g : (ι → K) → K}

theorem agreement (hg : Alg.DegLE d g) (ρ : ι → K) (i : ι) (rest : List ι)
    (z : ι → K) (h : d i ≤ 2) (t : K) :
    let p := Alg.roundPoly hg (Alg.eqW ρ) i rest z
    update (ρ i) (Alg.sumOutL (Alg.eqW ρ) (i :: rest) g z)
      (p.eval 1-p.eval 0) (p.coeff 2) t =
    Alg.sumOutL (Alg.eqW ρ) rest g (Function.update z i t) := by
  simpa [Alg.RoundFormat.next, form, Fin.sum_univ_two, update, add_assoc] using
    Alg.RoundFormat.next_roundPoly hg (Alg.eqW ρ) i rest z h (form (ρ i)) rfl t

theorem wrong [Finite K] (hg : Alg.DegLE d g) (ρ : ι → K) (i : ι) (rest : List ι)
    (z : ι → K) (h : d i ≤ 2) (s u k : K) :
    Nat.card {t : K // Alg.BadRound (Alg.eqW ρ) g i rest z s (update (ρ i) s u k) t} ≤ 2 := by
  have eq : (form (ρ i)).next s ![u,k] = update (ρ i) s u k := by
    funext t
    simp [Alg.RoundFormat.next, form, Fin.sum_univ_two, update, add_assoc]
  rw [← eq]
  exact Alg.RoundFormat.count_bad_le hg (Alg.eqW ρ) i rest z h (form (ρ i)) s ![u,k]

#print axioms form
#print axioms agreement
#print axioms wrong
end WeightedCheck
