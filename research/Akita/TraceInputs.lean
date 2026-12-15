import Akita.LayerGroups
import Akita.EmbeddingLink

/-! Carry an unevaluated output projection through the column rounds.
The next sumcheck has a single target, even with private dispatch.
All error estimates here are interactive and require authentic endpoints. -/
namespace Akita.TraceInputs
open Finset Polynomial Suffix Tagged Transcript LayerGroups RowCheck
noncomputable section
variable {F I U : Type*} [Field F] {m n k d : ℕ}

/--
id: F1593
from: [I0239, F0605]
keywords: [quadratic sumcheck, Lagrange coefficient, unresolved claim, missing sample]

The effect of an unknown incoming sum can be evaluated without knowing
that sum. The two sent values are those at zero and two.
-/
theorem coefficient (ok : Good F 1) (z : F) (a : V F 2) (r : F) :
    (roundPoly (k:=1) z a).eval r =
    (roundPoly (k:=1) 0 a).eval r + r*(2-r)*z := by
  let p : F[X] := X*(C 2-X)*C z
  have low : p.natDegree ≤ 2 := by
    unfold p
    apply natDegree_mul_le.trans
    rw [natDegree_C, Nat.add_zero]
    exact natDegree_mul_le.trans (by
      have h := natDegree_sub_le (C (2:F)) X
      simp only [natDegree_C,natDegree_X] at *
      omega)
  have deg : p.degree < (univ : Finset (Fin (1+2))).card := by
    refine (degree_le_natDegree).trans_lt ?_
    exact WithBot.coe_lt_coe.mpr (by simp; omega)
  have same : fill (k:=1) z 0 = fun i => p.eval (atIndex i) := by
    funext i
    fin_cases i <;> simp [atIndex,fill,p]
    ring
  have h := difference (k:=1) z 0 a a
  rw [sub_zero,sub_self,show roundPoly (k:=1) z 0 = p by
    unfold roundPoly
    rw [same]
    exact (Lagrange.eq_interpolate ok.injOn deg).symm] at h
  rw [sub_eq_iff_eq_add'.mp h]
  simp [p]

def scale : {n : ℕ} → V F n → F
  | 0, _ => 1
  | _+1, r => scale (Fin.tail r) * (r 0 * (2-r 0))

/--
id: F1594
from: [I0239, F1593]
keywords: [deferred output, common point, adaptive sumcheck, affine dependence]

Fix an adaptive tree of sent messages. The starting projection enters
the terminal claim with one public coefficient, possibly zero.
-/
theorem affine (ok : Good F 1) (t : Messages F 1 n) (z : F) (r : V F n) :
    run t z r = run t 0 r + scale r*z := by
  induction t generalizing z with
  | done => simp [run,scale]
  | step a next ih =>
    simp only [run,scale]
    rw [ih (r 0) _ (Fin.tail r), coefficient ok z, ih (r 0) ((roundPoly (k:=1) 0 a).eval (r 0))]
    ring

def delta : {n : ℕ} → Messages F k n → Messages F k n → Messages F k n
  | 0, .done, .done => .done
  | _+1, .step a s, .step b h => .step (a-b) (fun r => delta (s r) (h r))

/--
id: F1595
from: [I0239, F0605]
keywords: [sumcheck transcript, adaptive differences, common challenges]

Subtract the entire honest path from the transmitted one at the same tape.
-/
theorem subtract (s h : Messages F k n) (x y : F) (r : V F n) :
    run s x r - run h y r = run (delta s h) (x-y) r := by
  induction s generalizing x y with
  | done => cases h; rfl
  | step a next ih =>
    cases h with
    | step b more =>
      simp only [run,delta]
      rw [ih (r 0), ← eval_sub, difference]

/--
id: F1596
from: [I0239, F1594, F1595]
keywords: [local trace, model projection, residual, terminal claim]

Subtracting the local trace target from the public value computed
at starting sum zero leaves exactly the original column discrepancy.
-/
theorem residual (ok : Good F 1) (s h : Messages F 1 n) (x y : F) (r : V F n) :
    run s 0 r - (run h y r - scale r*x) = run (delta s h) (x-y) r := by
  rw [← subtract, affine ok s x]
  ring

def selector (w : Row n → F) (bits : Fin n → F[X]) :=
  ∑ j, C (w j) * ∏ i, if j i then bits i else 1 - bits i

/--
id: F1597
from: [I0239, F0171]
keywords: [expert selection, Boolean address, multilinear extension]

The polynomial in the address bits reads an arbitrary coefficient
from the correct expert on every authentic Boolean row.
-/
theorem dispatch (w : Row n → F) (bits : Fin n → F[X]) (x : F) (j : Row n)
    (h : ∀ i, (bits i).eval x = if j i then 1 else 0) :
    (selector w bits).eval x = w j := by
  have eq (k : Row n) :
      (∏ i, (if k i then bits i else 1 - bits i).eval x) =
      eqWeight (F:=F) (fun i => if j i then 1 else 0) k := by
    apply prod_congr rfl
    intro i _
    cases he : k i <;> simp [h]
  simp only [selector,eval_finset_sum,eval_mul,eval_C,eval_prod,eq,corner]
  simp [mul_ite]

/--
id: F1598
from: [I0239]
keywords: [routed expert, per-variable degree, multilinear address, product sumcheck]

An arbitrary table on n bits, a time factor and the two down factors
have degree at most n+3 on any one time coordinate.
-/
theorem routeDegree (w : Row n → F) (bits : Fin n → F[X]) (b s u : F[X])
    (db : b.natDegree ≤ 1) (ds : s.natDegree ≤ 1) (du : u.natDegree ≤ 1)
    (h : ∀ i, (bits i).natDegree ≤ 1) :
    (selector w bits * b * s * u).natDegree ≤ n+3 := by
  have bound : (selector w bits).natDegree ≤ n := by
    apply natDegree_sum_le_of_forall_le
    intro j _
    refine (natDegree_C_mul_le _ _).trans ((natDegree_prod_le _ _).trans ?_)
    calc
      _ ≤ ∑ _ : Fin n, 1 := by
        refine sum_le_sum fun i _ => ?_
        split
        · exact h i
        exact (natDegree_sub_le _ _).trans (max_le (by simp) (h i))
      _ = n := by simp
  have h1 : (selector w bits * b).natDegree ≤ n + 1 :=
    natDegree_mul_le.trans (Nat.add_le_add bound db)
  have h2 : (selector w bits * b * s).natDegree ≤ n + 2 :=
    natDegree_mul_le.trans (by omega)
  exact natDegree_mul_le.trans (by omega)

variable [Fintype F] [DecidableEq F]

/--
id: F1599
from: [I0239, F0534, F0745]
keywords: [conditional risk, sumcheck continuation, adaptive challenges]

Append any test whose conditional bound holds for nonzero discrepancies.
-/
theorem appendRisk [Fintype U] [DecidableEq U] (ok : Good F k) (t : Messages F k n)
    (z : F) (nz : z ≠ 0) (a : Finset (V F n × U))
    (later : ∀ r, run t z r ≠ 0 → bound (Q F) d (sectionAt a r)) :
    bound (Q F) (n*(k+1)+d) a := by
  let bad := univ.filter (fun r => run t z r = 0)
  exact Suffix.join a bad _ _ _ (EmbeddingLink.transcript ok t z nz bad
    (fun r hr => (mem_filter.mp hr).2)) (fun r hr =>
      later r (fun e => hr (mem_filter.mpr ⟨mem_univ _,e⟩)))

variable [Fintype I] [DecidableEq I]
abbrev Tape (F I : Type*) (m n k : ℕ) :=
  Tags F I m n × V F k × V F 10 × V F 10

/--
id: F1600
from: [I0239, F0534, F0614, F0745, F1589, F1596, F1599]
keywords: [trace input, routed expert, conditional soundness, adaptive sumcheck, fixed slot]

With honest terminal reads, at most 24 residual variables and 20 column
rounds, the two local passes bring the total to 196 field units. The
last two trees describe differences from correct messages, with full
dependence on the preceding challenges.
-/
theorem risk (hc : Good F 1) (hf : Good F 2) (ht : Good F 9)
    (t : I → Fin m → Table n F) (small : ∀ i j, (t i j).arity ≤ 24)
    (bad : ∃ i, Entry.wrong (t i)) (col : k ≤ 20)
    (s h : Tags F I m n → Messages F 1 k) (x y : Tags F I m n → F)
    (start : ∀ a, x a - y a = value t a)
    (feat : Tags F I m n → V F k → Messages F 2 10)
    (time : Tags F I m n → V F k → V F 10 → Messages F 9 10)
    (a : Finset (Tape F I m n k))
    (ok : ∀ r ∈ a, run (time r.1 r.2.1 r.2.2.1)
      (run (feat r.1 r.2.1) (run (s r.1) 0 r.2.1 -
       (run (h r.1) (y r.1) r.2.1 - scale r.2.1*x r.1)) r.2.2.1) r.2.2.2 = 0) :
    bound (Q F) 196 a := by
  refine Entry.weaker (Suffix.join a _ _ _ (k*2+(10*3+10*10)) (tags t small bad) ?_) (by omega)
  intro z hz
  have nz : x z - y z ≠ 0 := by
    rw [start]
    exact fun e => hz (mem_filter.mpr ⟨mem_univ _,e⟩)
  refine appendRisk hc (delta (s z) (h z)) _ nz _ ?_
  intro r nr
  refine appendRisk hf (feat z r) _ nr _ ?_
  intro v nv
  refine EmbeddingLink.transcript ht (time z r v) _ nv _ ?_
  intro w hw
  have g := ok (z,r,v,w) (by simpa only [sectionAt,mem_filter,mem_univ,true_and] using hw)
  rw [residual hc] at g
  exact g
end
end Akita.TraceInputs
