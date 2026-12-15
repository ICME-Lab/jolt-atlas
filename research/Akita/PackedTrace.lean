import Akita.EarlyInput

/-! I0254. Combine several terminal reads, including a few Boolean
feature positions, in one commitment at a shared time point. -/
namespace Akita.PackedTrace
open Finset TraceInputs Transcript Suffix Tagged RowCheck
noncomputable section
variable {F I P A T U : Type*} [Field F] [Fintype I] [Fintype P] [Fintype T]
variable {n k : ℕ}

/--
id: F1649
from: [I0254, F0435]
keywords: [packed trace, multilinear interpolation, evaluation batching, aliased polynomial]

At fixed time, logical reads at distinct points of the same physical
polynomial contribute additively to one quadratic sumcheck. -/
theorem packed [DecidableEq P] (g : P → Row n → F) (owner : I → P)
    (x : I → V F n) (a : I → F) :
    (∑ i, a i * ∑ j, eqWeight (x i) j * g (owner i) j) =
      ∑ j, ∑ p, (∑ i, if owner i = p then a i * eqWeight (x i) j else 0) * g p j := by
  simp only [mul_sum, ← mul_assoc]
  rw [sum_comm]
  exact sum_congr rfl fun j _ =>
    WeightBasis.repeated univ owner (fun i => a i * eqWeight (x i) j)
      (fun p => g p j) univ (fun _ _ => mem_univ _)

/--
id: F1650
from: [I0254, F0171]
keywords: [Boolean feature, expert address, time interpolation, packed trace]

Address bits can be opened at individual Boolean feature rows while
using the same time contraction as every mixed read. -/
theorem atRow (x : Row n) (g : Row n → T → F) (w : T → F) :
    (∑ j, eqWeight (F:=F) (fun i => if x i then 1 else 0) j *
      ∑ t, w t * g j t) = ∑ t, w t * g x t := by
  simp [corner, ite_mul]

/--
id: F1651
from: [I0254]
keywords: [router padding, public mask, live rows, multilinear extension]

A public mask applied to the Boolean weights before extension makes
the live claim independent of all spare rows. -/
theorem masked (live : I → Prop) [DecidablePred live] (w x y : I → F)
    (h : ∀ i, live i → x i = y i) :
    ∑ i, (if live i then w i else 0) * x i =
      ∑ i, (if live i then w i else 0) * y i := by
  refine sum_congr rfl fun i _ => ?_
  by_cases l : live i
  · rw [h i l]
  simp [l]

/--
id: F1652
from: [I0254]
keywords: [signed limbs, arithmetic shift, centered digit, bias]

A low unsigned residue can be stored as a centered limb. The added
center is public in the affine reconstruction even for negative inputs. -/
theorem centered (x shift radius : ℤ) :
    x = (x % shift - radius) + shift * (x / shift) + radius := by
  have h := Int.emod_add_mul_ediv x shift
  rw [show (x % shift - radius) + shift * (x / shift) + radius =
    x % shift + shift * (x / shift) by ring]
  exact h.symm

variable [Fintype F] [DecidableEq F] [DecidableEq I]

/--
id: F1653
from: [I0254, F0534, F0945]
keywords: [adaptive mixture, terminal discrepancies, conditional error]

An inconsistent vector fixed before its combination costs one
additional field unit for an arbitrary adaptive continuation. -/
theorem combine [Fintype U] [DecidableEq U] {d : ℕ}
    (e : I → F) (bad : ∃ i, e i ≠ 0) (a : Finset ((I → F) × U))
    (later : ∀ t, AffineBatch.form e t ≠ 0 →
      bound (Q F) d (sectionAt a t)) :
    bound (Q F) (1+d) a := by
  obtain ⟨i,h⟩ := bad
  let loss := univ.filter (fun t => AffineBatch.form e t = 0)
  have early : bound (Q F) 1 loss := by
    apply Reciprocals.affine 0 e i h
    exact fun t ht => by rw [zero_add, (mem_filter.mp ht).2]
  exact Suffix.join a loss _ _ _ early fun t ht =>
    later t (fun eq => ht (mem_filter.mpr ⟨mem_univ _,eq⟩))

abbrev Coins (F I P : Type*) (n : ℕ) :=
  (I → F) × V F 10 × V F 10 × (P → F) × V F n

/--
id: F1654
from: [I0254, F0745, F1599, F1653]
keywords: [packed trace, fixed client, private dispatch, adaptive sumcheck, conditional risk]

For a fixed false correction or input, mix the local claims, take
ten cubic feature rounds and ten degree-ten time rounds, then mix
the terminal values and check the packed quadratic reduction. The
bridge requires a surviving discrepancy to imply an incorrect
terminal value before the second mixture. Authentic final openings
and the degree and transcript assumptions are external. -/
theorem risk [DecidableEq P] (hf : Good F 2) (ht : Good F 9) (hp : Good F 1)
    (e : I → F) (bad : ∃ i, e i ≠ 0) (a : Finset (Coins F I P n))
    (features : (I → F) → Messages F 2 10)
    (times : (I → F) → V F 10 → Messages F 9 10)
    (v : (I → F) → V F 10 → V F 10 → P → F)
    (bridge : ∀ c x t, run (times c x)
      (run (features c) (AffineBatch.form e c) x) t ≠ 0 →
      ∃ j, v c x t j ≠ 0)
    (finish : (I → F) → V F 10 → V F 10 → (P → F) → Messages F 1 n)
    (pass : ∀ z ∈ a, run (finish z.1 z.2.1 z.2.2.1 z.2.2.2.1)
      (AffineBatch.form (v z.1 z.2.1 z.2.2.1) z.2.2.2.1) z.2.2.2.2 = 0) :
    bound (Q F) (1+(30+(100+(1+n*2)))) a := by
  refine combine e bad a ?_
  intro c hc
  refine appendRisk (d:=100+(1+n*2)) hf (features c) _ hc _ ?_
  intro x hx
  refine appendRisk (d:=1+n*2) ht (times c x) _ hx _ ?_
  intro t ht'
  refine combine (v c x t) (bridge c x t ht') _ ?_
  intro b hb
  refine EmbeddingLink.transcript hp (finish c x t b) _ hb _ ?_
  intro q hq
  apply pass (c,x,t,b,q)
  unfold sectionAt at hq
  simp only [mem_filter] at hq
  exact hq.2.2.2.2

end
end Akita.PackedTrace
