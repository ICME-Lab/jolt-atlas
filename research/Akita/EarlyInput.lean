import Akita.Reunite

/-! I0253. Transfer the pending input query to the live layer. Only a
scalar for each distinct input and the Boolean rows of a public matrix
projection are needed by the second reduction. -/
namespace Akita.EarlyInput
open Finset TraceInputs Transcript Suffix Tagged RowCheck
noncomputable section
variable {F I K J T B : Type*} [Field F] [Fintype I] [Fintype K] [Fintype J]

/--
id: F1644
from: [I0253]
keywords: [row contraction, early column, commutation, aliased inputs]

Input types need not be distinct. A weighted sum of matrix pieces
evaluated in columns can instead start the common proof on their
column projections evaluated at all Boolean rows. -/
theorem transpose (a : I → F) (b : K → F) (x : T → F) (src : J → T)
    (tag : J → F) (w : J → I → K → F) :
    (∑ j, tag j * (∑ k, b k * ∑ i, a i * w j i k) * x (src j)) =
    ∑ i, a i * ∑ j, tag j * x (src j) * ∑ k, b k * w j i k := by
  simp only [mul_sum, sum_mul]
  rw [sum_comm (s := (univ : Finset I))]
  refine sum_congr rfl fun j _ => ?_
  rw [sum_comm (s := (univ : Finset K))]
  exact sum_congr rfl fun i _ => sum_congr rfl fun k _ => by ring

/--
id: F1645
from: [I0253]
keywords: [slab overlap, low feature, model input, relative address]

The slab offset and relative slab may use different permutations.
Only the low feature coordinate has to be preserved. The right side
uses the common low overlap once for the entire segment. -/
theorem overlap (r a : I → F) (w b : K → F) (c : F) :
    (∑ k, ∑ i, (r i * w k) * (c * (a i * b k))) =
    c * (∑ i, r i * a i) * ∑ k, w k * b k := by
  rw [mul_sum]
  refine sum_congr rfl fun k _ => ?_
  rw [mul_sum, sum_mul]
  exact sum_congr rfl fun i _ => by ring

/--
id: F1646
from: [I0253]
keywords: [expert address, relative feature, selection mask, factorization]

At a Boolean time the selected expert is independent of the high
feature block. An expert-first relative address therefore separates
its weight from the full feature contraction. -/
theorem dispatched [Fintype T] [DecidableEq J] (e : T → J) (u : J → F) (b : T → F)
    (a : I → F) (w : K → F) (x : T → K → I → F) :
    (∑ j, ∑ k, ∑ i, (u j * w k * a i) *
      ∑ t, b t * (if e t = j then x t k i else 0)) =
    ∑ t, (b t * u (e t)) * ∑ k, w k * ∑ i, a i * x t k i := by
  simp only [mul_sum]
  rw [sum_comm (s := (univ : Finset T))]
  conv_rhs =>
    arg 2
    ext k
    rw [sum_comm (s := (univ : Finset T))]
  rw [sum_comm (s := (univ : Finset J))]
  refine sum_congr rfl fun k _ => ?_
  rw [sum_comm (s := (univ : Finset J))]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm (s := (univ : Finset J))]
  refine sum_congr rfl fun t _ => ?_
  simp only [mul_ite, mul_zero, sum_ite_eq, mem_univ, if_true]
  ring

/--
id: F1647
from: [I0253]
keywords: [expert order, slab permutation, tensor address, mixed radix]

Recover the same expert and high feature block from either order
including widths of five slabs which do not divide a family. -/
theorem address (e j width : ℕ) (he : e < 128) (hj : j < width) :
    (e*width+j)/width=e ∧ (e*width+j)%width=j ∧
      (128*j+e)/128=j ∧ (128*j+e)%128=e := by
  have hw : 0 < width := by omega
  rw [Nat.mul_comm e, Nat.mul_add_div hw, Nat.div_eq_of_lt hj,
      Nat.mul_add_mod, Nat.mod_eq_of_lt hj, Nat.mul_add_div (by decide : 0<128),
      Nat.div_eq_of_lt he, Nat.mul_add_mod, Nat.mod_eq_of_lt he]
  simp

variable [Fintype F] [DecidableEq F] [Fintype B] [DecidableEq B]

/--
id: F1648
from: [I0253, F1599, F1642]
keywords: [early column, conditional risk, delayed mixture, adaptive continuation]

Fix an incorrect entering local claim. Any surviving discrepancy in
its comparison must remain a coordinate of the final mixture. For
true input evaluations, valid quadratic messages and an authentic
model opening, the seven, fourteen and at most twenty local rounds
add at most 82 to the later 69 field units. -/
theorem risk {n : ℕ} (hn : n ≤ 41) (ok : Good F 1) (z : F) (ne : z ≠ 0)
    (localTree : Messages F 1 n) (b : B) (e : V F n → B → F)
    (keep : ∀ v, e v b = run localTree z v) (a : Finset (V F n × Reunite.Coins F B))
    (rows : V F n → (B → F) → Messages F 1 14)
    (cols : V F n → (B → F) → V F 14 → Messages F 1 20)
    (pass : ∀ t ∈ a, run (cols t.1 t.2.1 t.2.2.1)
       (run (rows t.1 t.2.1) (AffineBatch.form (e t.1) t.2.1) t.2.2.1) t.2.2.2 = 0) :
    bound (Q F) 151 a := by
  classical
  have small : bound (Q F) (n*2+69) a := by
    refine appendRisk (d:=69) ok localTree _ ne _ ?_
    intro v nv
    refine Reunite.common ok (e v) ⟨b,by rw [keep]; exact nv⟩ _ (rows v) (cols v) ?_
    intro t ht
    apply pass (v,t)
    unfold sectionAt at ht
    simp only [mem_filter] at ht
    exact ht.2
  exact le_trans small (Nat.mul_le_mul_right _ (by omega : n*2+69 ≤ 151))

end
end Akita.EarlyInput
