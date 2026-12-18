import Akita.RepeatAxis

/-! I0760. A private prefix can carry arbitrary unnormalized
two-entry weights, including two equality factors at shared bits. -/
namespace Akita.JointCuts
open Finset PrivateCuts
open QuotientReads (weight)
variable {B F : Type*} [Field B] [Field F]

def tensor : List (F × F) → ℕ → F
  | [], _ => 1
  | w::ws, i => (if i%2=0 then w.1 else w.2) * tensor ws (i/2)

def pair : List F → List F → List (F × F)
  | x::xs, r::rs => ((1-x)*(1-r),x*r)::pair xs rs
  | _, _ => []

def advance (w : F × F) (b : F) (z : F × F) :=
  ((w.1+w.2)*z.1+w.1*b*z.2, (w.1*(1-b)+w.2*b)*z.2)

def state (e : B →+* F) (t : B) (c : ℕ) : List B → List (F × F) → F × F
  | b::bs, w::ws => advance w (e b) (state e t c bs ws)
  | bs, _ => (e (mask t bs c).1,e (mask t bs c).2)

/--
id: F5638
from: [I0760, F2561]
keywords: [tensor weight, pointwise product, equality factors, shared digits]

The product of two restrictions on the same low indices is
one tensor of unnormalized weights.
-/
theorem product (x r : List F) (len : r.length = x.length) :
    (pair x r).length = x.length ∧ ∀ i, tensor (pair x r) i = weight x i * weight r i := by
  induction x generalizing r with
  | nil =>
    cases r
    · simp [pair,tensor,weight]
    · simp at len
  | cons x xs ih =>
    cases r with
    | nil => simp at len
    | cons r rs =>
      obtain ⟨sz,eq⟩ := ih rs (by simpa using len)
      refine ⟨by simp [pair,sz],fun i => ?_⟩
      rw [pair,tensor,eq,weight,weight]
      split_ifs <;> ring

/--
id: F5639
from: [I0760, F0784, F5611, E05371]
keywords: [private threshold, unnormalized tensor, block index, prefix automaton]

A dense contraction of both base states equals one recurrence.
The high bits use the local block index. Every digit and every
pair of low weights can be arbitrary, including zero total mass.
-/
theorem replay (e : B →+* F) (t : B) (c : ℕ) (bits : List B) (ws : List (F × F))
    (len : ws.length ≤ bits.length) :
    (state e t c bits ws).1 = (∑ i ∈ range (2^ws.length),
      tensor ws i * e (mask t bits (2^ws.length*c+i)).1) ∧
    (state e t c bits ws).2 = (∑ i ∈ range (2^ws.length),
      tensor ws i * e (mask t bits (2^ws.length*c+i)).2) := by
  have evens (n : ℕ) (f : ℕ → F) :
      ∑ i ∈ range (2*n), f i = ∑ j ∈ range n, (f (2*j)+f (2*j+1)) := by
    induction n with
    | zero => simp
    | succ n hp => rw [Nat.mul_succ,sum_range_succ,sum_range_succ,hp,sum_range_succ,add_assoc]
  induction ws generalizing bits with
  | nil => cases bits <;> simp [state,tensor]
  | cons w ws ih =>
    cases bits with
    | nil => simp at len
    | cons b bs =>
      obtain ⟨lo,hi⟩ := ih bs (by simpa using len)
      simp only [state,advance,lo,hi,List.length_cons,pow_succ',evens,
        mul_sum,← sum_add_distrib]
      constructor <;> apply sum_congr rfl <;> intro i hi'
      all_goals
        rw [show 2*2^ws.length*c+2*i=2*(2^ws.length*c+i) by ring,
          show 2*2^ws.length*c+(2*i+1)=2*(2^ws.length*c+i)+1 by ring]
        have odd (n : ℕ) : (2*n+1)%2=1 := by omega
        have half (n : ℕ) : (2*n+1)/2=n := by omega
        simp [tensor,mask,step,odd,half]
        ring

/--
id: F5640
from: [I0760, F0784, F0920, F2560, F5636, F5638, F5639]
keywords: [two point terminal, transposed block, class-local prefix, key copies, owner map]

Sum a single private label at the two points of the sequential
read. Query block q, key start k and label block c may differ.
Every copy of a low index uses the same owner.
-/
theorem repeated (e : B →+* F) (t : B) (bits : List B) (x y r s : List F)
    (same : r.length = x.length) (len : x.length ≤ bits.length) (q k c m : ℕ)
    (fit : k+m ≤ 2^s.length) :
    (∑ j ∈ range m, ∑ i ∈ range (2^x.length),
      weight (r++s) (2^x.length*(k+j)+i) *
      (weight (x++y) (2^x.length*q+i) * e (mask t bits (2^x.length*c+i)).1)) =
      (AlignedRuns.pref s (k+m)-AlignedRuns.pref s k) * weight y q *
        (state e t c bits (pair x r)).1 := by
  obtain ⟨size,eq⟩ := product x r same
  have run := AlignedRuns.run r s k m fit
    (fun i => weight (x++y) (2^x.length*q+i) * e (mask t bits (2^x.length*c+i)).1)
  rw [same] at run
  rw [run,QuotientReads.dense,same,(replay e t c bits (pair x r) (size ▸ len)).1,
    size,mul_assoc]
  congr 1
  rw [mul_sum]
  refine sum_congr rfl fun i hi => ?_
  rw [mul_zero,zero_add,PackedForest.factorWeight _ _ _ _ (mem_range.mp hi),eq]
  ring

/--
id: F5641
from: [I0760, F5639, E05371]
keywords: [zero overlap, cancellation, division-free projection, counterexample]

A zero overlap need not kill even an honest Boolean prefix.
-/
theorem cancellation :
    let x : List ℚ := [2]
    let r : List ℚ := [1/3]
    AlignedRuns.overlap x r = 0 ∧
      (state (RingHom.id ℚ) 0 0 [1] (pair x r)).1 = -2/3 := by
  norm_num [AlignedRuns.overlap,state,pair,advance,mask]

end Akita.JointCuts
