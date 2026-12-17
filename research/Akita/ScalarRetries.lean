import Akita.OnlineRetries

/-! I0605. A scalar interpolation node in an independent future
experiment. A trial may contain the entire prover and verifier,
including the randomized continuation that certifies the child. -/
namespace Akita.ScalarRetries
open Finset OnlineRetries
noncomputable section
variable {X A : Type*} [DecidableEq A] {n : ℕ}
variable (val : X → A) (ok : X → Bool) (k : ℕ)

def useSlot (s : Finset A) (x : X) : ℕ :=
  if s.card < k ∧ ok x = true ∧ val x ∉ s then 1 else 0

def addSlot (s : Finset A) (x : X) :=
  if useSlot val ok k s x = 1 then insert (val x) s else s

def left (k : ℕ) (s : Finset A) := k - s.card

def seen (y : Fin n → X) (t : ℕ) : Finset A :=
  path (addSlot val ok k) ∅ y t

/--
id: F4051
from: [I0605]
keywords: [interpolation, distinct responses, stopping, potential]

Each admitted slot consumes one place. The original gate can only
close, since saturation and an earlier occurrence are permanent.
-/
theorem gates (s : Finset A) (y x : X) :
    useSlot val ok k s y + left k (addSlot val ok k s y) ≤ left k s ∧
    useSlot val ok k (addSlot val ok k s y) x ≤ useSlot val ok k s x := by
  have inc : s ⊆ addSlot val ok k s y := by
    unfold addSlot
    split
    · exact subset_insert _ _
    · exact Subset.rfl
  constructor
  · unfold addSlot left useSlot
    by_cases h : s.card < k ∧ ok y = true ∧ val y ∉ s
    · simp only [if_pos h,↓reduceIte,card_insert_of_notMem h.2.2]
      omega
    · simp [h]
  · unfold useSlot
    split
    · next h =>
        rw [if_pos ⟨lt_of_le_of_lt (card_le_card inc) h.1,h.2.1,fun h' => h.2.2 (inc h')⟩]
    · exact Nat.zero_le _

/--
id: F4052
from: [I0605]
keywords: [prefix, successful child, source, extraction, interpolation]

Every retained value is witnessed by an earlier certified trial
that advanced the state. No fabricated child is counted.
-/
theorem retained (y : Fin n → X) (t : ℕ) :
    (seen val ok k y t).card ≤ k ∧
    ∀ a ∈ seen val ok k y t, ∃ i : Fin n, i.val < t ∧ ok (y i) = true ∧ val (y i) = a ∧
      useSlot val ok k (seen val ok k y i) (y i) = 1 := by
  induction t with
  | zero => simp [seen,path]
  | succ j ih =>
    have old (a : A) (ha : a ∈ seen val ok k y j) :
        ∃ i : Fin n, i.val < j+1 ∧ ok (y i) = true ∧ val (y i) = a ∧
          useSlot val ok k (seen val ok k y i) (y i) = 1 := by
      obtain ⟨i,lt,hi⟩ := ih.2 a ha
      exact ⟨i,by omega,hi⟩
    unfold seen
    rw [path]
    split
    · next h =>
        let i : Fin n := ⟨j,h⟩
        change (addSlot val ok k (seen val ok k y j) (y i)).card ≤ k ∧
          ∀ a ∈ addSlot val ok k (seen val ok k y j) (y i), _
        unfold addSlot
        split
        · next hm =>
            have cond : (seen val ok k y j).card < k ∧ ok (y i) = true ∧
                val (y i) ∉ seen val ok k y j := by simpa [useSlot] using hm
            rw [card_insert_of_notMem cond.2.2]
            refine ⟨cond.1, fun a ha => ?_⟩
            rcases mem_insert.mp ha with e|e
            · exact ⟨i,Nat.lt_succ_self _,cond.2.1,e.symm,hm⟩
            · exact old a e
        · exact ⟨ih.1,old⟩
    · exact ⟨ih.1,old⟩

def admits (x : X) (y : Fin n → X) : Prop :=
  ∃ s : Finset A, s.card = k ∧ val x ∉ s ∧ ∀ a ∈ s,
    ∃ i : Fin n, ok (y i) = true ∧ val (y i) = a ∧
      useSlot val ok k (seen val ok k y i) x = 1

/--
id: F4053
from: [I0605, F4052]
keywords: [successful child, interpolation, paid match, finite cap]

Outside a final match or an unresolved original gate, a qualifying
original has k distinct other qualifying labels. Each came from an
actual paid trial before the first stop, not a later virtual retry.
-/
theorem alternatives (x : X) (y : Fin n → X) (hx : ok x = true)
    (miss : val x ∉ seen val ok k y n)
    (done : useSlot val ok k (seen val ok k y n) x = 0) :
    admits val ok k x y := by
  have inc : Monotone (seen val ok k y) := by
    apply monotone_nat_of_le_succ
    intro j
    unfold seen
    rw [path]
    split
    · unfold addSlot
      split
      · exact subset_insert _ _
      · exact le_rfl
    · exact le_rfl
  obtain ⟨bound,children⟩ := retained val ok k y n
  refine ⟨_,le_antisymm bound (le_of_not_gt fun lt => ?_),miss,fun a ha => ?_⟩
  · simp [useSlot,lt,hx,miss] at done
  obtain ⟨i,hi,valid,rfl,advance⟩ := children a ha
  have c : (seen val ok k y i).card < k ∧ ok (y i) = true ∧
      val (y i) ∉ seen val ok k y i := by simpa [useSlot] using advance
  have e : val x ∉ seen val ok k y i := fun h => miss (inc hi.le h)
  exact ⟨i,valid,rfl,by simp [useSlot,c.1,hx,e]⟩

section Count
variable [Fintype X]

/--
id: F4054
from: [I0605, F4047, F4048, F4051]
keywords: [conditional costs, cap, successful resampling, interpolation]

For a node that needs k alternatives, the extra weighted cost
is at most k unconditional trials. The terminal live probability
times the horizon is also at most k.
-/
theorem expense (n : ℕ) (cost : X → ℕ) :
    (∑ u : Tape X n, work (addSlot val ok k) ∅ (useSlot val ok k) cost u) ≤
      k * (∑ u : Tape X n, cost u.1) ∧
    n * (∑ u : Tape X n, useSlot val ok k (seen val ok k u.2 n) u.1) ≤
      k * Fintype.card (Tape X n) := by
  have dec := fun s y => (gates val ok k s y y).1
  have mono := fun s y x => (gates val ok k s y x).2
  constructor
  · simpa only [left,card_empty,Nat.sub_zero] using
      budget (addSlot val ok k) ∅ (useSlot val ok k) n (left k) dec cost
  · simpa only [left,card_empty,Nat.sub_zero,seen] using
      OnlineRetries.timeout (addSlot val ok k) ∅ (useSlot val ok k) n (left k) dec mono

def hit (s : Finset A) (x : X) : ℕ := if val x ∈ s then 1 else 0

/--
id: F4055
from: [I0605]
keywords: [fixed auxiliary randomness, uniform challenge, address price, retained set]

Every fixed retained set costs its cardinality, using a point-mass
bound alone. The trial's success predicate can depend on everything
in that trial, including the challenge being priced.
-/
theorem fixedSet {q : ℕ} (uniform : ∀ a, (univ.filter fun x => val x = a).card * q ≤
    Fintype.card X) (s : Finset A) :
    (∑ x, hit val s x) * q ≤ s.card * Fintype.card X := by
  have e (x : X) : hit val s x = ∑ a ∈ s, if val x = a then 1 else 0 := by
    simp [hit]
  simp_rw [e]
  rw [sum_comm,sum_mul]
  calc
    _ ≤ ∑ _a ∈ s, Fintype.card X := by
      refine sum_le_sum fun a _ => ?_
      simpa only [card_filter] using uniform a
    _ = _ := by simp

/--
id: F4056
from: [I0605, F4052, F4055]
keywords: [online event, interpolation, independent future, query budget]

Even disclosing the entire independent auxiliary tape first, the
terminal match costs at most k field units at this one owner.
-/
theorem matchPrice (n : ℕ) {q : ℕ} (uniform : ∀ a,
    (univ.filter fun x => val x = a).card * q ≤ Fintype.card X) :
    (∑ u : Tape X n, hit val (seen val ok k u.2 n) u.1) * q ≤
      k * Fintype.card (Tape X n) := by
  rw [Fintype.sum_prod_type,sum_comm,sum_mul]
  calc
    _ ≤ ∑ _y : Fin n → X, k * Fintype.card X := by
      refine sum_le_sum fun y _ => ?_
      exact (fixedSet val uniform _).trans (Nat.mul_le_mul_right _ (retained val ok k y n).1)
    _ = _ := by simp [Tape,Fintype.card_prod,mul_assoc,mul_comm]

open scoped Classical in
/--
id: F4057
from: [I0605, F4053, F4054, F4056]
keywords: [interpolation, extraction failure, finite horizon, knowledge error]

If the original continuation qualified but lacks k alternatives,
the finite error bound is k/q plus k/n for positive denominators.
Only the first term is a predictable online challenge event.
-/
theorem unresolved (n : ℕ) {q : ℕ} (uniform : ∀ a,
    (univ.filter fun x => val x = a).card * q ≤ Fintype.card X) :
    (∑ u : Tape X n, if ok u.1 = true ∧ ¬admits val ok k u.1 u.2 then 1 else 0) * q * n ≤
    (k*n + k*q) * Fintype.card (Tape X n) := by
  let a := fun u : Tape X n => hit val (seen val ok k u.2 n) u.1
  let b := fun u : Tape X n => useSlot val ok k (seen val ok k u.2 n) u.1
  have m : (∑ u, a u) * q ≤ k * Fintype.card (Tape X n) := matchPrice val ok k n uniform
  have t : n * (∑ u, b u) ≤ k * Fintype.card (Tape X n) :=
    (expense val ok k n (fun _ => 1)).2
  have part (u : Tape X n) :
      (if ok u.1 = true ∧ ¬admits val ok k u.1 u.2 then 1 else 0) ≤ a u + b u := by
    split
    · next h =>
        by_cases e : val u.1 ∈ seen val ok k u.2 n
        · simp [a,hit,e]
        · have alive : b u ≠ 0 := fun z => h.2 (alternatives val ok k u.1 u.2 h.1 e z)
          omega
    · exact Nat.zero_le _
  have l := sum_le_sum (s:=univ) fun u _ => part u
  rw [sum_add_distrib] at l
  refine (Nat.mul_le_mul_right n (Nat.mul_le_mul_right q l)).trans ?_
  calc
    _ = ((∑ u, a u) * q) * n + (n * (∑ u, b u)) * q := by ring
    _ ≤ _ := (Nat.add_le_add (Nat.mul_le_mul_right n m) (Nat.mul_le_mul_right q t)).trans
      (le_of_eq (by ring))

end Count
end
end Akita.ScalarRetries
