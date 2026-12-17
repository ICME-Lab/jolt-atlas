import Akita.TwoOwners

/-! I0605. An entire trial includes all coins of the continuation.
The first coordinate is the actual execution. The optional extra
trials are sampled independently given the history immediately before
that execution. Failed and expensive continuations can be correlated. -/
namespace Akita.OnlineRetries
open Finset
noncomputable section
variable {X S : Type*} {n : ℕ}

section Equality
variable [Fintype X] [DecidableEq X]

/--
id: F4043
from: [I0605]
keywords: [two hits, disclosure, equality, conditional probability]

Small fibers after fixing the other random coordinate may describe
the same event twice. The joint count here is q rather than one.
-/
theorem diagonal (h : 1 < Fintype.card X) :
    (∀ x : X, (univ.filter (fun y => x = y)).card = 1 ∧
      (univ.filter (fun y => y = x)).card = 1) ∧
    (univ.filter (fun w : X × X => w.1 = w.2 ∧ w.2 = w.1)).card = Fintype.card X ∧
    Fintype.card (X × X) < Fintype.card X * Fintype.card X * Fintype.card X := by
  have a : univ.filter (fun w : X × X => w.1 = w.2 ∧ w.2 = w.1) =
      univ.image (fun x : X => (x,x)) := by
    ext ⟨x,y⟩
    simp [eq_comm]
  refine ⟨fun x => ?_,?_,?_⟩
  · have p : univ.filter (fun y => x = y) = ({x} : Finset X) := by ext; simp [eq_comm]
    have q : univ.filter (fun y => y = x) = ({x} : Finset X) := by ext; simp
    simp only [p,q,card_singleton,and_self]
  · rw [a,card_image_of_injective _ (fun _ _ e => congrArg Prod.fst e),card_univ]
  · rw [Fintype.card_prod]
    have hp := Nat.lt_trans Nat.zero_lt_one h
    simpa using Nat.mul_lt_mul_of_pos_left h (Nat.mul_pos hp hp)
end Equality

abbrev Tape (X : Type*) (n : ℕ) := X × (Fin n → X)

def path (step : S → X → S) (init : S) (u : Fin n → X) : ℕ → S
  | 0 => init
  | i+1 => if h : i < n then step (path step init u i) (u ⟨i,h⟩) else path step init u i

def change (i : Fin n) (u : Tape X n) : Tape X n :=
  (u.2 i, fun j => if j = i then u.1 else u.2 j)

private lemma twice (i : Fin n) : Function.Involutive (change (X:=X) i) := by
  intro u
  refine Prod.ext (by simp [change]) ?_
  funext j
  by_cases e : j = i <;> simp [change,e]

variable (step : S → X → S) (init : S) (live : S → X → ℕ)

/--
id: F4044
from: [I0605]
keywords: [replay, adaptive state, independent slot, prefix]

Exchanging the distinguished trial with a fresh slot cannot change
any state seen through the beginning of that slot.
-/
theorem prior (i : Fin n) (u : Tape X n) (t : ℕ) (ht : t ≤ i.val) :
    path step init (change i u).2 t = path step init u.2 t := by
  induction t with
  | zero => rfl
  | succ j ih =>
    have lt : j < n := by omega
    have ne : (⟨j,lt⟩ : Fin n) ≠ i := fun e => by
      have := congrArg Fin.val e
      simp at this
      omega
    simp only [path, dif_pos lt,ih (by omega)]
    simp [change,ne]

/--
id: F4045
from: [I0605, F4044]
keywords: [finite exchangeability, weighted retries, adaptive selection, stopping time]

At each fresh slot the amount of original gate times replay cost
has the same sum as replay gate times original cost. Costs may be
functions of the complete trial including its outcome.
-/
theorem exchange [Fintype X] (i : Fin n) (cost : X → ℕ) :
    (∑ u : Tape X n, live (path step init u.2 i) u.1 * cost (u.2 i)) =
      ∑ u : Tape X n, live (path step init u.2 i) (u.2 i) * cost u.1 := by
  let e := Function.Involutive.toPerm _ (twice (X:=X) i)
  refine Fintype.sum_equiv e _ _ fun u => ?_
  change _ = live (path step init (change i u).2 i) ((change i u).2 i) * cost (change i u).1
  rw [prior step init i u _ le_rfl]
  simp [change]

/--
id: F4046
from: [I0605]
keywords: [potential, cap, telescoping, successful continuations]

The total number of advances on any auxiliary tape is bounded by
the initial potential, including tapes with no successful continuation.
-/
theorem advances (remain : S → ℕ)
    (debit : ∀ s x, live s x + remain (step s x) ≤ remain s) (u : Fin n → X) :
    (∑ i : Fin n, live (path step init u i) (u i)) ≤ remain init := by
  let g := fun i : Fin n => live (path step init u i) (u i)
  have inv (j : ℕ) (hj : j ≤ n) :
      (∑ i ∈ range j, if h : i < n then g ⟨i,h⟩ else 0) + remain (path step init u j) ≤
        remain init := by
    induction j with
    | zero => simp [path]
    | succ j ih =>
      have lt : j < n := hj
      rw [sum_range_succ,dif_pos lt,path,dif_pos lt,add_assoc]
      exact (Nat.add_le_add_left (debit _ _) _).trans (ih (by omega))
  rw [sum_fin_eq_sum_range]
  exact (Nat.le_add_right _ _).trans (inv n le_rfl)

section WithTape
variable [Fintype X]

def work (step : S → X → S) (init : S) (live : S → X → ℕ)
    (cost : X → ℕ) (u : Tape X n) :=
  ∑ i : Fin n, live (path step init u.2 i) u.1 * cost (u.2 i)

/--
id: F4047
from: [I0605, F4045, F4046]
keywords: [weighted game, extraction cost, suffix replay, exchange]

For any finite cap the expected extra work is at most the initial
potential times the expected work of one unconditional trial.
No minimum success mass or lower bound on a fiber is used.
-/
theorem budget (n : ℕ) (remain : S → ℕ)
    (debit : ∀ s x, live s x + remain (step s x) ≤ remain s) (cost : X → ℕ) :
    (∑ u : Tape X n, work step init live cost u) ≤
      remain init * ∑ u : Tape X n, cost u.1 := by
  unfold work
  rw [sum_comm]
  simp_rw [exchange step init live _ cost]
  rw [sum_comm,mul_sum]
  refine sum_le_sum fun u _ => ?_
  rw [← sum_mul]
  exact Nat.mul_le_mul_right _ (advances step init live remain debit u.2)

/--
id: F4048
from: [I0605, F4047]
keywords: [truncation, extraction, finite horizon, terminal gate]

When live gates decrease, unresolved original success mass times the
number of extra slots is bounded by the initial potential. The bound
also holds for zero slots, with no information in that case.
-/
theorem timeout (n : ℕ) (remain : S → ℕ)
    (debit : ∀ s x, live s x + remain (step s x) ≤ remain s)
    (mono : ∀ s y x, live (step s y) x ≤ live s x) :
    n * (∑ u : Tape X n, live (path step init u.2 n) u.1) ≤
       remain init * Fintype.card (Tape X n) := by
  have e := budget step init live n remain debit (fun _ => 1)
  simp only [sum_const,card_univ,smul_eq_mul,mul_one] at e
  refine le_trans ?_ e
  rw [mul_sum]
  refine sum_le_sum fun u _ => ?_
  have m : Antitone (fun i => live (path step init u.2 i) u.1) := by
    apply antitone_nat_of_succ_le
    intro i
    simp only [path]
    split
    · exact mono _ _ _
    · exact le_rfl
  unfold work
  calc
    _ = ∑ _i : Fin n, live (path step init u.2 n) u.1 := by simp
    _ ≤ _ := sum_le_sum fun i _ => by simpa using m i.isLt.le

end WithTape
section Costs
variable {I : Type*} [Fintype I] [DecidableEq I] [Fintype X]
variable {a d : ℕ}

omit [DecidableEq I] in
/--
id: F4049
from: [I0605]
keywords: [auxiliary tape, conditioning, predictable hit, bad set]

Whatever rule selects a small set from an independent tape, even
with nonuniform qualification probabilities, the chance that the
original trial is in it pays the same price. The whole tape and
history may be disclosed when pricing the original challenge.
-/
theorem preprice (choose : I → Finset X)
    (each : ∀ i, (choose i).card * a ≤ d * Fintype.card X) :
    (∑ i, (choose i).card) * a ≤ d * Fintype.card (I × X) := by
  rw [sum_mul,Fintype.card_prod]
  exact (sum_le_sum (s:=univ) fun i _ => each i).trans (by simp [mul_left_comm])

/--
id: F4050
from: [I0605]
keywords: [selected key, expensive continuation, disjoint events, replay cost]

Each original trial selects at most one key for a stage. Charge
a cheap prefix replay for each candidate key and expensive recursive
work only when the key is selected. The latter has no key-count factor.
-/
theorem ownerCosts (selected : X → Option I) (cheap suffix : X → ℕ)
    (calls : I → ℕ) (k : ℕ)
    (localCost : ∀ i, calls i ≤ k * ∑ x, (cheap x +
      if selected x = some i then suffix x else 0)) :
    (∑ i, calls i) ≤ k * (Fintype.card I * (∑ x, cheap x) + ∑ x, suffix x) := by
  refine (sum_le_sum (s:=univ) fun i _ => localCost i).trans ?_
  rw [← mul_sum]
  apply Nat.mul_le_mul_left
  simp_rw [sum_add_distrib]
  rw [sum_const,card_univ,smul_eq_mul]
  apply Nat.add_le_add_left
  rw [sum_comm]
  refine sum_le_sum fun x _ => ?_
  cases selected x <;> simp

end Costs

end
end Akita.OnlineRetries
