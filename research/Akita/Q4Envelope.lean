import Akita.Q4Variety

/-! I0804. Original single and ordered pair APIs, with an
explicit term for the range of reachable aggregate corrections. -/
namespace Akita.Q4Envelope
open Q4Request Q4Semantics Q4System Q4Residual Q4Public Q4Tape Q4Variety
  Q4Field Q4Double Finset Suffix
open scoped Q4Field
noncomputable section
variable {k : ℕ} {I : Type} [Fintype I] {Ω A B L : Type*}
variable (r : Request) (m : Network k)
variable (u : Data r k Ω I) (s : Ω → Prop)
variable [Fintype Ω] {n c d e : ℕ}

structure Account (d : ℕ) : Prop where
  order : structured r u
  input : ∀ w, s w → complete r m u w
  variety : budget r u s d

/--
id: F6451
from: [I0804, F6449, F6450]
keywords: [per-exterior bound, nonzero slopes, uniform exterior, extra charge]

A uniform cap on the number of reachable nonzero slopes suffices
for the mean bound. No independence among the weights is needed.
-/
theorem uniform (h : ∀ w, (choices r u s w).card≤n) : budget r u s (3*n) := by
  unfold budget
  rw [mul_assoc]
  apply Nat.mul_le_mul_left
  refine (sum_le_sum (s:=univ) (fun w _ => h w)).trans ?_
  rw [sum_const,smul_eq_mul,card_univ,mul_comm]

/--
id: F6452
from: [I0804, F6426, F6451]
keywords: [column price, 76 values, additive comparison, arithmetic only]

The local comparison and final debit have different slack.
This arithmetic cannot turn a tape average into an online bound.
-/
theorem compare :
    3+3*76≤232 ∧ (232:ℕ)<3+3*77 ∧
    Q4Ledger.completion .head+3*5=Q4Ledger.completion .revised ∧
    Q4Ledger.completion .head+3*76+421*119≤(232-119)*512 := by
  rw [Q4Ledger.debit .head |>.1,Q4Ledger.debit .head |>.2.1]
  decide

/--
id: F6453
from: [I0778, I0804, F6394, F6450]
keywords: [single existing verifier, partial costs, inspect, strict, ideal suffix]

The public guarantee needs a price for outcomes outside the
chosen physical event and one for the mean number of slopes.
-/
theorem single (h : Account r m u s d)
    (extra : Cost (Q E) c (returned r u.reader) s) :
    Guarantee r m u.reader (Q E) (c+(d+oldLoss)) :=
  coverage _ _ _ extra (lane r u s m h.order h.variety h.input)

variable [Fintype L] [Fintype A] [Fintype B]
variable (a : L → Data r k A I) (b : L → A → Data r k B I)

/--
id: F6454
from: [I0778, I0804, F6394, F6399, F6400, F6403, F6450]
keywords: [Q4Pair38, distinct slope budgets, prior conditioning, shared failures]

Each priced lane may have a different slope budget. The second
bound must hold after every first tape. Common failures remain a
separate price outside the product.
-/
theorem pair {p : L → A → Prop} {t : L → A → B → Prop}
    (x : ∀ l, Account r m (a l) (p l) d)
    (y : ∀ l i, Account r m (b l i) (t l i) e)
    (extra : Cost (Q E*Q E) c (returned r (inspect r a b)) (bothPlaced p t)) :
    Guarantee r m (inspect r a b) (Q E*Q E) (c+(d+oldLoss)*(e+oldLoss)) := by
  apply coverage _ _ _ extra
  apply average
  intro l
  exact price r m (lane r (a l) (p l) m (x l).order (x l).variety (x l).input)
    (fun i => lane r (b l i) (t l i) m (y l i).order (y l i).variety (y l i).input)

end
end Akita.Q4Envelope
