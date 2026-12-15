import Akita.Routed
import Akita.Clients

/-! Two local statements in the small FlashProve layout. The public
transcript carries both messages before the round coin. The accepted
history bounds assume authenticated terminal reads and uniform draws. -/
namespace Akita.RoomyPair
open Finset Transcript Tagged RowCheck Suffix
noncomputable section
variable {F M O I T K : Type*} [Field F] {n : ℕ}

/--
id: F1531
from: [I0223, F0636]
keywords: [routed MoE, shared row projection, common inner index]

Even different local route masks and tags leave an identical row
contraction of each public weight tile.
-/
theorem rows [Fintype M] [Fintype O] [Fintype I] [Fintype T] [Fintype K]
    [DecidableEq O] (owner : M → O) (a : I → F) (b : Bool → T → F)
    (tag : Bool → O → F) (w : M → I → K → F) (x : Bool → M → T → K → F) :
    ∃ u : M → K → F, ∀ s : Bool,
      (∑ o, tag s o * ∑ t, b s t * ∑ i, a i *
        ∑ m, if owner m = o then ∑ k, w m i k * x s m t k else 0) =
      ∑ m, ∑ k, u m k * (tag s (owner m) * ∑ t, b s t * x s m t k) :=
  ⟨fun m k => ∑ i, a i * w m i k, fun s => Routed.combined owner a (b s) (tag s) w (x s)⟩

inductive PairTree (F : Type*) : ℕ → Type _
  | done : PairTree F 0
  | step {n} (msg : Bool → V F 9) (next : F → PairTree F n) : PairTree F (n+1)

def branch (s : Bool) : {n : ℕ} → PairTree F n → Messages F 8 n
  | 0, .done => .done
  | _+1, .step m more => .step (m s) (fun r => branch s (more r))

def evaluate : {n : ℕ} → PairTree F n → (Bool → F) → V F n → Bool → F
  | 0, .done, z, _ => z
  | _+1, .step m more, z, r =>
    evaluate (more (r 0)) (fun s => (roundPoly (k:=8) (z s) (m s)).eval (r 0)) (Fin.tail r)

/--
id: F1532
from: [I0223, F0605]
keywords: [shared random tape, local verification, branch projection, adaptive sumcheck]

With arbitrary joint adaptivity the branch at a slot can be followed
using only the local claim and the common challenges.
-/
theorem project (s : Bool) (t : PairTree F n) (z : Bool → F) (r : V F n) :
    evaluate t z r s = run (branch s t) (z s) r := by
  induction t generalizing z with
  | done => rfl
  | step m more ih =>
    simp only [evaluate,branch,run]
    exact ih (r 0) _ _

/--
id: F1533
from: [I0223, F1531]
keywords: [weight opening, common evaluation, terminal subtraction]

At the weight boundary the product subtracted from each branch may
differ. Authentic weight values leave each residual unchanged.
-/
theorem cut [Fintype M] (sent actual : M → F) (ok : ∀ m, sent m = actual m)
    (input : Bool → M → F) (claim truth : Bool → F) (s : Bool) :
    (claim s - ∑ m, sent m * input s m) -
      (truth s - ∑ m, actual m * input s m) = claim s - truth s := by
  rw [funext ok]
  ring

/--
id: F1534
from: [I0223, F0635]
keywords: [quadratic interpolation, matrix input, signed digit, curvature]

The affine numeric coefficient and shifted digit contribute a quadratic.
This also evaluates each product of folded matrix and input entries.
-/
theorem secant (a b c d r : F) :
    (a + r*(b-a))*(c + r*(d-c)) =
      a*c + r*(b*d-a*c + (r-1)*(b-a)*(d-c)) := by ring

/--
id: F1535
from: [I0223, F0633]
keywords: [octal digit, first round, histogram, range polynomial, equality weights]

Group the suffix weights by the two signed digits before looking up
a range value. This identity permits a separate factor for the current bit.
-/
theorem bins [Fintype I] (codes : I → Fin 8 × Fin 8) (w : I → F)
    (f : Fin 8 × Fin 8 → F) (scale : F) :
    scale * (∑ key, f key * ∑ i, if codes i = key then w i else 0) =
      ∑ i, scale * (f (codes i) * w i) := by
  rw [Routed.group, mul_sum]

variable [Fintype F] [DecidableEq F]
abbrev Tape (F : Type*) := V F (123+33) × V F 18

/--
id: F1536
from: [I0223, F0643, F1532]
keywords: [shared transcript, wrong branch, local soundness, routed matrix]

Count the histories in which a designated false branch passes. The other
branch is unrestricted, including its choice of every successive message.
-/
theorem localBound {p : ℕ} [CharP F p] (hp : 9 < p)
    (table : Bool → Fin 123 → Table 33 F) (z : Bool → V F (123+33) → F)
    (tree : V F (123+33) → PairTree F 18) (s : Bool)
    (small : ∀ i, (table s i).arity ≤ 18) (bad : Entry.wrong (table s))
    (init : ∀ x, z s x = Entry.mix (table s) x)
    (a : Finset (Tape F))
    (passed : ∀ xy ∈ a, evaluate (tree xy.1) (fun j => z j xy.1) xy.2 s = 0) :
    bound (Q F) 181 a := by
  refine Routed.interactive hp (table s) small bad (fun x => branch s (tree x)) a ?_
  intro xy h
  have hs := passed xy h
  rw [project] at hs
  simpa only [init] using hs

omit [Field F] in
/--
id: F1537
from: [I0223, F1536, F0304]
keywords: [interactive soundness, union bound, arbitrarily correlated failures]

When each slot's false acceptance set satisfies its local bound, count
histories where either slot fails without assuming independent branches.
-/
theorem either (a b : Finset (Tape F)) (ha : bound (Q F) 181 a)
    (hb : bound (Q F) 181 b) : bound (Q F) 362 (a ∪ b) := by
  unfold bound at *
  refine (Nat.mul_le_mul_right _ (card_union_le a b)).trans ?_
  rw [add_mul]
  exact (Nat.add_le_add ha hb).trans (le_of_eq (by ring))

/--
id: F1538
from: [I0223, F1536, F1537, F0644]
keywords: [interactive error, codec allowance, common challenges]

Nineteen hypothetical codec charges on the common tape are sufficient
for these arithmetic comparisons. The two-slot upper estimate exceeds 2⁻¹²⁰.
-/
theorem budget :
    let q : ℚ := 18446744073709551557^2
    181/q + 19/2^160 < 1/2^120 ∧ 1/2^120 < 362/q ∧
      362/q + 19/2^160 < 1/2^119 := by norm_num

/--
id: F1539
from: [I0223, F0641]
keywords: [opening geometry, gap packing, two clients, wire length]

Paired gap columns hold both complete requests. The reduction includes
both messages in every round and one copy of each terminal value.
-/
theorem sizes :
    2*49*512*11 > 2*2^18 ∧ 2*64*512*11 ≤ 4*2^18 ∧
    (18*2*9+121+4)*16 = 7184 ∧
    2*(18*9+121+2)*16-7184 = 1936 := by decide

end
end Akita.RoomyPair
