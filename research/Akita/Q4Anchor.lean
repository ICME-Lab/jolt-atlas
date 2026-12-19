import Akita.Q4Instantiate

/-! I0808. Registration on the coefficient route.
Equation (78) and the source clauses of Definitions 10.21–22.
The commitment-side equations include the chain's binary alphabet.
There is no point or partial-evaluation payload in this interface. -/
namespace Akita.Q4Anchor
open Q4Sources
noncomputable section

def diameter (w : ℕ) := (w-1)*((8^9-1)/7)
def digit (w : ℕ) (a : ℤ) := -((w/2:ℕ) : ℤ)≤a ∧ a<((w/2:ℕ) : ℤ)
def small (a : ℤ) := -32768≤a ∧ a<32768

/--
id: F6592
from: [I0808, E05737]
keywords: [registered reference, signed 16 bits, certified coefficient, width, radix eight]

The canonical source and its base-eight digits fit the
original verified bounds. Binary chain digits are unchanged.
-/
theorem inside {w : ℕ} (h : 8≤w) :
    32768≤diameter w ∧
    (∀ a, small a → a.natAbs≤diameter w) ∧ (∀ a, digit 8 a → digit w a) := by
  have d : 32768≤diameter w := le_trans (by decide : 32768≤diameter 8)
    (Nat.mul_le_mul_right _ (Nat.sub_le_sub_right h 1))
  refine ⟨d,?_,?_⟩
  · intro a f
    unfold small at f
    omega
  · intro a f
    unfold digit at *
    omega

/-- A shape with the honest and extracted states in the same
comparison class. A block's weak factor acts on its source.
The last two fields spell out the identity action and unit cost. -/
structure Shape where
  Root : Type
  State : Type
  Data : Type
  Block : Type
  Index : Type
  Chain : Type
  Factor : Type
  algebraic : Root → State → Prop
  read : State → Data
  digits : State → Chain → ℤ
  source : State → Block → Index → ℤ
  weight : Factor → ℕ
  scaled : Factor → State → Block → Index → ℤ
  one : Factor
  cost : weight one=1
  identity : scaled one=source

variable (s : Shape) (w k : ℕ)
def admissible (c : s.Root) (a : s.State) :=
  s.algebraic c a ∧ (∀ i, digit w (s.digits a i)) ∧
  ∀ j, ∃ f, s.weight f≤k ∧ ∀ i, (s.scaled f a j i).natAbs≤diameter w

def group : Source := ⟨s.Root,s.State,s.Data,admissible s w k,s.read⟩
def honest (c : s.Root) (a : s.State) :=
  s.algebraic c a ∧ (∀ i, digit 8 (s.digits a i)) ∧ ∀ j i, small (s.source a j i)

/--
id: F6593
from: [I0808, F6592, E05737]
keywords: [unit certificate, registered model, coefficient route, weak source]

Identity factors on every block suffice for the registered
state. The width and multiplier bound are those of the very
same occurrence used by the extraction.
-/
theorem includeHonest (hw : 8≤w) (hk : 1≤k) {c : s.Root} {a : s.State}
    (v : honest s c a) : admissible s w k c a := by
  have d := inside hw
  refine ⟨v.1,fun i => d.2.2 _ (v.2.1 i),fun j => ⟨s.one,s.cost.le.trans hk,?_⟩⟩
  rw [s.identity]
  exact fun i => d.2.1 _ (v.2.2 j i)

def reference (hw : 8≤w) (hk : 1≤k) {c : s.Root} {a : s.State}
    (v : honest s c a) : Reference (group s w k) c :=
  ⟨a,includeHonest s w k hw hk v⟩

/--
id: F6594
from: [I0808, F6578, F6593]
keywords: [external registration, matching model, reference state, public claim]

A public registration satisfying the honest shape can use the
source comparison on the same admissible class. All native
algebraic comparison work remains in the paper's interface.
-/
theorem registered {T : Type} (comp : Compare (group s w k) T)
    (hw : 8≤w) (hk : 1≤k) {c : s.Root} {a b : s.State} (v : honest s c a)
    (u : admissible s w k c b) {P : Prop} (f : s.read b=s.read a → P) :
    P ∨ Nonempty T :=
  Q4Sources.registered comp (reference s w k hw hk v) b u f

end
end Akita.Q4Anchor
