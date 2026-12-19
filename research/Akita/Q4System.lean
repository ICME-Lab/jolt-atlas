import Akita.Q4Double

/-! I0802. A single end-to-end interface for conditional public
guarantees. A pair can share arbitrary lead randomness. -/
namespace Akita.Q4System
open Q4Field Q4Public Q4Request Q4Semantics Q4Tape Q4Double Suffix
open scoped Q4Field
noncomputable section
variable {k : ℕ} {Ω L A B : Type*} {I : Type} [Fintype I]
variable (r : Request) (m : Network k)

inductive Mode where
  | head
  | revised

def loss : Mode → ℕ
  | .head => oldLoss
  | .revised => newLoss

structure Data (r : Request) (k : ℕ) (Ω : Type*) (I : Type) [Fintype I] where
  reader : Read r Ω
  s : Q4Bill.Lane k Ω I
  file : Ω → Q4Finish.File
  start : Ω → Prop

inductive Ready (v : Data r k Ω I) : Mode → (Ω → Prop) → Prop where
  | head (ord : Q4Forest.ordered v.s.b) (p : Q4End.Ready v.s v.start) :
    Ready v .head (booked r m v.reader v.s v.file v.start)
  | revised (a : Q4LastTag.Changes Ω) (p : Q4Revised.Setup v.s a v.start) :
    Ready v .revised (recoded r m v.reader v.s v.file a v.start)

variable {mode : Mode} {c : ℕ}
def Guarantee (o : Read r Ω) [Fintype Ω] (q d : ℕ) :=
  Cost q d (returned r o) (correct r m o) ∧
  Cost q d (verify r o) (fun _ => claim (machine m) r)

/--
id: F6401
from: [I0778, I0802, F6392, F6393]
keywords: [covered tape, separate protocols, conditional public result]

Both modes use the same public statement, with separate
requirements on their signed charge and on the dictionary.
-/
theorem covered [Fintype Ω] (v : Data r k Ω I) {p : Ω → Prop} (h : Ready r m v mode p) :
    Cost (Q E) (loss mode) p (correct r m v.reader) := by
  cases h with
  | head o t => exact deployed r m v.reader v.s v.file o t
  | revised a t => exact proposed r m v.reader v.s v.file a t

/--
id: F6402
from: [I0778, I0802, F6394, F6401]
keywords: [one lane, inspect, verify, public theorem, uncovered outcomes]

One lane gives a guarantee at the price of missed coverage plus
the corresponding ideal application budget.
-/
theorem single [Fintype Ω] (v : Data r k Ω I) {p : Ω → Prop} (h : Ready r m v mode p)
    (extra : Cost (Q E) c (returned r v.reader) p) :
    Guarantee r m v.reader (Q E) (c+loss mode) :=
  coverage _ _ _ extra (covered r m v h)

variable [Fintype L] [Fintype A] [Fintype B]
variable (a : L → Data r k A I) (b : L → A → Data r k B I)

def inspect : Read r (L × A × B) := fun w =>
  paired r (a w.1).reader (fun i => (b w.1 i).reader) w.2
def bothPlaced (p : L → A → Prop) (u : L → A → B → Prop) (w : L × A × B) :=
  p w.1 w.2.1 ∧ u w.1 w.2.1 w.2.2

/--
id: F6403
from: [I0778, I0802, F6394, F6399, F6400, F6401, F6402]
keywords: [full pair, registration, fixed request, chronological product, shared failures]

On finite ideal tapes the first and second application losses
multiply if the first uses only the lead and its own suffix and
the second has a fresh suffix at every prefix. Failures of shared
coverage add outside the square. These are assumptions on ideal
lanes, not an extraction theorem for a Fiat-Shamir transcript.
-/
theorem pair {p : L → A → Prop} {u : L → A → B → Prop}
    (x : ∀ l, Ready r m (a l) mode (p l))
    (y : ∀ l i, Ready r m (b l i) mode (u l i))
    (extra : Cost (Q E*Q E) c (returned r (inspect r a b)) (bothPlaced p u)) :
    Guarantee r m (inspect r a b) (Q E*Q E) (c+loss mode*loss mode) := by
  apply coverage _ _ _ extra
  apply average
  intro l
  exact price r m (covered _ _ _ (x l)) (fun i => covered _ _ _ (y l i))

end
end Akita.Q4System
