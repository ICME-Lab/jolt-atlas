import Akita.Q4HistogramLaw

/-! I0819. Public computations have typed lists of moves. An analytical
test receives a fixed candidate. The continuation sees the response
and the next message, never the result of that test. -/
namespace Akita.Q4Program
open Q4Question Q4Answer Q4Field
open scoped Q4Field Classical
noncomputable section

structure Move where
  A : Type
  finite : Fintype A
  M : Type
  fee : ℕ
  cap : fee≤232

attribute [instance] Move.finite
abbrev Script := List Move

def post (M : Type) : Move := ⟨Unit,inferInstance,M,0,by decide⟩
def draw (A : Type) [Fintype A] (d : ℕ) : Move := ⟨A,inferInstance,Unit,min d 232,min_le_right ..⟩
def bill : Script → ℕ
  | [] => 0
  | m::l => m.fee+bill l

/--
id: F6871
from: [I0819, F6568]
keywords: [ordered fees, consecutive stages, additive debit]

A concatenation charges each move once.
-/
theorem add (l r : Script) : bill (l++r)=bill l+bill r := by
  induction l with
  | nil => simp [bill]
  | cons _ _ ih => simp only [List.cons_append,bill,ih,Nat.add_assoc]

variable {A M W X Y : Type} [Fintype A] {d : ℕ} {l r : Script} {b : Book}

/-- The rate is unconditional. A clean answer can imply a prior
fact only after the separate proof of its local price. -/
def fixed (d : ℕ) (c : Prop) (p : A → Prop) : Test A (min d 232) where
  bad := Hit (issue d c p)
  notes := Only (issue d c p)
  price := rate (issue d c p)
  clean _ h := by
    intro _ _ t
    cases t
    exact h

inductive Flow (W X : Type) : Script → Type 1 where
  | stop (v : X) : Flow W X []
  | gate {l} (c : Prop) (p : Flow W X l) : Flow W X l
  | step {m : Move} {l} (f : W → Test m.A m.fee)
      (k : m.A → m.M → Flow W X l) : Flow W X (m::l)

def bind : {l : Script} → Flow W X l → (X → Flow W Y r) → Flow W Y (l++r)
  | _, .stop x, k => k x
  | _, .gate c p, k => .gate c (bind p k)
  | _, .step t p, k => .step t (fun a m => bind (p a m) k)

def liftOut (f : X → Y) : {l : Script} → Flow W X l → Flow W Y l
  | _, .stop x => .stop (f x)
  | _, .gate c p => .gate c (liftOut f p)
  | _, .step t p => .step t (fun a m => liftOut f (p a m))

def send (k : M → Flow W X l) : Flow W X (post M::l) :=
  .step (fun _ => idle Unit 0) (fun _ m => k m)
def sample (d : ℕ) (t : W → Test A (min d 232)) (k : A → Flow W X l) :
    Flow W X (draw A d::l) := .step t (fun a _ => k a)
def ask (d : ℕ) (c : W → Prop) (p : W → A → Prop) (k : A → Flow W X l) :
    Flow W X (draw A d::l) :=
  sample d (fun w => fixed d (c w) (p w)) k

def Gives (b : Book) (w : W) : {l : Script} → Flow W X l → X → Prop
  | _, .stop v, x => x=v
  | _, .gate c p, x => c ∧ Gives b w p x
  | _, .step t k, x => ∃ a m,
    (∀ q z, (t w).notes a q z → b q z) ∧ Gives b w (k a m) x

variable {x : X} {y : Y} {w : W}

/--
id: F6872
from: [I0819, F6871]
keywords: [prefix output, continuation, chronological replay]

Split any complete replay at its intermediate public result.
-/
theorem cut {p : Flow W X l} {k : X → Flow W Y r} (h : Gives b w (bind p k) y) :
    ∃ v, Gives b w p v ∧ Gives b w (k v) y := by
  induction p with
  | stop v => exact ⟨v,rfl,h⟩
  | gate c p ih =>
    rw [bind] at h
    obtain ⟨v,u,t⟩ := ih h.2
    exact ⟨v,⟨h.1,u⟩,t⟩
  | step _ _ ih =>
    rw [bind] at h
    obtain ⟨a,m,u,t⟩ := h
    obtain ⟨v,hv,r⟩ := ih a m t
    exact ⟨v,⟨a,m,u,hv⟩,r⟩

/--
id: F6873
from: [I0819, F6872]
keywords: [output conversion, replay, public continuation]

A readout changes no annotations.
-/
theorem output {p : Flow W X l} {f : X → Y} (h : Gives b w (liftOut f p) y) :
    ∃ v, Gives b w p v ∧ y=f v := by
  induction p with
  | stop v => exact ⟨v,rfl,h⟩
  | gate c p ih =>
    rw [liftOut,Gives] at h
    obtain ⟨v,u,t⟩ := ih h.2
    exact ⟨v,⟨h.1,u⟩,t⟩
  | step _ _ ih =>
    rw [liftOut,Gives] at h
    obtain ⟨a,m,u,t⟩ := h
    obtain ⟨v,hv,r⟩ := ih a m t
    exact ⟨v,⟨a,m,u,hv⟩,r⟩

/--
id: F6874
from: [I0819, F6872]
keywords: [deterministic posting, next packet, zero debit]

A pure message introduces no analytical test.
-/
theorem sent {k : M → Flow W X l} (h : Gives b w (send k) x) :
    ∃ m, Gives b w (k m) x := by
  rw [send,Gives] at h
  obtain ⟨_,m,_,t⟩ := h
  exact ⟨m,t⟩

/--
id: F6875
from: [I0819, F6507, F6872]
keywords: [question membership, local implication, response prefix]

At an annotated question the complete response belongs to the book
with its original implication, including when its price remains open.
-/
theorem asked {c : W → Prop} {p : W → A → Prop} {k : A → Flow W X l}
    (h : Gives b w (ask d c p k) x) :
    ∃ a, Seen b d (c w) (p w) a ∧ Gives b w (k a) x := by
  rw [ask,sample,Gives] at h
  obtain ⟨a,_,u,t⟩ := h
  exact ⟨a,u _ _ (.here),t⟩

end
end Akita.Q4Program
