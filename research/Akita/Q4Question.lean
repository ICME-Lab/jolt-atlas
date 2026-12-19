import Akita.Q4Ledger

/-! I0807. A logical question includes the entire response space and
one fixed local implication. These annotations are for the proof.
The verifier never computes the set of losses. -/
namespace Akita.Q4Question
open Q4Field Q4Tape Suffix Finset
open scoped Q4Field Classical
noncomputable section

structure Question where
  Space : Type
  pool : Fintype Space
  fee : ℕ
  lost : Space → Prop

abbrev Book := (q : Question) → q.Space → Prop
variable {A : Type} [Fintype A] {d : ℕ} {c : Prop} {p : A → Prop} {a : A}
def issue (d : ℕ) (c : Prop) (p : A → Prop) : Question :=
  ⟨A,inferInstance,d,fun a => p a ∧ ¬c⟩
def Seen (b : Book) (d : ℕ) (c : Prop) (p : A → Prop) (a : A) :=
  b (issue d c p) a
def Priced (q : Question) :=
  letI := q.pool
  q.fee≤232 ∧ ∀ s : Finset q.Space, (∀ x ∈ s, q.lost x) → bound (Q E) q.fee s
def Hit (q : Question) (x : q.Space) := Priced q ∧ q.lost x
def Safe (b : Book) := ∀ q x, b q x → ¬Hit q x
variable {b : Book}

/--
id: F6507
from: [I0807, F5891, F6415]
keywords: [first query, fixed bad set, adaptive history, local root bound]

Any fixed question has a bounded set of hits. An unpriced
implication never contributes a hit and therefore gives no
inference rule under Safe.
-/
theorem rate (q : Question) :
    letI := q.pool
    ∀ s : Finset q.Space, (∀ x ∈ s, Hit q x) → bound (Q E) (min q.fee 232) s := by
  letI := q.pool
  intro s h
  by_cases non : s.Nonempty
  · obtain ⟨x,hx⟩ := non
    obtain ⟨k,t⟩ := (h x hx).1
    rw [min_eq_left k]
    exact t s (fun y hy => (h y hy).2)
  simp [not_nonempty_iff_eq_empty.mp non,bound]

/--
id: F6508
from: [I0807, F6507]
keywords: [deterministic implication, charged fault, fixed question, local witness]

The implication is usable on a clean history only after proving
its local price for arbitrary subsets of replies to that question.
-/
theorem Safe.read (s : Safe b) (t : Seen b d c p a) (ok : p a) (cap : d≤232)
    (price : ¬c → ∀ u : Finset A, (∀ i ∈ u, p i) → bound (Q E) d u) : c := by
  by_contra h
  apply s _ _ t
  exact ⟨⟨cap,fun u f => price h u (fun i hi => (f i hi).1)⟩,ok,h⟩

/--
id: F6509
from: [I0807, F5894, F6508]
keywords: [one answer space, local tape, fixed inputs, ideal counting]

Reuse an interactive certificate on the response space of this
one question. Its conclusion has to be constant on that space.
-/
theorem Safe.localCost (s : Safe b) (t : Seen b d c p a) (ok : p a) (cap : d≤232)
    (cost : Cost (Q E) d p (fun _ => c)) : c := by
  apply s.read t ok cap
  intro h u f
  have sub : u ⊆ fails p (fun _ => c) := fun i hi =>
    mem_filter.mpr ⟨mem_univ _,f i hi,h⟩
  exact (Nat.mul_le_mul_right _ (card_le_card sub)).trans cost

def self (A : Type) : Draw A A :=
  ⟨id,fun _ y => y,fun _ _ => rfl,fun _ _ => rfl⟩

/--
id: F6510
from: [I0807, F5901, F6056, F6509]
keywords: [fixed entries, tags, simultaneous errors, prior residual]

One local draw suffices for all entries and the incoming residual.
-/
theorem Safe.tags {n : ℕ} {g : E} {v x : V E n} (s : Safe b)
    (t : Seen b 1 (g=0 ∧ v=0) (fun a => g+AffineBatch.form v a=0) x)
    (ok : g+AffineBatch.form v x=0) : g=0 ∧ v=0 :=
  s.localCost t ok (by decide)
    (Q4Merge.tags (self _) (fun _ => g) (fun _ => v) (fun _ _ => rfl) (fun _ _ => rfl))

/--
id: F6511
from: [I0807, F5959, F6509]
keywords: [affine tag, projected term, actual challenge, equality of coefficients]

Separate two scalar claims at a single fresh field element.
-/
theorem Safe.affine {g v u h x : E} (s : Safe b)
    (t : Seen b 1 (g=u ∧ v=h) (fun a => g+a*v=u+a*h) x)
    (ok : g+x*v=u+x*h) : g=u ∧ v=h :=
  s.localCost t ok (by decide)
    (Q4Carry.affine (self _) (fun _ => g) (fun _ => v) (fun _ => u) (fun _ => h)
      (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl))

end
end Akita.Q4Question
