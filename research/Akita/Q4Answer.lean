import Akita.Q4SecondCut

/-! I0808. A stage consumes its whole reply at one address.
A typed lost implication has an analytic price, separate from
the algorithm deciding it at the reply just received. -/
namespace Akita.Q4Answer
open Q4Question Q4Field Suffix Finset
open scoped Q4Field Classical
noncomputable section

structure Test (A : Type) [Fintype A] (d : ℕ) where
  bad : A → Prop
  notes : A → Book
  price : ∀ s : Finset A, (∀ x ∈ s, bad x) → bound (Q E) d s
  clean : ∀ x, ¬bad x → Safe (notes x)

variable {A B : Type} [Fintype A] [Fintype B] {d e : ℕ}

inductive Only (q : Question) (x : q.Space) : Book
  | here : Only q x q x

/--
id: F6565
from: [I0808, F6507, F6508]
keywords: [logical question, singleton, online annotation, one reply]

It suffices to prove an inference rule against the singleton
history. If a loss is possible the question must be priced.
-/
theorem priced {c : Prop} {p : A → Prop} (cap : d≤232)
    (rule : ∀ (b : Book) (x : A), Safe b → Seen b d c p x → p x → c) :
    Priced (issue d c p) := by
  by_contra h
  have empty (s : Finset A) (a : ∀ x ∈ s, (issue d c p).lost x) : s=∅ := by
    apply eq_empty_of_forall_notMem
    intro x hx
    have safe : Safe (Only (issue d c p) x) := by
      intro q y t
      cases t
      exact fun w => h w.1
    exact (a x hx).2 (rule _ x safe .here (a x hx).1)
  suffices u : ∀ s : Finset A, (∀ x ∈ s, (issue d c p).lost x) →
      bound (Q E) d s from h ⟨cap,u⟩
  intro s a
  rw [empty s a]
  simp [bound]

def ask (c : Prop) (p : A → Prop) (proof : Priced (issue d c p)) : Test A d where
  bad x := p x ∧ ¬c
  notes x := Only (issue d c p) x
  price := proof.2
  clean _ h := by
    intro q y u
    cases u
    exact fun v => h v.2

def idle (A : Type) [Fintype A] (d : ℕ) : Test A d where
  bad _ := False
  notes _ _ _ := False
  price s h := by
    rw [eq_empty_of_forall_notMem (fun i hi => h i hi)]
    simp [bound]
  clean _ _ _ _ h := False.elim h

def test (x : Test A d) (y : A → Test B e) (z : A × B) :=
  x.bad z.1 ∨ (y z.1).bad z.2

/--
id: F6566
from: [I0808, F0534, F6565]
keywords: [one address, vector answer, adapted block, next coordinate, idle]

Two consecutive independent parts of one answer can be priced
together. The meaning of the second may use the first, never
conversely. An unused part has price zero.
-/
theorem together (x : Test A d) (y : A → Test B e)
    (s : Finset (A × B)) (h : ∀ z ∈ s, test x y z) : bound (Q E) (d+e) s := by
  let u := univ.filter x.bad
  refine Suffix.join s u _ d e (x.price u fun _ h => (mem_filter.mp h).2) ?_
  intro a ha
  apply (y a).price
  intro i hi
  simp only [sectionAt,mem_filter] at hi
  exact (h (a,i) hi.2).resolve_left fun bad => ha (mem_filter.mpr ⟨mem_univ _,bad⟩)

def pair (x : Test A d) (y : A → Test B e) : Test (A × B) (d+e) where
  bad := test x y
  notes z q u := x.notes z.1 q u ∨ (y z.1).notes z.2 q u
  price := together x y
  clean z h := by
    intro q u r
    rcases r with r|r
    · exact x.clean _ (fun a => h (.inl a)) q u r
    exact (y _).clean _ (fun a => h (.inr a)) q u r

/--
id: F6567
from: [I0808, F6565, F6542]
keywords: [price certificate, batch, quadratic, public test]

The last reply has a direct price certificate. Its bad-set
algorithm only evaluates a scalar equation and three zero tests.
-/
theorem batch (a b c : E) : Priced (issue 2 (a=0 ∧ b=0 ∧ c=0)
    (fun x => a+x*(b+x*c)=0)) :=
  priced (by decide) (fun _ _ safe t h => Q4LocalTests.quad safe t h)

end
end Akita.Q4Answer
