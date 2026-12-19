import Akita.Q4Conditional

/-! I0808. Only decoded data enter an application candidate.
Keep witnesses and the common-input test separate. See Akita
Definition 10.22 and Corollary 10.25. -/
namespace Akita.Q4Sources
open scoped Classical
noncomputable section

structure Source where
  Root : Type
  State : Type
  Data : Type
  valid : Root → State → Prop
  decode : State → Data

variable (m x : Source) (T : Type)

/-- A map on two actual certificates with compatible source
occurrences and equal commitment. The proof component carried by a
state may change while its decoded data stay the same. -/
def Compare := ∀ (c : m.Root) (a b : m.State), m.valid c a → m.valid c b →
  m.decode a≠m.decode b → T

def join : Source where
  Root := m.Root × x.Root
  State := m.State × x.State
  Data := m.Data × x.Data
  valid c a := m.valid c.1 a.1 ∧ x.valid c.2 a.2
  decode a := (m.decode a.1,x.decode a.2)

variable {m x T}
def paired (a : Compare m T) (b : Compare x T) : Compare (join m x) T := by
  intro c u v h k d
  by_cases e : m.decode u.1=m.decode v.1
  · exact b c.2 u.2 v.2 h.2 k.2 (fun z => d (Prod.ext e z))
  exact a c.1 u.1 v.1 h.1 k.1 e

/--
id: F6576
from: [I0808, E05712, E05727]
keywords: [decoded candidate, repeated commitment, compatible occurrences, comparison map]

Disagreement of decoded vectors implies different source
projections under any deterministic decoder. No converse is used.
-/
theorem differs {P : Type} (proj : m.State → P) (dec : P → m.Data)
    (e : ∀ a, m.decode a=dec (proj a)) {a b : m.State}
    (d : m.decode a≠m.decode b) : proj a≠proj b := by
  intro eq
  exact d ((e a).trans ((congrArg dec eq).trans (e b).symm))

/--
id: F6577
from: [I0808, F6576]
keywords: [binding, common input, combined sources, two checkpoints]

Pairing two certified comparisons needs no new type of binding
witness. Only the first disagreeing component is used.
-/
theorem matching (a : Compare m T) (b : Compare x T)
    {c d : (join m x).Root} (e : c=d) {u v : (join m x).State}
    (f : (join m x).valid c u) (g : (join m x).valid d v) :
    (join m x).decode u=(join m x).decode v ∨ Nonempty T := by
  subst d
  exact or_iff_not_imp_left.mpr fun ne => ⟨paired a b c u v f g ne⟩

structure Reference (m : Source) (c : m.Root) where
  state : m.State
  valid : m.valid c state

variable {c : m.Root}

/-- The registration comparison is made only on the final
certificate. It does not change any suffix combiner. -/
def close (a : Compare m T) (r : Reference m c) (u : m.State)
    (h : m.valid c u) {G : Prop} (g : m.decode u=m.decode r.state → G) :
    T ⊕ PLift G :=
  if e : m.decode u=m.decode r.state then .inr ⟨g e⟩ else .inl (a c u r.state h r.valid e)

/--
id: F6578
from: [I0808, F6576, F6577, E05727]
keywords: [registered source, canonical reference, final witness, model identity]

A relation conditional on agreement with a certified reference
suffices. A differing final model gives a comparison witness.
The reference certificate is an explicit hypothesis.
-/
theorem registered (a : Compare m T) (r : Reference m c) (u : m.State)
    (h : m.valid c u) {G : Prop} (g : m.decode u=m.decode r.state → G) :
    G ∨ Nonempty T := by
  cases close a r u h g with
  | inl t => exact .inr ⟨t⟩
  | inr d => exact .inl d.down

end
end Akita.Q4Sources
