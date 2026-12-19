import Akita.Q4Budget
import Akita.Q4ProtocolPay

/-! I0813. Hypotheses to be supplied by the two new segments
when applying Akita, Definition 10.16. The cost of evaluating
the maps remains part of the running time. -/
namespace Akita.Q4Evidence
open Q4Application Q4DoubleCut Q4Sources Q4Segment Q4System Q4Request Q4Semantics
open scoped Q4Field
noncomputable section
variable {k : ℕ} {r : Request} {m : Network k} {v : Mode}

def replay (v : Mode) (p : Plan r m) : Prop :=
  ∃ (Ω I : Type) (_ : Fintype I) (s : Q4Bill.Lane k Ω I),
    match v with
    | .head => ∀ y : Case p, active p y → ∃ w f, Q4ProtocolPay.Legacy p s w y f
    | .revised => ∃ d, ∀ y : Case p, active p y → ∃ w f, Q4ProtocolPay.Changed p s w y f d

structure Slot (v : Mode) (r : Request) (m : Network k) where
  p : Plan r m
  T : Type
  model : Compare p.model T
  trace : Compare p.trace T
  hist : Compare p.hist T
  tag : p.mode=v
  rules : replay v p ∨ Local (protocol p)

def regular {f : Format} {W : Type} (u : Policy f W) : Prop :=
  (∀ (w : W) i t (a : Finset (f.Answer i)), (∀ x ∈ a, (u.rule i t w).bad x) →
    Suffix.bound (Suffix.Q Q4Field.E) (f.fee i) a ∧ f.fee i≤232) ∧
  (∀ w (j : ℕ) (a b : Path f), take a j=take b j → D u a w j → D u b w j) ∧
  (∀ w (i : Fin f.n) (a b : Path f), take a i.val=take b i.val → D u a w i.val →
    ¬(stage u a w i).bad (b.log i).1 → D u b w (i.val+1))

/--
id: F6732
from: [I0813, F6568, F6569, F6571]
keywords: [fixed candidate, prefix determination, complete answer, segment price]

Uniformity in the supplied candidate and input is needed even
at inputs where no valid source will be recovered.
-/
theorem stages {f : Format} {W : Type} (u : Policy f W) : regular u :=
  ⟨fun w i => price u w i,fun w _ a _ => determined u a w,
    fun w i a b => persist u a w b i⟩

variable (c : Slot v r m)
abbrev scheme := protocol c.p

structure Conditions : Prop where
  head : regular (scheme c).head
  tail : regular (scheme c).tail
  front : ∀ y : Y₂ (scheme c),
    (¬good₁ y.val → D (scheme c).head (path₁ y.val) (cand₁ y.val) 0) ∧
    ¬D (scheme c).head (path₁ y.val) (cand₁ y.val) c.p.f.n
  back : ∀ y : Case c.p,
    (¬good₂ y → D (scheme c).tail y.path (cand₂ y) 0) ∧
    ¬D (scheme c).tail y.path (cand₂ y) c.p.l.n
  early : ∀ y z : Y₂ (scheme c), (path₁ y.val).start=(path₁ z.val).start →
    cand₁ y.val≠cand₁ z.val → Nonempty c.T
  late : ∀ y z : Case c.p, y.path.start=z.path.start → cand₂ y≠cand₂ z → Nonempty c.T
  finish : ∀ y : Y₁ (scheme c), Witness (scheme c) (path₁ y.val.val).start y.val.val.src.1

/--
id: F6733
from: [I0813, F6691, F6692]
keywords: [signed replay, early and late cuts, active candidate, protocol equations]

A slot can supply the two local implications directly or derive
them from the replay equations. The difference in the initial
witness relation is retained.
-/
theorem localRules : Local (scheme c) := by
  rcases c.rules with h|a
  case inr => exact a
  obtain ⟨Ω,I,t,s,h⟩ := h
  cases v with
  | head => exact Q4ProtocolPay.original c.p s c.tag h
  | revised =>
    obtain ⟨d,a⟩ := h
    exact Q4ProtocolPay.revised c.p s d a

/--
id: F6734
from: [I0813, F6579, F6580, F6581, F6582, F6584, F6732, F6733]
keywords: [two segments, checkpoint extraction, witness map, comparison map]

The maps are collide₁ with the paired comparison and collide₂
with the additional histogram comparison. At the first checkpoint
the input is the retained subtype of the later checkpoint.
-/
theorem conditions : Conditions c :=
  ⟨stages _,stages _,earlier (localRules c),fun y => later y (localRules c),
    (maps c.p c.model c.trace c.hist).1,(maps c.p c.model c.trace c.hist).2,witness⟩

end
end Akita.Q4Evidence
