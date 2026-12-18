import Akita.Q4Screen
import Mathlib.Data.Fin.Tuple.Sort

/-! I0779. The reference is a total sort of all 151936 scores.
The certificate sorts just its own list and covers every other ID. -/
namespace Akita.Q4Ranking
open Q4Screen TopSet PolicyPrefix
noncomputable section

structure Model where
  embedding : Word → Row
  radius : Word → ℤ
  gain : Row
  gains : ∀ i, |gain i|≤9984
  ceiling : ∀ i, 0≤radius i ∧ radius i≤Wmax
  cover : ∀ i, HeadCover.sq (embedding i)≤radius i^2

def exactScore (m : Model) (h : Row) (i : Word) :=
  score (HeadCover.dot (m.embedding i) (gained m.gain h))

def priority (s : Word → ℤ) (i : Word) := -s i*151936+(i.val:ℤ)
def order (s : Word → ℤ) (j : ℕ) : Word :=
  if h : j<151936 then Tuple.sort (priority s) ⟨j,h⟩ else 0

/--
id: F5834
from: [I0779, F3779, F3780, F4028]
keywords: [total vocabulary, strict ranking, tie order, sorted permutation]

The reference order exists for every integer score assignment,
including all ties.
-/
theorem canonical (s : Word → ℤ) : ordered s (order s) 151936 := by
  constructor
  · intro a b lt hb
    have ha : a<151936 := lt.trans hb
    have step : (⟨a,ha⟩:Word)<⟨b,hb⟩ := lt
    have inc := Tuple.monotone_sort (priority s) step.le
    let i := Tuple.sort (priority s) ⟨a,ha⟩
    let j := Tuple.sort (priority s) ⟨b,hb⟩
    have ne : i≠j := (Tuple.sort (priority s)).injective.ne step.ne
    have neq : i.val ≠ j.val := fun h => ne (Fin.ext h)
    change priority s i ≤ priority s j at inc
    simp only [order,dif_pos ha,dif_pos hb]
    change precedes s i j
    unfold precedes
    unfold priority at inc
    have ltI : i.val<151936 := i.isLt
    have ltJ : j.val<151936 := j.isLt
    change s j<s i ∨ s i=s j ∧ i.val<j.val
    omega
  · intro i out
    obtain ⟨j,eq⟩ := (Tuple.sort (priority s)).surjective i
    have h := out j.val j.isLt
    exfalso
    apply h
    unfold order
    rw [dif_pos j.isLt]
    exact eq

structure Page (k : ℕ) where
  header : Header
  q : Row
  ids : Finset Word
  raw : Word → ℤ
  ranked : ℕ → Word
  positive : 0<k
  limit : k≤151936
  included : ∀ j<k, ranked j ∈ ids
  bound : ∀ i ∈ ids, |raw i|≤Wmax*Ymax
  sorted : ∀ a b, a<b → b<k → precedes (fun i => score (raw i)) (ranked a) (ranked b)
  last : ∀ i ∈ ids, (∀ j<k, ranked j≠i) →
    precedes (fun j => score (raw j)) (ranked (k-1)) i

variable {k : ℕ}

structure Evidence (m : Model) (h : Row) (p : Page k) : Prop where
  energy : HeadCover.sq h≤MaxNorm
  signed : Words p.q
  stats : Checks p.header (gained m.gain h) p.q
  exact : ∀ i ∈ p.ids, (p.raw i:Z)=(HeadCover.dot (m.embedding i) (gained m.gain h):Z)
  outside : ∀ i ∉ p.ids, ∃ x : ℤ, (0≤x ∧ x<2^20) ∧
    (margin (m.embedding i) p.q p.header.step (m.radius i) p.header.e
      (score (p.raw (p.ranked (k-1)))):Z)=x

/--
id: F5835
from: [I0779, F5826, F5830]
keywords: [listed evidence, exact vocabulary, registered vectors]

The exact score is recovered for the entire posted list, including
entries beyond the policy prefix.
-/
theorem listedScore {m : Model} {h : Row} {p : Page k} (ev : Evidence m h p)
    (i : Word) (listedId : i∈p.ids) : score (p.raw i)=exactScore m h i := by
  have u := (m.cover i).trans (pow_le_pow_left₀ (m.ceiling i).1 (m.ceiling i).2 2)
  exact congrArg score (listed _ _ _ (gain m.gain h m.gains ev.energy)
    u (p.bound i listedId) (ev.exact i listedId))

/--
id: F5836
from: [I0779, F4028, F4029, F5826, F5833, F5835]
keywords: [top one, top twenty, outsider, signed score, true exact order]

Every unlisted ID is strictly below the cutoff. A listed outsider
may tie but loses by the same ID order used in the reference.
-/
theorem ranked {m : Model} {h : Row} {p : Page k} (ev : Evidence m h p) :
    ordered (exactScore m h) p.ranked k := by
  have map (i j : Word) (hi : i∈p.ids) (hj : j∈p.ids)
      (yes : precedes (fun a => score (p.raw a)) i j) :
      precedes (exactScore m h) i j := by
    unfold precedes at *
    simpa only [listedScore ev i hi,listedScore ev j hj] using yes
  have inside (a b : ℕ) (ab : a<b) (bk : b<k) :=
    map _ _ (p.included a (ab.trans bk)) (p.included b bk) (p.sorted a b ab bk)
  refine ⟨inside,?_⟩
  intro i outside a ha
  have hp := p.included (k-1) (by omega)
  have low : precedes (exactScore m h) (p.ranked (k-1)) i := by
    by_cases b : i∈p.ids
    · exact map _ _ hp b (p.last i b outside)
    obtain ⟨x,hx,e⟩ := ev.outside i b
    refine Or.inl ?_
    rw [← listedScore ev _ hp]
    exact exclusion p.header _ _ p.q _ _ x (m.ceiling i) (m.cover i)
      (gain m.gain h m.gains ev.energy) ev.signed ev.stats (p.bound _ hp) hx e
  by_cases last : a=k-1
  · rwa [last]
  exact StrictChain.trans _ (inside a (k-1) (by omega) (by omega)) low

def posted (p : Page k) (j : Fin k) := (p.ranked j,score (p.raw (p.ranked j)))
def leaders (m : Model) (h : Row) (k : ℕ) (j : Fin k) :=
  let s := exactScore m h
  let i := order s j
  (i,s i)

/--
id: F5837
from: [I0779, F3780, F4030, F5834, F5835, F5836]
keywords: [all scores, exact leaders, public selection, fixed policy]

The two lists agree in both components, point by point.
This suffices for every fixed deterministic selection policy.
-/
theorem same {m : Model} {h : Row} {p : Page k} (ev : Evidence m h p) :
    posted p=leaders m h k := by
  funext j
  have e := PolicyPrefix.unique _ _ _ _ _ p.limit (ranked ev) (canonical _) j j.isLt
  unfold posted leaders
  rw [listedScore ev _ (p.included j j.isLt),e]

end
end Akita.Q4Ranking
