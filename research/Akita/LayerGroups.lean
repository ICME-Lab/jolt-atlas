import Akita.ScaleScreen
import Akita.ComparisonRisk
import Akita.Reciprocals

/-! Consecutive model groups. One slot can be followed through the same
outgoing and incoming state. The local tests are interactive and conditional
on authenticated values, including the outgoing state before each draw. -/
namespace Akita.LayerGroups
open Finset Suffix Transcript Tagged
noncomputable section
variable {F I J K U S : Type*} [Field F] {m n d k : ℕ}

/--
id: F1588
from: [I0236]
keywords: [routed expert, destination tags, repeated rows, input sharing]

Pack several pieces in each repeat with a common column permutation.
An outer tag for each repeat and an inner tag per piece allow one
local vector across repeats, even when a piece crosses a polynomial.
-/
theorem concatenate [Fintype I] [Fintype J] [Fintype K] [Fintype U]
    (e : U ≃ J × K) (a : I → F) (b : J → F) (x : K → F)
    (w : I → J → K → F) :
    (∑ i, ∑ j, (a i * b j) * ∑ z, w i j z * x z) =
    ∑ u, (∑ i, a i * w i (e u).1 (e u).2) * (b (e u).1 * x (e u).2) := by
  let f (p : J × K) := (∑ i, a i * w i p.1 p.2) * (b p.1 * x p.2)
  change _ = ∑ u, f (e u)
  rw [Equiv.sum_comp, Fintype.sum_prod_type]
  simp only [f, mul_sum, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun z _ => sum_congr rfl fun i _ => by ring

section Error
variable [Fintype F] [DecidableEq F] [Fintype I] [DecidableEq I]
abbrev Tags (F I : Type*) (m n : ℕ) := V F (m+n) × (I → F)
def value (t : I → Fin m → Table n F) (x : Tags F I m n) :=
  ∑ i, x.2 i * Entry.mix (t i) x.1

/--
id: F1589
from: [I0236, F0534, F0616, F0945]
keywords: [bilinear tags, shared coordinates, fixed residual, field error]

A nonzero entry in any one repeat survives common inner tags and
equality weights, then independent outer tags, except for d+2 field units.
-/
theorem tags (t : I → Fin m → Table n F)
    (small : ∀ i j, (t i j).arity ≤ d) (bad : ∃ i, Entry.wrong (t i)) :
    bound (Q F) (d+1+1) (univ.filter (fun x => value t x = 0)) := by
  obtain ⟨i,hi⟩ := bad
  refine Suffix.join _ _ _ _ _ (Entry.tables _ (small i) hi (Equiv.refl _)) ?_
  intro x hx
  have nz : Entry.mix (t i) x ≠ 0 :=
    fun z => hx (mem_filter.mpr ⟨mem_univ _,z⟩)
  refine Reciprocals.affine 0 (fun j => Entry.mix (t j) x) i nz _ ?_
  intro y hy
  rw [zero_add]
  exact (mem_filter.mp (mem_filter.mp hy).2).2

/--
id: F1590
from: [I0236, F0534, F1217, F1558, F1589]
keywords: [factorized tags, quadratic sumcheck, adaptive messages, fixed slot]

One false residual and authentic terminals give the fixed-slot loss,
including adaptive peers during all column rounds.
-/
theorem risk (h : Good F 1) (s : S) (t : I → Fin m → Table n F)
    (small : ∀ i j, (t i j).arity ≤ d) (bad : ∃ i, Entry.wrong (t i))
    (tree : Tags F I m n → ScaleScreen.Batch F S k)
    (init : Tags F I m n → S → F) (start : ∀ x, init x s = value t x)
    (a : Finset (Tags F I m n × V F k))
    (pass : ∀ xy ∈ a, ScaleScreen.follow (tree xy.1) (init xy.1) xy.2 s = 0) :
    bound (Q F) (d+1+1+k*2) a := by
  refine Suffix.join a _ _ _ _ (tags t small bad) ?_
  intro x hx
  have ne : init x s ≠ 0 := by
    rw [start]
    exact fun z => hx (mem_filter.mpr ⟨mem_univ _,z⟩)
  have sub : sectionAt a x ⊆ univ.filter
      (fun r => init x s ≠ 0 ∧ run (ScaleScreen.branch s (tree x)) (init x s) r = 0) := by
    intro r hr
    refine mem_filter.mpr ⟨mem_univ _,ne,?_⟩
    rw [← ScaleScreen.localRun]
    exact pass (x,r) (mem_filter.mp hr).2
  exact (Nat.mul_le_mul_right _ (card_le_card sub)).trans
    (BlockScores.lostScore h (ScaleScreen.branch s (tree x)) (init x s))
end Error

variable {T X : Type*} {q : ℕ}

/-- The state z and a set of passing current tapes are fixed before the
current tape. Later states may depend on the whole preceding history. -/
inductive Chain (T X : Type*) : ℕ → Type _ where
  | stop : Chain T X 0
  | send {n : ℕ} (z : X) (ok : Finset T) (next : T → Chain T X n) : Chain T X (n+1)

def eval (f : ℕ → X → X) : ℕ → X → X
  | 0, x => x
  | n+1, x => eval f n (f n x)

variable [Fintype T] [DecidableEq T]
def localBound (f : ℕ → X → X) (q d : ℕ) : {n : ℕ} → Chain T X n → X → Prop
  | _, .stop, _ => True
  | n+1, .send z ok next, x =>
      (z ≠ f n x → bound q d ok) ∧ ∀ t, localBound f q d (next t) z

def accepts : {n : ℕ} → Chain T X n → X → X → V T n → Prop
  | _, .stop, x, y, _ => x = y
  | _, .send z ok next, _, y, r =>
      r 0 ∈ ok ∧ accepts (next (r 0)) z y (Fin.tail r)

/--
id: F1591
from: [I0236, F1027, F1028, F1029]
keywords: [first false transition, conditional soundness, layer streaming, adaptive tape, linked states]

For a fixed wrong final state one uniform local bound suffices at every
length. A correct first transition permits conditioning on its entire tape.
A false first transition must itself pass, regardless of later adaptations.
-/
theorem chain (f : ℕ → X → X) (c : Chain T X n) (x y : X)
    (valid : localBound f q d c x) (wrong : eval f n x ≠ y)
    (a : Finset (V T n)) (pass : ∀ r ∈ a, accepts c x y r) : bound q d a := by
  induction c generalizing x with
  | stop =>
    exact ComparisonRisk.none _ _ _ fun r hr => wrong (pass r hr)
  | @send l z ok next ih =>
    let e : T × V T l ≃ V T (l+1) := Fin.consEquiv (fun _ => T)
    let b := a.map e.symm.toEmbedding
    have goes : ∀ r ∈ b, r.1 ∈ ok ∧ accepts (next r.1) z y r.2 := by
      intro r hr
      have h : e r ∈ a := by
        obtain ⟨s,hs,he⟩ := mem_map.mp hr
        change e.symm s = r at he
        simpa [← he]
      have hp := pass (e r) h
      simpa [accepts,e,Fin.consEquiv] using hp
    have hb : bound q d b := by
      rcases valid with ⟨here,more⟩
      by_cases hz : z = f l x
      · refine ComparisonRisk.liftLast b _ _ fun t => ih t z (more t) ?_ _ ?_
        · rw [hz]
          exact wrong
        · intro u hu
          exact (goes (t,u) (mem_filter.mp hu).2).2
      exact ComparisonRisk.liftFirst b ok q d (here hz) fun r hr => (goes r hr).1
    unfold bound at *
    rw [← Fintype.card_congr e]
    simpa only [b,card_map] using hb

section Products
variable [Fintype F] [DecidableEq F] [Fintype I] [DecidableEq I]

/-- At each incorrect state transition a fixed false residual must
survive the indicated product test. This excludes any untested cause
of a wrong state, including an unchecked rounding or boundary. -/
def certified (f : ℕ → X → X) (s : S) :
    {l : ℕ} → Chain (Tags F I m n × V F k) X l → X → Prop
  | _, .stop, _ => True
  | j+1, .send z ok next, x =>
    (z ≠ f j x →
      ∃ (t : I → Fin m → Table n F)
        (tree : Tags F I m n → ScaleScreen.Batch F S k)
        (init : Tags F I m n → S → F),
        (∀ i u, (t i u).arity ≤ 24) ∧ (∃ i, Entry.wrong (t i)) ∧
        (∀ a, init a s = value t a) ∧
        (∀ r ∈ ok, ScaleScreen.follow (tree r.1) (init r.1) r.2 s = 0)) ∧
    ∀ a, certified f s (next a) z

/--
id: F1592
from: [I0236, F0614, F1590, F1591]
keywords: [linked products, local tapes, quadratic sumcheck, factorized destination tags]

For residuals with up to ten row, ten time and four layer bits,
at most twenty column rounds and two tag draws, a wrong final answer
has conditional loss at most 66 field units, regardless of the number
of linked blocks. Each false transition needs the stated certificate.
-/
theorem products {l : ℕ} (h : Good F 1) (s : S) (f : ℕ → X → X) (col : k ≤ 20)
    (c : Chain (Tags F I m n × V F k) X l) (x y : X)
    (proof : certified f s c x) (wrong : eval f l x ≠ y)
    (a : Finset (V (Tags F I m n × V F k) l)) (pass : ∀ r ∈ a, accepts c x y r) :
    bound (Q F) 66 a := by
  refine chain f c x y ?_ wrong a pass
  clear pass a wrong
  induction c generalizing x with
  | stop => trivial
  | @send j z ok next ih =>
    obtain ⟨here,more⟩ := proof
    refine ⟨fun hz => ?_, fun r => ih r z (more r)⟩
    obtain ⟨t,tree,init,small,bad,start,endp⟩ := here hz
    exact Entry.weaker (risk h s t small bad tree init start ok endp) (by omega)
end Products
end
end Akita.LayerGroups
