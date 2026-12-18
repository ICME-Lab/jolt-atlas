import Akita.Q4Attention
import Akita.Q4Gate
import Akita.Q4Request

/-! I0783. Deterministic boundary of Q4Head38. All assumptions below
are word, lookup, moment, registration and modular arithmetic checks
on a common trace. No assumption about an honest author run. -/
namespace Akita.Q4Semantics
open Finset Q4Digits Q4Direction Q4Request Q4Ranking SquaredRadius
open Q4Mass (Time last)
open Q4Screen (Word)
noncomputable section
variable {k : ℕ}

structure Network (k : ℕ) where
  model : Model
  attention : Fin 36 → Q4Attention.Weights
  ff : Fin 36 → Q4Gate.Weights
  mass : Q4Mass.Table
  activation : Q4Gate.Table
  policy : ℕ → (Fin k → Word × ℤ) → Word
  keep : k=1 ∨ k=20

def layer (s : ℕ) : Fin 36 := ⟨(s/2)%36,by omega⟩

def step (m : Network k) (s : ℕ) : Causal.Layer Row :=
  fun i x =>
    let h := fun j => direction s (x j)
    x (last i) + if s%2=0 then
      Q4Attention.update m.mass (m.attention (layer s)) h
    else Q4Gate.update m.activation (m.ff (layer s)) (h (last i))

def machine (m : Network k) : Machine k :=
  ⟨m.model,step m,direction 72,m.policy,m.keep⟩

structure Trace (k : ℕ) where
  state : ℕ → ℕ → Fin 2560 → Z
  height : ℕ → ℕ → Row
  inc : ℕ → ℕ → Fin 2560 → Z
  heads : Fin 36 → (n : ℕ) → Q4Attention.Trace n
  page : ℕ → Page k
  out : ℕ → Word

def Screen (m : Network k) (h : Row) (p : Page k) : Prop :=
  Q4Screen.Words p.q ∧ Q4Screen.Checks p.header (Q4Screen.gained m.model.gain h) p.q ∧
  (∀ i ∈ p.ids, (p.raw i:Z)=(HeadCover.dot (m.model.embedding i)
    (Q4Screen.gained m.model.gain h):Z)) ∧
  ∀ i ∉ p.ids, ∃ x : ℤ, (0≤x ∧ x<2^20) ∧
    (Q4Screen.margin (m.model.embedding i) p.q p.header.step (m.model.radius i) p.header.e
      (Q4Screen.score (p.raw (p.ranked (k-1)))):Z)=x

structure Checks (m : Network k) (r : Request) (t : Trace k) : Prop where
  init : ∀ i<live r, ∀ a, t.state 0 i a=(start m.model (tape r i) a:Z)
  prefixEq : ∀ s<72, ∀ i<live r, ∀ a, t.state (s+1) i a=t.state s i a+t.inc s i a
  dirs : ∀ s≤72, ∀ i<live r, Valid s (t.state s i) (t.height s i)
  even : ∀ l : Fin 36, ∀ i<live r,
    Q4Attention.Checks m.mass (m.attention l)
      (fun j : Time i => t.height (2*l.val) j.val) (t.heads l i) (t.inc (2*l.val) i)
  odd : ∀ l : Fin 36, ∀ i<live r,
    Q4Gate.Reads m.activation (m.ff l) (t.height (2*l.val+1) i) (t.inc (2*l.val+1) i)
  screen : ∀ j<r.response, Screen m (t.height 72 (r.prompt+j-1)) (t.page j)
  policy : ∀ j<r.response, t.out j=m.policy j (posted (t.page j))

def Rep (t : Trace k) (s i : ℕ) (x : Row) :=
  Signed (t.state s i) x ∧ direction s x=t.height s i ∧
    energy (t.height s i)≤cap s ∧ ∃ p, First x s p

/--
id: F5873
from: [I0783, F5855, O0417]
keywords: [embedding, Q12, Q40, signed source, initial direction]

The tied radius alone suffices to lift the initial Q40 embedding.
-/
theorem initial (m : Network k) (r : Request) (t : Trace k) (e : Checks m r t)
    (i : ℕ) (hi : i<live r) : Rep t 0 i (start m.model (tape r i)) := by
  let a := tape r i
  have b (j : Fin 2560) : |start m.model a j|≤2^42 := by
    have y : (m.model.embedding a j)^2≤HeadCover.sq (m.model.embedding a) :=
      single_le_sum (f:=fun l => (m.model.embedding a l)^2) (fun _ _ => sq_nonneg _) (mem_univ j)
    have lim := m.model.ceiling a
    have h := (y.trans (m.model.cover a)).trans (pow_le_pow_left₀ lim.1 lim.2 2)
    rw [← sq_abs] at h
    have abs : |m.model.embedding a j|≤6575 := by
      unfold Q4Screen.Wmax at h
      nlinarith
    unfold start
    rw [abs_mul,abs_of_nonneg (by decide : (0:ℤ)≤2^28)]
    omega
  have f := advance _ _ _ (0:Row) _ _ (e.dirs 0 (by decide) i hi)
    (fun _ => by exact show |(0:ℤ)|<2^57 by decide) b (by decide)
    (fun j => by rw [Pi.zero_apply,zero_add]; exact e.init i hi j)
  rw [zero_add] at f
  exact f

/--
id: F5874
from: [I0783, F5860, F5872]
keywords: [causal prefix, alternating stage, integer reference, representation invariant]

Advance the invariant by the actual parity-dependent layer,
using only that position and its causal predecessors.
-/
theorem progress (m : Network k) (r : Request) (t : Trace k) (e : Checks m r t)
    (s : ℕ) (hs : s<72) (i : ℕ) (hi : i<live r) (x : Time i → Row)
    (h : ∀ j, Rep t s j.val (x j)) : Rep t (s+1) i (step m s i x) := by
  have len : i<1024 := lt_of_lt_of_le hi r.fit
  have prev : Signed (t.state s i) (x (last i)) := (h (last i)).1
  have z : (fun j => direction s (x j))=(fun j => t.height s j.val) :=
    funext fun j => (h j).2.1
  have cap' (j : Time i) := (h j).2.2.1
  have link := e.prefixEq s hs i hi
  have row := e.dirs _ hs i hi
  dsimp only [step]
  rw [z]
  by_cases c : s%2=0
  · rw [if_pos c]
    have q : 2*(layer s).val=s := by unfold layer; dsimp; omega
    have g := e.even (layer s) i hi
    rw [q] at g
    have eq := Q4Attention.transition m.mass (m.attention (layer s)) (s/2)
      (fun j : Time i => t.height s j.val) (t.heads (layer s) i) (x (last i))
      (t.height (s+1) i) (t.state s i) (t.state (s+1) i) (t.inc s i) prev len
    rw [show 2*(s/2)=s by omega] at eq
    exact eq cap' g link row
  · rw [if_neg c]
    have q : 2*(layer s).val+1=s := by unfold layer; dsimp; omega
    have g := e.odd (layer s) i hi
    rw [q] at g
    have eq := Q4Gate.transition m.activation (m.ff (layer s)) (s/2)
      (x (last i)) (t.height s i) (t.height (s+1) i)
      (t.state s i) (t.state (s+1) i) (t.inc s i) prev
    rw [show 2*(s/2)+1=s by omega,show 2*(s/2)+2=s+1 by omega] at eq
    rw [(h (last i)).2.1]
    exact eq (cap' (last i)) g link row

/--
id: F5875
from: [I0783, F3770, F5873, F5874]
keywords: [all layers, compatible directions, supported states, live rows]

Every live state is identified as an integer, and all 73
direction calls have a least passing point. The default is unreachable.
-/
theorem states (m : Network k) (r : Request) (t : Trace k) (e : Checks m r t) :
    ∀ s≤72, ∀ i<live r,
    Rep t s i (Causal.forward (step m) (start m.model ∘ tape r) s i) :=
  ConnectedClaim.carry (step m) (start m.model ∘ tape r) (Rep t) 72 (live r)
    (initial _ _ _ e) (progress _ _ _ e)

/--
id: F5876
from: [I0783, F5841, F5873, F5874, F5854, F5837]
keywords: [strict verification, integer inference, common trace, 36 layers, 4B, full vocabulary]

One common trace satisfying the explicit modular checks determines
every reported prediction. Strict success is equivalent to the claim
for that token tape. This is the deterministic semantic implication.
-/
theorem semantic (m : Network k) (r : Request) (t : Trace k) (e : Checks m r t) :
    (∀ j<r.response, t.out j=predict (machine m) r j) ∧
      (accepts r t.out ↔ claim (machine m) r) := by
  refine connect (machine m) r t.out (Rep t) (initial _ _ _ e) (progress _ _ _ e) ?_
  intro j hj x h
  obtain ⟨a,b,c,d⟩ := e.screen j hj
  have s : (machine m).finalRow x=t.height 72 (r.prompt+j-1) := h.2.1
  refine ⟨t.page j,?_,e.policy j hj⟩
  rw [s]
  exact ⟨h.2.2.1,a,b,c,d⟩

/--
id: F5877
from: [I0783, F5876]
keywords: [paired soundness, continuation, same report, component fault, common trace]

Whichever continuation supplies the common modular trace suffices.
Thus a false positive with shared decisions forces absence of such
a trace for each continuation, without any independence assumption.
-/
theorem eitherLane (m : Network k) (r : Request) (u v : Trace k)
    (same : ∀ j<r.response, u.out j=v.out j) (yes : accepts r u.out)
    (bad : ¬claim (machine m) r) : ¬Checks m r u ∧ ¬Checks m r v := by
  have y : accepts r v.out :=
    ⟨fun j hj => (same j hj).symm.trans (yes.1 j hj),yes.2⟩
  exact ⟨fun x => bad ((semantic m r u x).2.mp yes),
    fun x => bad ((semantic m r v x).2.mp y)⟩

end
end Akita.Q4Semantics
