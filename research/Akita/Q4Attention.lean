import Akita.Q4Mass

/-! I0783. Exact single-site grouped query attention from word and
moment checks, paired gap coverage and a centered modular Value sum. -/
namespace Akita.Q4Attention
open Finset Q4Digits Q4Direction Q4Head Q4Mass SquaredRadius
noncomputable section

abbrev Q := Fin 32
abbrev KV := Fin 8
abbrev Channel := Q × J
abbrev Limit : ℤ := 59301929775267840

def group (q : Q) : KV := ⟨q.val/4,by omega⟩

structure Weights where
  query : Q → Projection
  key : KV → Projection
  value : KV → Projection
  queryPhase : ℕ → Phase
  keyPhase : ℕ → Phase
  output : Fin 2560 → Channel → ℤ
  cost : ∀ i, 64*(4096*(∑ c, |output i c| * (value (group c.1)).mag c.2))≤Limit

variable {n : ℕ}

def query (m : Weights) (h : Time n → Row) (q : Q) :=
  turn (m.queryPhase n) (project (m.query q) (h (last n)))

def key (m : Weights) (h : Time n → Row) (q : Q) (t : Time n) :=
  turn (m.keyPhase t.val) (project (m.key (group q)) (h t))

def value (m : Weights) (h : Time n → Row) (c : Channel) (t : Time n) :=
  project (m.value (group c.1)) (h t) c.2

def score (m : Weights) (h : Time n → Row) (q : Q) (t : Time n) :=
  dot (query m h q) (key m h q t)

def update (r : Table) (m : Weights) (h : Time n → Row) : Row :=
  fun i => 64*∑ c, m.output i c*(∑ j, fill r (score m h c.1) j*value m h c j)

structure Trace (n : ℕ) where
  q : Q → Head
  k : KV → Time n → Head
  v : KV → Time n → Head
  qr : Q → Head
  kr : KV → Time n → Head
  u : Q → Time n → Z

def rawValue (m : Weights) (t : Trace n) (c : Channel) (j : Time n) :=
  restore (m.value (group c.1)) (t.v (group c.1) j) c.2

def center (u : Time n → Z) (v : Time n → ℤ) :=
  4096*(v (last n):Z)+∑ j, u j*((v j:Z)-v (last n))

structure Checks (r : Table) (m : Weights) (h : Time n → Row)
    (t : Trace n) (z : Fin 2560 → Z) : Prop where
  qt : ∀ q, Words (m.query q) (h (last n)) (t.q q)
  kt : ∀ k j, Words (m.key k) (h j) (t.k k j)
  vt : ∀ k j, Words (m.value k) (h j) (t.v k j)
  qr : ∀ q, Q4Head.Checks (m.queryPhase n) (restore (m.query q) (t.q q)) (t.qr q)
  kr : ∀ k j, Q4Head.Checks (m.keyPhase j.val) (restore (m.key k) (t.k k j)) (t.kr k j)
  votes : ∀ q, RowTest r (fun j => dot (t.qr q) (t.kr (group q) j)) (t.u q)
  out : ∀ i, z i=64*∑ c, (m.output i c:Z)*center (t.u c.1) (rawValue m t c)

/--
id: F5870
from: [I0783, F5861, F5865, F5868]
keywords: [GQA, grouped query attention, restored Value, score, paired mass]

Each score and centered value is calculated with the designated
KV group. Time ranges over the inclusive causal prefix.
-/
theorem heads (r : Table) (m : Weights) (h : Time n → Row) (t : Trace n)
    (z : Fin 2560 → Z) (len : n<1024) (s : ∀ j, energy (h j)≤High)
    (a : Checks r m h t z) :
    (∀ q j, t.u q j=(piece r (score m h q) j:Z)) ∧
    (∀ c, rawValue m t c=value m h c) ∧
    (∀ c j, |value m h c j|≤(m.value (group c.1)).mag c.2) := by
  have qh (q : Q) := full _ _ _ _ _ (s (last n)) (a.qt q) (a.qr q)
  have kh (k : KV) (j : Time n) := full _ _ _ _ _ (s j) (a.kt k j) (a.kr k j)
  have vh (k : KV) (j : Time n) := projected _ _ _ (s j) (a.vt k j)
  refine ⟨fun q => ?_,fun c => funext fun j =>
    congrFun (vh (group c.1) j).1 c.2,fun c j => (vh (group c.1) j).2 c.2⟩
  have sc : score m h q = fun j => dot (t.qr q) (t.kr (group q) j) := by
    funext j
    unfold score query key
    rw [(qh q).1,(kh _ j).1]
  rw [sc]
  exact recover _ _ _ _ len (qh q).2 (fun j => (kh _ j).2) (a.votes q)

/--
id: F5871
from: [I0783, O0417, F2963, F5869, F5870]
keywords: [centered mass, output matrix, grouped heads, Q34, absolute envelope]

Use the centered modular expression and the nonnegative filled
integer masses for different parts of the same update proof.
-/
theorem read (r : Table) (m : Weights) (h : Time n → Row) (t : Trace n)
    (z : Fin 2560 → Z) (len : n<1024) (s : ∀ j, energy (h j)≤High)
    (a : Checks r m h t z) :
    (∀ i, z i=(update r m h i:Z)) ∧ ∀ i, |update r m h i|≤Limit := by
  obtain ⟨u,v,e⟩ := heads _ _ _ _ _ len s a
  have mass (c : Channel) := diagonal r (score m h c.1) (value m h c)
  constructor
  · intro i
    have obs (c : Channel) : center (t.u c.1) (rawValue m t c)=
        ((∑ j, fill r (score m h c.1) j*value m h c j:ℤ):Z) := by
      rw [(mass c).2.2,v]
      simp only [center,u,Int.cast_add,Int.cast_mul,Int.cast_sub,Int.cast_ofNat,Int.cast_sum]
    rw [a.out]
    simp only [update,Int.cast_mul,Int.cast_ofNat,Int.cast_sum,obs]
  · intro i
    have b := CommonMass.bound (m.output i) (value m h) (fun c => fill r (score m h c.1))
      (fun c => (m.value (group c.1)).mag c.2) 4096
      (fun c => (mass c).1) (fun c => (mass c).2.1) e
    unfold update
    rw [abs_mul,abs_of_nonneg (by decide : (0:ℤ)≤64)]
    exact (mul_le_mul_of_nonneg_left b (by decide : (0:ℤ)≤64)).trans (m.cost i)

/--
id: F5872
from: [I0783, F5855, F5871]
keywords: [even stage, attention, causal update, implicit prefix, integer lift]

The reference attention update and the following odd direction
are both identified, with no assumptions on future positions.
-/
theorem transition (r : Table) (m : Weights) (l : ℕ) (h : Time n → Row)
    (t : Trace n) (x next : Row) (Z0 Z1 z : Fin 2560 → Z)
    (a : Signed Z0 x) (len : n<1024) (s : ∀ j, energy (h j)≤cap (2*l))
    (b : Checks r m h t z) (f : ∀ i, Z1 i=Z0 i+z i) (v : Valid (2*l+1) Z1 next) :
    Signed Z1 (x+update r m h) ∧ direction (2*l+1) (x+update r m h)=next ∧
    energy next≤cap (2*l+1) ∧ ∃ p, First (x+update r m h) (2*l+1) p := by
  rw [show cap (2*l)=High by unfold cap; rw [if_pos (by omega)]] at s
  obtain ⟨u,w⟩ := read _ _ _ _ _ len s b
  exact advance _ _ _ _ _ _ v (fun i => (a i).1) w (by decide)
    (fun i => by rw [f,u,Int.cast_add,(a i).2])

end
end Akita.Q4Attention
