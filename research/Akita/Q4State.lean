import Akita.Q4Raw

/-! I0789. The candidate exists for every early signed table. None of
its definitions depend on later advice, poles, or a correct inference. -/
namespace Akita.Q4State
open Q4Field Q4Raw Q4Packing Q4Labels Q4Semantics Q4Digits Q4Request Q4Ranking
  Q4Histogram SquaredRadius Finset
open scoped Q4Field
noncomputable section
variable {k : ℕ}

structure Candidate (k : ℕ) where
  m : Network k
  r : Request
  x : Raw
  δ : Edits
  edits : Edited δ
  page : ℕ → Page k

variable (a : Candidate k)
def book : Book := ⟨Q4Raw.ext a.x,a.m.activation,a.m.mass⟩
def h := height a.x a.δ
def score (g : Head) (t : ℕ) (j : Q4Mass.Time t) :=
  dot (rot a.x g.1 g.2.val t)
    (rot a.x g.1 (32+(Q4Attention.group g.2).val) j.val)
def gap (g : Head) (t : ℕ) (j : Q4Mass.Time t) :=
  att a.x g t 0+65536*att a.x g t 1-2^31-(score a g t j:Base)
def now (g : Head) (t : ℕ) (j : Q4Mass.Time t) := here (book a) (gap a g t j)
def before (g : Head) (t : ℕ) (j : Q4Mass.Time t) := prev (book a) (gap a g t j)

def heads (l : Layer) (t : ℕ) : Q4Attention.Trace t where
  q q := y a.x l q.val t
  k b j := y a.x l (32+b.val) j.val
  v b j := y a.x l (40+b.val) j.val
  qr q := rot a.x l q.val t
  kr b j := rot a.x l (32+b.val) j.val
  u q := now a (l,q) t

def argument (l : Layer) (t : ℕ) (j : Q4Gate.J) : Base :=
  dot (h a (2*l.val+1) t) ((a.m.ff l).gate j)
def label (l : Layer) (t : ℕ) (j : Q4Gate.J) : Base :=
  Q4Early.atKey a.m.activation (Q4Raw.ext a.x) (argument a l t j)
def up (l : Layer) (t : ℕ) (j : Q4Gate.J) : Base :=
  dot (h a (2*l.val+1) t) ((a.m.ff l).up j)
def ffn (l : Layer) (t : ℕ) (i : Channel) :=
  ∑ j, ((a.m.ff l).down i j:Base)*(up a l t j*label a l t j)
def val (l : Layer) (t : ℕ) (c : Q4Attention.Channel) :=
  Q4Attention.rawValue (a.m.attention l) (heads a l t) c
def attention (l : Layer) (t : ℕ) (i : Channel) : Base :=
  64*∑ c, ((a.m.attention l).output i c:Base)*
    Q4Attention.center (now a (l,c.1) t) (val a l t c)

def delta (s t : ℕ) : Channel → Base :=
  if s%2=0 then attention a (layer s) t else ffn a (layer s) t
def state (s t : ℕ) (i : Channel) : Base :=
  (start a.m.model (tape a.r t) i:Base)+∑ l ∈ range s, delta a l t i
def trace : Trace k where
  state := state a
  height := h a
  inc := delta a
  heads := heads a
  page := a.page
  out j := a.m.policy j (posted (a.page j))

def source : Q4Packing.Site → E
  | .inl (l,t,j) => code false (argument a l t.val j)
  | .inr (g,⟨t,j⟩) => code true (gap a g t.val j)
def key := source a ∘ locate.symm
def Aligned (v : Input) := v.b=book a ∧ v.s=univ ∧ v.u=key a

/--
id: F6020
from: [I0789, F5873, F5874]
keywords: [constructed prefix, embedding, causal state, additive update, full history]

The same candidate realizes the initial and every successive state
at every position. No intermediate state is chosen by a later author.
-/
theorem spine :
    (∀ t i, (trace a).state 0 t i=(start a.m.model (tape a.r t) i:Base)) ∧
    ∀ s t i, (trace a).state (s+1) t i=(trace a).state s t i+(trace a).inc s t i := by
  simp only [trace,state,range_zero,sum_empty,add_zero,sum_range_succ,add_assoc,and_self,
    implies_true]

/--
id: F6021
from: [I0789, F6007, F5930, F5931]
keywords: [typed support, complete enumeration, gate and gap, physical source]

A single support statement supplies a dictionary location for
every gate and every causal score, including its diagonal.
-/
theorem support (v : Input) (x : Aligned a v) (e : Valid v) (i : Q4Packing.Site) :
    ∃ j, addr (book a) (Q4Labels.unpack j)=source a i := by
  have u := e.1 (locate i) (by rw [x.2.1]; exact mem_univ _)
  rw [x.1,x.2.2,key,Function.comp_apply,Equiv.symm_apply_apply,domain] at u
  obtain ⟨j,_,h⟩ := mem_image.mp u
  exact ⟨j,h⟩

/--
id: F6022
from: [I0789, F5930, F6021]
keywords: [gap, two consecutive masses, all past positions, typed dictionary]

An arbitrary head and an arbitrary causal key now address two
consecutive mass labels of the same registered table.
-/
theorem address (v : Input) (x : Aligned a v) (e : Valid v) (g : Head)
    (t : ℕ) (ht : t<1024) (j : Q4Mass.Time t) :
    Q4Mass.Address a.m.mass (gap a g t j) (now a g t j) (before a g t j) := by
  obtain ⟨i,u⟩ := support a v x e (.inr (g,⟨⟨t,ht⟩,j⟩))
  exact Q4Labels.gap (book a) _ i u

/--
id: F6023
from: [I0789, F5931, F6018, F6021, F5860]
keywords: [activation, complete gate, post-range, odd step, true down projection]

The candidate's odd update satisfies all gate obligations. The
proof uses the registered activation both in the support and
in the common state. Its magnitude is lifted later by F5860.
-/
theorem odd (v : Input) (x : Aligned a v) (e : Valid v)
    (z : Q4Words.Source) (ln : Linked a.x z) (ok : Q4Words.valid z)
    (l : Layer) (t : ℕ) (ht : t<1024) :
    Q4Gate.Reads a.m.activation (a.m.ff l) (h a (2*l.val+1) t)
      ((trace a).inc (2*l.val+1) t) := by
  refine ⟨label a l t,fun j => ?_,?_⟩
  · obtain ⟨i,u⟩ := support a v x e (.inl (l,⟨t,ht⟩,j))
    exact Q4Labels.gate (book a) (bounded ln ok).1 _ i u
  intro i
  have d : layer (2*l.val+1)=l := by unfold layer; ext; dsimp; omega
  change delta a (2*l.val+1) t i=_
  rw [delta,if_neg (by omega),d]
  rfl

end
end Akita.Q4State
