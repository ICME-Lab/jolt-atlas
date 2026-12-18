import Akita.Q4State

/-! I0789. Derive the even updates and the deterministic trace
implication at the first useful cut through the application. -/
namespace Akita.Q4Even
open Q4State Q4Raw Q4Packing Q4Field Q4Semantics Q4Request Q4Digits
  Q4Histogram SharedDivisor Finset
open scoped Q4Field
noncomputable section
variable {k : ℕ} (a : Candidate k)

def residual (g : Head) (t : ℕ) : Bool → Base
  | false => (∑ j, now a g t j)-(4096-att a.x g t 2)
  | true => (∑ j, before a g t j)-(4097+att a.x g t 3)
def Mass := ∀ g t, t<1024 → ∀ b, residual a g t b=0

def qpos (l : Layer) (j t : ℕ) (i : Q4Head.J) := site (2048+12*l.val+j/4) t (128*j+i.val)
def biased (l : Layer) (j t : ℕ) (p : Q4Head.Projection) (i : Q4Head.J) : Base :=
  ((Q4Head.raw p (h a (2*l.val) t) i+32768:ℤ):Base)-65536*(y a.x l j t i:Base)
def REM (z : Q4Words.Source) (l : Layer) (j t : ℕ) (p : Q4Head.Projection) :=
  ∀ i, z.word (qpos l j t i)=biased a l j t p i
def QKV (z : Q4Words.Source) := ∀ l t, t<1024 →
  (∀ j, REM a z l j.val t ((a.m.attention l).query j)) ∧
  (∀ j, REM a z l (32+j.val) t ((a.m.attention l).key j)) ∧
  (∀ j, REM a z l (40+j.val) t ((a.m.attention l).value j))

def Twist := ∀ l t, t<1024 →
  (∀ j, Q4Head.Checks ((a.m.attention l).queryPhase t)
    (Q4Head.restore ((a.m.attention l).query j) (y a.x l j.val t)) (rot a.x l j.val t)) ∧
  (∀ j, Q4Head.Checks ((a.m.attention l).keyPhase t)
    (Q4Head.restore ((a.m.attention l).key j) (y a.x l (32+j.val) t))
    (rot a.x l (32+j.val) t))

variable {a} {z : Q4Words.Source} {v : Input}

/--
id: F6024
from: [I0789, F6016, F6019, F5861]
keywords: [virtual QKV remainder, signed quotient, head plane, projection, bias]

The 432 virtual remainder planes supply all low words of the
48 heads per layer, with the same signed quotient as the trace.
-/
theorem qkv (ln : Linked a.x z) (ok : Q4Words.valid z)
    (l : Layer) (t j : ℕ) (hj : j<48) (p : Q4Head.Projection)
    (r : REM a z l j t p) : Q4Head.Words p (h a (2*l.val) t) (y a.x l j t) := by
  intro i
  have num : 2048+12*l.val+j/4<3069 := by omega
  have d : Q4Words.wide (qpos l j t i)=false := by
    simp only [Q4Words.wide,qpos,site,idx,Nat.mod_eq_of_lt
      (show 2048+12*l.val+j/4<4096 by omega),decide_eq_false_iff_not]
    omega
  have c := ok (qpos l j t i)
  rw [d,r] at c
  obtain ⟨m,f,g⟩ := c
  refine ⟨(reads ln ok a.δ a.edits t).2.1 l j hj i,m,f,?_⟩
  rw [Int.cast_add (65536*_ : ℤ),Int.cast_mul,Int.cast_ofNat,g,biased]
  exact (add_sub_cancel ..).symm

/--
id: F6025
from: [I0789, F6019, F6022, F5868]
keywords: [mass slacks, shifted scores, row address, consecutive lookup, inclusive causal]

Both mass sums use the same shift and the same causal keys.
Recover both integer witnesses from the direct planes.
-/
theorem votes (ln : Linked a.x z) (ok : Q4Words.valid z)
    (x : Aligned a v) (e : Valid v) (tests : Mass a)
    (g : Head) (t : ℕ) (ht : t<1024) :
    Q4Mass.RowTest a.m.mass (score a g t) (now a g t) := by
  have b := (reads ln ok a.δ a.edits t).2.2.2 g
  obtain ⟨h0,e0⟩ := b 0 (by decide)
  obtain ⟨h1,e1⟩ := b 1 (by decide)
  obtain ⟨h2,e2⟩ := b 2 (by decide)
  obtain ⟨h3,e3⟩ := b 3 (by decide)
  refine ⟨_,_,_,_,before a g t,h0,h1,h2,h3,?_,?_,?_⟩
  · intro j
    simp only [Int.cast_sub,Int.cast_add,Int.cast_mul,Int.cast_pow,Int.cast_ofNat,
      e0,e1,B]
    exact address a v x e g t ht j
  · rw [Int.cast_sub,e2,Int.cast_ofNat]
    exact sub_eq_zero.mp (tests g t ht false)
  · rw [Int.cast_add,e3,Int.cast_ofNat]
    exact sub_eq_zero.mp (tests g t ht true)

/--
id: F6026
from: [I0789, F6024, F6025, F5872]
keywords: [actual query key value, grouped heads, centered mass, common causal prefix, even stage]

All grouped heads reuse the same key and value from time j.
No new choice of v, q, k, mass or output update is made here.
-/
theorem even (ln : Linked a.x z) (ok : Q4Words.valid z)
    (x : Aligned a v) (e : Valid v) (tests : Mass a) (rem : QKV a z) (turn : Twist a)
    (l : Layer) (t : ℕ) (ht : t<1024) :
    Q4Attention.Checks a.m.mass (a.m.attention l)
      (fun j : Q4Mass.Time t => h a (2*l.val) j.val) (heads a l t)
      ((trace a).inc (2*l.val) t) := by
  have len (j : Q4Mass.Time t) : j.val<1024 := by unfold Q4Mass.Time at j; omega
  refine ⟨fun i => qkv ln ok l t i.val (by omega) _ ((rem l t ht).1 i),
    fun i j => qkv ln ok l j.val (32+i.val) (by omega) _ ((rem l _ (len j)).2.1 i),
    fun i j => qkv ln ok l j.val (40+i.val) (by omega) _ ((rem l _ (len j)).2.2 i),
    (turn l t ht).1,fun i j => (turn l _ (len j)).2 i,
    fun q => votes ln ok x e tests (l,q) t ht,?_⟩
  intro i
  have d : layer (2*l.val)=l := by unfold layer; ext; dsimp; omega
  change delta a (2*l.val) t i=_
  rw [delta,if_pos (by omega),d]
  rfl

def Rows (a : Candidate k) :=
  ∀ s≤72, ∀ t<live a.r, Q4Direction.Valid s (state a s t) (h a s t)
def Pages (a : Candidate k) :=
  ∀ j<a.r.response, Screen a.m (h a 72 (a.r.prompt+j-1)) (a.page j)

/--
id: F6027
from: [I0789, F6020, F6023, F6026, F5876]
keywords: [integrated trace, registered integer model, full prefix, 36 layers, deterministic assembly]

At this cut the remaining assumptions are the two mass sums,
the rotary checks, the row and screen identities and the listed
physical layout conditions. State transitions are consequences.
-/
theorem common (ln : Linked a.x z) (ok : Q4Words.valid z)
    (x : Aligned a v) (e : Valid v) (tests : Mass a) (rem : QKV a z) (turn : Twist a)
    (r : Rows a) (p : Pages a) : Checks a.m a.r (trace a) := by
  have len {i : ℕ} (hi : i<live a.r) := lt_of_lt_of_le hi a.r.fit
  exact ⟨fun t _ => (spine a).1 t, fun s _ t _ => (spine a).2 s t, r,
    fun l t ht => even ln ok x e tests rem turn l t (len ht),
    fun l t ht => odd a v x e z ln ok l t (len ht),p,fun _ _ => rfl⟩

end
end Akita.Q4Even
