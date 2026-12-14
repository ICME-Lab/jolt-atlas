import Akita.Suffix
import Akita.RationalGrid

/-! Difference messages and the two boundaries of an interactive reduction.
This models the algebra assuming consistency of the actual terminal reads.
Prover messages may depend on the full history of earlier draws. -/
namespace Akita.Transcript
open Tagged RowCheck Suffix Finset Polynomial

variable {F : Type*} [Field F] {n k : ℕ}
noncomputable section

-- Degree k+1. The verifier reconstructs index one from the previous sum.
def atIndex (i : Fin (k+2)) : F := (i.val : F)
def Good (F : Type*) [Field F] (k : ℕ) : Prop :=
  Function.Injective (atIndex (F:=F) (k:=k))

/--
id: F0604
from: [I0139]
keywords: [sumcheck transcript, interactive soundness, grid points]

The protocol grid up to degree k+1 consists of distinct field elements under the stated characteristic bound.
-/
theorem good {p : ℕ} [CharP F p] (hp : k+1 < p) : Good F k := by
  intro i j eq
  exact Fin.ext (CharP.natCast_injOn_Iio F p (show i.val < p by omega)
    (show j.val < p by omega) eq)

def fill (z : F) (m : V F (k+1)) (i : Fin (k+2)) :=
  if i.val = 1 then z - m 0 else m ⟨i.val-1, by omega⟩

def roundPoly (z : F) (m : V F (k+1)) : F[X] :=
  Lagrange.interpolate univ atIndex (fill z m)

/--
id: F0605
from: [I0139]
keywords: [sumcheck transcript, interactive soundness, interpolation difference]

Subtracting the correct interpolant commutes with reconstructing the omitted sample.
-/
theorem difference (a b : F) (sent honest : V F (k+1)) :
    roundPoly a sent - roundPoly b honest = roundPoly (a-b) (sent-honest) := by
  have h : fill a sent - fill b honest = fill (a-b) (sent-honest) := by
    funext i
    simp only [Pi.sub_apply,fill]
    split <;> ring
  unfold roundPoly
  rw [← map_sub,h]

/--
id: F0606
from: [I0139]
keywords: [sumcheck transcript, interactive soundness, omitted sample]

Recovering the omitted sample does not raise the degree budget.
-/
theorem degree (h : Good F k) (z : F) (m : V F (k+1)) :
    (roundPoly z m).natDegree ≤ k+1 := by
  apply natDegree_le_of_degree_le
  simpa only [card_univ,Fintype.card_fin,Nat.add_sub_cancel] using
    (Lagrange.degree_interpolate_le (s:=Finset.univ) (v:=atIndex) (fill z m) (Function.Injective.injOn h))

/--
id: F0607
from: [I0139]
keywords: [sumcheck transcript, interactive soundness, Boolean sum]

The discrepancy at zero plus the reconstructed discrepancy at one is exactly the incoming error.
-/
theorem booleanSum (h : Good F k) (z : F) (m : V F (k+1)) :
    (roundPoly z m).eval 0 + (roundPoly z m).eval 1 = z := by
  have e (i : Fin (k+2)) : (roundPoly z m).eval (atIndex i) = fill z m i :=
    Lagrange.eval_interpolate_at_node (fill z m) (Function.Injective.injOn h) (mem_univ _)
  have left : (roundPoly z m).eval 0 = m 0 := by
    simpa [fill,atIndex] using e ⟨0, by omega⟩
  have right : (roundPoly z m).eval 1 = z - m 0 := by
    simpa [fill,atIndex] using e ⟨1,by omega⟩
  rw [left,right,add_sub_cancel]

/--
id: F0608
from: [I0139, F0607]
keywords: [sumcheck transcript, interactive soundness, nonzero polynomial]

Arbitrary transmitted samples cannot make the discrepancy polynomial identically zero for a false incoming sum.
-/
theorem nonzero (h : Good F k) (z : F) (m : V F (k+1)) (hz : z ≠ 0) :
    roundPoly z m ≠ 0 := by
  intro bad
  have v := booleanSum h z m
  simp only [bad,eval_zero,zero_add] at v
  exact hz v.symm

-- A difference at a node is fixed before the draw at that node.
inductive Messages (F : Type*) (k : ℕ) : ℕ → Type _
  | done : Messages F k 0
  | step {n} (samples : V F (k+1)) (next : F → Messages F k n) : Messages F k (n+1)

def run : {n : ℕ} → Messages F k n → F → V F n → F
  | 0, .done, z, _ => z
  | _+1, .step m more, z, r =>
    run (more (r 0)) ((roundPoly z m).eval (r 0)) (Fin.tail r)

def play (h : Good F k) : {n : ℕ} → Messages F k n → F → Play F (k+1) n
  | 0, .done, _ => .done
  | _+1, .step m more, z =>
    .step (roundPoly z m) (degree h z m)
      (fun r => play h (more r) ((roundPoly z m).eval r))

variable [DecidableEq F]

/--
id: F0609
from: [I0139, F0606, F0608]
keywords: [sumcheck transcript, interactive soundness, adaptive challenges]

Any adaptive difference transcript that erases an error must encounter a root in its derived tree.
-/
theorem lost (h : Good F k) (t : Messages F k n) (z : F) (r : V F n)
    (hz : z ≠ 0) (out : run t z r = 0) : 0 < miss (play h t z) r := by
  induction t generalizing z with
  | done => exact (hz out).elim
  | step m next ih =>
    rw [play,miss]
    split
    · exact Nat.zero_lt_one
    · rename_i hn
      have hy : (roundPoly z m).eval (r 0) ≠ 0 :=
        fun e => hn ((mem_roots (nonzero h z m hz)).mpr e)
      exact ih (r 0) _ (Fin.tail r) hy out

abbrev Faces (F : Type*) := Fin 114 → Row 6 → F

-- The two offsets can be nonlinear functions of the respective claims.
-- swap is fixed before rho. Each set of planes is fixed before its six tests.
structure Diagram (F : Type*) [Field F] where
  first : Messages F 8 10
  down : V F 10 → V F 84
  swap : V F 10 → V F 84
  adjust : V F 10 → V F 84 → F
  second : V F 10 → V F 84 → Messages F 8 8
  faces : V F 10 → V F 84 → V F 8 → Faces F
  sent : V F 10 → V F 84 → V F 8 → Faces F
  subtract : V F 10 → V F 84 → V F 8 → Faces F → F
  last : V F 10 → V F 84 → V F 8 → Messages F 8 6

variable (g : Diagram F)

def afterTen (z : F) (x : V F 10) :=
  run g.first z x + g.adjust x (g.down x) - g.adjust x (g.swap x)

def startEight (z : F) (x : V F 10) (v : V F 84) :=
  afterTen g z x + AffineBatch.form (g.swap x - g.down x) v

def afterEighteen (z : F) (x : V F 10) (v : V F 84) (y : V F 8) :=
  run (g.second x v) (startEight g z x v) y +
    g.subtract x v y (g.faces x v y) - g.subtract x v y (g.sent x v y)

def terminal (z : F) (p : Body F) : Prop :=
  let (x,v,y,r) := p
  run (g.last x v y) (afterEighteen g z x v y) r = 0 ∧
    ∀ b, (∑ i, g.sent x v y b i * eqWeight r i) =
      ∑ i, g.faces x v y b i * eqWeight r i

/--
id: F0610
from: [I0139, F0536]
keywords: [sumcheck transcript, interactive soundness, down vector]

A changed down vector has a nonzero fresh coefficient. An unchanged vector preserves the preexisting error.
-/
theorem downNonzero (z : F) (x : V F 10) (h : run g.first z x ≠ 0) :
    g.swap x - g.down x ≠ 0 ∨ afterTen g z x ≠ 0 := by
  by_cases same : g.swap x = g.down x
  · right
    simpa only [afterTen,same,add_sub_cancel_right] using h
  · exact Or.inl (sub_ne_zero.mpr same)

omit [DecidableEq F] in
/--
id: F0611
from: [I0139, F0177]
keywords: [sumcheck transcript, interactive soundness, plane claims]

Exact plane claims preserve all previous error even for nonlinear retirement formulas.
-/
theorem planes (z : F) (x : V F 10) (v : V F 84) (y : V F 8)
    (e : ∀ b i, g.sent x v y b i - g.faces x v y b i = 0) :
    afterEighteen g z x v y = run (g.second x v) (startEight g z x v) y := by
  have same : g.sent x v y = g.faces x v y := funext fun b =>
    funext fun i => sub_eq_zero.mp (e b i)
  rw [afterEighteen,same,add_sub_cancel_right]

variable [Fintype F]

/--
id: F0612
from: [I0139, F0538, F0609, F0610, F0611]
keywords: [sumcheck transcript, interactive soundness, terminal equations]

The two terminal equations imply the suffix guards for every choice of the adaptive sample and claim functions.
-/
theorem guarded (h : Good F 8) (z : F) (hz : z ≠ 0) (s : Finset (Body F))
    (accept : ∀ p ∈ s, terminal g z p) : Guards s := by
  refine ⟨play h g.first z, ?_⟩
  intro x hx
  have left : run g.first z x ≠ 0 := fun e =>
    hx (mem_filter.mpr ⟨mem_univ _,lost h g.first z x hz e⟩)
  refine ⟨afterTen g z x, g.swap x - g.down x, downNonzero g z x left, ?_⟩
  intro v hv
  refine ⟨play h (g.second x v) (startEight g z x v), ?_⟩
  intro y hy
  have middle : run (g.second x v) (startEight g z x v) y ≠ 0 := fun e =>
    hy (mem_filter.mpr ⟨mem_univ _,lost h (g.second x v) _ y hv e⟩)
  have final (r : V F 6) (hr : r ∈ sectionAt (sectionAt (sectionAt s x) v) y) :
      terminal g z (x,v,y,r) :=
    accept _ (by simpa only [sectionAt,mem_filter,mem_univ,true_and] using hr)
  refine ⟨fun b i => g.sent x v y b i - g.faces x v y b i,
    play h (g.last x v y) (afterEighteen g z x v y), ?_, ?_⟩
  · intro r hr b
    simp only [sub_mul,sum_sub_distrib,(final r hr).2 b,sub_self]
  · intro ok r hr
    have nz : afterEighteen g z x v y ≠ 0 := (planes g z x v y ok).symm ▸ middle
    exact mem_filter.mpr ⟨mem_univ _,lost h _ _ _ nz (final r hr).1⟩

/--
id: F0613
from: [I0139, F0539, F0612]
keywords: [sumcheck transcript, interactive soundness, acceptance bound]

With correct terminal reads and an initially false body sum, accepting at most 217 field units follows directly from the message model.
-/
theorem cap (h : Good F 8) (z : F) (hz : z ≠ 0) (s : Finset (Body F))
    (accept : ∀ p ∈ s, terminal g z p) : bound (Q F) 217 s :=
  body s (guarded g h z hz s accept)

end
end Akita.Transcript
