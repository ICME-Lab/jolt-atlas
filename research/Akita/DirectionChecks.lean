import Akita.LooseGuard

/-! I0713, I0714. Shared comparisons, independent of how current
and prior directions are obtained. -/
namespace Akita.DirectionChecks
open Finset RatioDirection RatioBracket CeilingEnergy CeilingGuard
open RetainRow KeepPrice TernaryCell SlantWord OutwardPair
open RoundTie (P)
open SharedDivisor (low)
variable {I : Type*} [Fintype I]

def setup (x : I → Row) (d t : I → ℤ) :=
  group univ t ∧ (∀ i, admissible (t i) (d i)) ∧ ∀ i j, |x i j|≤2^62

def check (x h k : I → Row) (d t s v w : I → ℤ) :=
  (∀ i, word (s i) ∧ word (v i) ∧ word (w i) ∧
    ((-score (x i) (h i) 8192 (d i) : ℤ) : ZMod P)=(first (s i) (v i) : ZMod P) ∧
    ((score (x i) (k i) 8192 (d i-1)-1 : ℤ) : ZMod P)=(second (s i) (w i) : ZMod P)) ∧
  LooseGuard.guard univ t h

def optimal (x h k : Row) (d : ℤ) (a : Finset (Fin 1024)) :=
  (∀ j ∈ a, k j=h j) ∧ (∀ j, legal 8192 (h j) (k j)) ∧
  test x h k 8192 (d-1) d ∧
  score x k 8192 (d-1)=score x (code x (d-1) 1) 8192 (d-1)-price x h d a

/--
id: F5334
from: [I0708, I0713, I0714, F5187, F5190, F5331, F5333, E05111]
keywords: [implicit directions, pooled energy, comparison checks, exact slacks]

The same three words and pooled guard recover both integer slacks
even when shortness is available only in aggregate.
-/
theorem read (x h k : I → Row) (d t s v w : I → ℤ) (cfg : setup x d t)
    (hc : check x h k d t s v w) (raw : ∑ i, charge (t i) (h i)<P)
    (cur : ∀ i, code (x i) (d i) 1=h i) (jump : ∀ i j, |k i j-h i j|≤1) (i : I) :
    test (x i) (h i) (k i) 8192 (d i-1) (d i) ∧
    -score (x i) (h i) 8192 (d i)=first (s i) (v i) ∧
    score (x i) (k i) 8192 (d i-1)-1=second (s i) (w i) := by
  have safe (a : I) := SlantWord.safe _ _ _ (hc.1 a).1 (hc.1 a).2.1 (hc.1 a).2.2.1
  have up := (LooseGuard.pooled_iff univ x h d t (fun a => first (s a) (v a)) cfg.1
    (fun a _ => cfg.2.1 a) raw (fun a _ => cur a) (fun a _ => (safe a).1)
    (fun a _ => (hc.1 a).2.2.2.1)).mp hc.2 i (mem_univ _)
  have hd := cfg.2.1 i
  have small := hd.2.2.1
  obtain ⟨e,g⟩ := safe i
  have a := LooseGuard.prior _ _ _ _ _ _ (by omega : 0<d i) hd.2.2.2.1
    (cur i) (jump i) e g up (hc.1 i).2.2.2.2
  have := e.1
  have := g.1
  exact ⟨⟨cur i,by omega,by omega⟩,up,a⟩

/--
id: F5335
from: [I0706, I0708, I0712, I0713, I0714, F5154, F5187, F5189, F5305, E05107]
keywords: [optimal directions, three-word comparison, exact construction, pooled guard]

Every feasible request has a legal optimal pair and the shared
comparison words. No ordinary ternary address is supplied.
-/
theorem build (x h : I → Row) (d t : I → ℤ) (a : I → Finset (Fin 1024))
    (cfg : setup x d t) (req : ∀ i, allow (x i) (h i) (d i) (a i)) :
    ∃ k s v w, check x h k d t s v w ∧ ∀ i, optimal (x i) (h i) (k i) (d i) (a i) := by
  choose k p using fun i => attain _ _ _ _ (cfg.2.1 i) _ (req i)
  choose s v w g using fun i => SlantCover.cover _ _ (p i).2.2.2.1
  have le (i : I) : 0≤charge (t i) (h i) ∧ charge (t i) (h i)≤524288+allowance (t i) := by
    obtain ⟨l,b,c,e,_⟩ := g i
    have y := (SlantWord.safe _ _ _ l b c).1
    exact CeilingEnergy.window _ _ _ _ _ (cfg.2.1 i) (req i).1 y e.symm
  refine ⟨k,s,v,w,⟨fun i => ?_,?_⟩,fun i =>
    ⟨(p i).1,(p i).2.1,(p i).2.2.1,(p i).2.2.2.2⟩⟩
  · obtain ⟨l,b,c,e,f⟩ := g i
    exact ⟨l,b,c,congrArg (fun z : ℤ => (z : ZMod P)) e.symm,
      congrArg (fun z : ℤ => (z : ZMod P)) f.symm⟩
  · exact ⟨_,⟨sum_nonneg fun i _ => (le i).1,
      (sum_le_sum fun i _ => (le i).2).trans_lt cfg.1.2⟩,rfl⟩

/--
id: F5336
from: [I0684, I0705, I0712, I0713, I0714, F5126, F5127, F5302, E05107]
keywords: [empty retention, exact ceiling, reference direction, ratio certificate]

With no constraints on retentions the price test gives precisely
the original output at the ceiling of the optimal ratio.
-/
theorem output (x h y : Row) (d p q : ℤ) (hd : 1<d) (opt : cert x y 8192 p q) :
    allow x h d ∅ ↔ ((d-1)*q<p ∧ p≤d*q) ∧ code x d 1=h := by
  rw [criterion _ _ _ hd]
  constructor
  · rintro ⟨k,t,_⟩
    exact ⟨sound _ _ _ _ _ _ _ _ _ (by decide) (by omega) opt t,t.1⟩
  · rintro ⟨e,rfl⟩
    exact ⟨_,(bracket x y 8192 (d-1) d p q (by decide) (by omega)
      (by omega) opt).mpr e,by simp⟩

/--
id: F5337
from: [I0712, I0713, I0714, F5315, F5318, F5324, E05104, E05109]
keywords: [optimal pair, address existence, fixed input, residual choice]

All optimal legal choices admit common explicit residual addresses.
The direction base can be kept virtual or used just in the existence proof.
-/
theorem address (x h k : Row) (d : ℤ) (a : Finset (Fin 1024))
    (hd : HalfAddress.band d) (ok : optimal x h k d a) (j : Fin 1024) :
    ∃ b u l, HalfAddress.box b u l ∧ HalfAddress.now b u=h j ∧
      HalfAddress.prev b u l=k j ∧ HalfAddress.source d b u l=x j := by
  have lo := hd.1
  have cur := ok.2.2.1.1
  have g := UsefulStep.local_gain x h (code x (d-1) 1) k 8192 (d-1)
    (by omega) rfl a ok.1 ok.2.2.2 j
  exact HalfAddress.realize _ _ _ _ hd (by simpa [code] using congrFun cur j)
    (UsefulStep.inward _ _ _ _ (by decide) (by omega) cur ok.2.2.1.2.1 j) (ok.2.1 j) g

end Akita.DirectionChecks
