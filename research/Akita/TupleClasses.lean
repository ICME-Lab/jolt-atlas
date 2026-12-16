import Akita.FrequencyClasses
import Akita.DummyProduct

/-! I0368. A permutation of arbitrary tuples and its expanded bag
can share two independent full trial vectors. -/
namespace Akita.TupleClasses
open Finset MvPolynomial FrequencyClasses Suffix
noncomputable section
variable {F : Type*} [Field F] {d : ℕ}
abbrev Row (F : Type*) (d : ℕ) := F × (Fin d → F)
abbrev Bag (F : Type*) (d : ℕ) := Multiset (Row F d)
abbrev Draw (F : Type*) (d : ℕ) := Fin (d+1) → F

def tag (a : Row F d) : MvPolynomial (Fin d) F :=
  C a.1 + ∑ i, C (a.2 i) * X i
def factor (a : Row F d) : MvPolynomial (Fin (d+1)) F :=
  X 0 - (C a.1 + ∑ i, C (a.2 i) * X i.succ)
def full (s : Bag F d) := (s.map factor).prod
def test (s : Bag F d) (r : Draw F d) :=
  (s.map fun a => r 0 - (a.1 + ∑ i, a.2 i * r i.succ)).prod

/--
id: F2539
from: [I0368, F2440, E02682]
keywords: [tuple compression, affine polynomial, injectivity, lookup]

The constant slot and the individually tagged slots are
recoverable from the formal row label.
-/
theorem inject : Function.Injective (tag (F:=F) (d:=d)) := by
  intro a b h
  have f : a.1=b.1 := by simpa [tag] using congrArg (eval (0 : Fin d → F)) h
  refine Prod.ext f (funext fun i => ?_)
  have g := congrArg (eval (fun j => if j=i then (1 : F) else 0)) h
  simpa [tag,f,mul_ite] using g

def liftRows (F : Type*) [Field F] (d : ℕ) :
    MvPolynomial (Fin (d+1)) F →+* Polynomial (MvPolynomial (Fin d) F) :=
  eval₂Hom (Polynomial.C.comp C)
    (Fin.cases Polynomial.X (fun i => Polynomial.C (X i)))

/--
id: F2540
from: [I0368, F2441, F2539, E02682]
keywords: [polynomial roots, compressed tuple, exact multiplicity, formal polynomial]

Factoring in the monic variable identifies the complete
multiset of rows, even in the presence of duplicates.
-/
theorem recover (a b : Bag F d) : full a=full b ↔ a=b := by
  have roots (s : Bag F d) : (liftRows F d (full s)).roots = s.map tag := by
    rw [← Polynomial.roots_multiset_prod_X_sub_C (s.map tag)]
    simp only [full,map_multiset_prod,Multiset.map_map]
    congr 3
    funext v
    simp [liftRows,tag,factor]
  refine ⟨fun e => Multiset.map_injective inject ?_,by rintro rfl; rfl⟩
  rw [← roots,← roots,e]

/--
id: F2541
from: [I0368, F2442, E02682]
keywords: [tuple width, total degree, product test, trial]

One independent coefficient per extra coordinate preserves a
total degree of at most one per row including the pole.
-/
theorem degree (s : Bag F d) (r : Draw F d) :
    (full s).totalDegree ≤ s.card ∧ eval r (full s)=test s r := by
  constructor
  · induction s using Multiset.induction_on with
    | empty => simp [full]
    | cons v s ih =>
      have h : (factor v).totalDegree ≤ 1 := by
        unfold factor
        refine (totalDegree_sub ..).trans (max_le (by simp) ?_)
        apply (totalDegree_add ..).trans
        refine max_le (by simp) (totalDegree_finsetSum_le fun i _ => ?_)
        exact (totalDegree_mul ..).trans (by simp)
      change (full (v ::ₘ s)).totalDegree ≤ _
      rw [show full (v ::ₘ s)=factor v*full s by simp [full],Multiset.card_cons]
      exact (totalDegree_mul ..).trans (by omega)
  · simp [full,factor,test,map_multiset_prod,Multiset.map_map]

/--
id: F2542
from: [I0368, F2535, F2541, E02682]
keywords: [frequency classes, tuples, shared product, histogram]

One root per class gives both evaluations after tagging.
-/
theorem reuseRoots (s : Finset ℕ) (b : ℕ → Bag F d) (r : Draw F d) :
    test (rows s b) r = ∏ j ∈ s, test (b j) r ∧
    test (hits s b) r = ∏ j ∈ s, test (b j) r ^ j := by
  induction s using Finset.induction_on with
  | empty => simp [test,rows,hits]
  | @insert i s hi ih =>
    rw [prod_insert hi,prod_insert hi,← ih.1,← ih.2]
    simp [test,rows,hits,hi,Multiset.map_nsmul,Multiset.prod_nsmul]

variable [Fintype F] [DecidableEq F]

/--
id: F2543
from: [I0368, F0310, F1468, F2444, F2540, F2541]
keywords: [Schwartz-Zippel, two trials, tuple collisions, fixed prefix]

Draw both the tags and pole independently in each trial.
There is no union over the row coordinates or the dictionary.
-/
theorem twice (a b : Bag F d) (ne : a≠b) (s : Finset (Draw F d × Draw F d))
    (ok : ∀ r ∈ s, test a r.1=test b r.1 ∧ test a r.2=test b r.2) :
    bound (Q F*Q F) (max a.card b.card * max a.card b.card) s := by
  let z := univ.filter fun r => test a r=test b r
  have c : bound (Q F) (max a.card b.card) z := by
    refine Attempts.section_bound (fun r (_ : Unit) => test a r-test b r)
      () (full a-full b) (sub_ne_zero.mpr (mt (recover ..).mp ne)) ?_ ?_ z ?_
    · exact (totalDegree_sub ..).trans (max_le_max (degree a 0).1 (degree b 0).1)
    · intro r
      rw [map_sub,(degree a r).2,(degree b r).2]
    · exact fun r h _ => sub_eq_zero.mpr (mem_filter.mp h).2
  refine TwoPoints.twice z c s ?_
  intro r hr
  exact ⟨mem_filter.mpr ⟨mem_univ _,(ok r hr).1⟩,mem_filter.mpr ⟨mem_univ _,(ok r hr).2⟩⟩

def accepts (s : Finset ℕ) (b : ℕ → Bag F d) (D k : Bag F d) (r : Draw F d) :=
  (∏ j ∈ s, test (b j) r) = test D r ∧
  (∏ j ∈ s, test (b j) r ^ j) = test k r

/--
id: F2544
from: [I0368, F2536, F2542, F2543, E02682]
keywords: [frequency classes, joint trial, arbitrary tuple, permutation, conditional loss]

Two wrong identities also require passing either fixed one.
The row and mass checks refer to the same bucket array.
-/
theorem risk (s : Finset ℕ) (b : ℕ → Bag F d) (D k : Bag F d)
    (size : (rows s b).card = D.card) (mass : (hits s b).card = k.card)
    (wrong : rows s b ≠ D ∨ hits s b ≠ k) (acc : Finset (Draw F d × Draw F d))
    (pass : ∀ r ∈ acc, accepts s b D k r.1 ∧ accepts s b D k r.2) :
    bound (Q F * Q F) (max D.card k.card * max D.card k.card) acc := by
  simp only [accepts,← (reuseRoots s b _).1,← (reuseRoots s b _).2] at pass
  unfold bound
  rcases wrong with ne | ne
  · have h := twice _ _ ne acc (fun r g => ⟨(pass r g).1.1,(pass r g).2.1⟩)
    rw [size,max_self] at h
    exact h.trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul (le_max_left ..) (le_max_left ..)))
  · have h := twice _ _ ne acc (fun r g => ⟨(pass r g).1.2,(pass r g).2.2⟩)
    rw [mass,max_self] at h
    exact h.trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul (le_max_right ..) (le_max_right ..)))

end
end Akita.TupleClasses
