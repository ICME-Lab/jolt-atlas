import Akita.TaggedProducts
import Akita.Attempts

/-! I0350. A product over projected pairs preserves exact
multiplicities. The two coordinates of each trial are independent. -/
namespace Akita.DummyProduct
open Finset MvPolynomial Suffix
noncomputable section
variable {F : Type*} [Field F]
abbrev Bag (F : Type*) := Multiset (F × F)
abbrev Draw (F : Type*) := Fin 2 → F

def line (v : F × F) := Polynomial.C v.1 + Polynomial.C v.2 * Polynomial.X
def factor (v : F × F) : MvPolynomial (Fin 2) F :=
  X 0 - (C v.1 + C v.2 * X 1)
def full (s : Bag F) := (s.map factor).prod
def test (s : Bag F) (r : Draw F) :=
  (s.map fun v => r 0 - (v.1 + v.2*r 1)).prod

/--
id: F2440
from: [I0350, F2285, E02621]
keywords: [affine polynomial, projected pair, coefficient recovery]

The two labels are the constant and linear coefficients,
including when one of the labels is zero. -/
theorem inject : Function.Injective (line (F:=F)) := by
  intro a b e
  apply Prod.ext
  · simpa [line,Polynomial.coeff_C_mul_X] using
      congrArg (fun p : Polynomial F => p.coeff 0) e
  · simpa [line,Polynomial.coeff_C_mul_X] using
      congrArg (fun p : Polynomial F => p.coeff 1) e

def liftPair (F : Type*) [Field F] :
    MvPolynomial (Fin 2) F →+* Polynomial (Polynomial F) :=
  eval₂Hom (Polynomial.C.comp Polynomial.C)
    (fun i => if i=0 then Polynomial.X else Polynomial.C Polynomial.X)

/--
id: F2441
from: [I0350, F2285, F2440, E02621]
keywords: [multiset polynomial, affine compression, exact multiplicity, two variables]

View the bivariate product as a monic polynomial in its first
variable over the polynomial ring in the independent second one.
Repeated roots are preserved even in small characteristic. -/
theorem recover (a b : Bag F) : full a=full b ↔ a=b := by
  have roots (s : Bag F) : (liftPair F (full s)).roots = s.map line := by
    rw [← Polynomial.roots_multiset_prod_X_sub_C (s.map line)]
    simp only [full,map_multiset_prod,Multiset.map_map]
    congr 3
    funext v
    simp [liftPair,line,factor]
  refine ⟨fun e => Multiset.map_injective inject ?_,by rintro rfl; rfl⟩
  rw [← roots,← roots,e]

/--
id: F2442
from: [I0350, F0174, F2285, E02621]
keywords: [monic product, total degree, independent tag, dummy]

Each factor costs only one total degree over both coordinates.
Evaluation gives the scalar product used at the root. -/
theorem degree (s : Bag F) (r : Draw F) :
    (full s).totalDegree ≤ s.card ∧ eval r (full s)=test s r := by
  constructor
  · induction s using Multiset.induction_on with
    | empty => simp [full]
    | cons v s ih =>
      have h : (factor v).totalDegree ≤ 1 := by
        unfold factor
        refine (totalDegree_sub ..).trans (max_le (by simp) ?_)
        exact (totalDegree_add ..).trans (max_le (by simp)
          ((totalDegree_mul ..).trans (by simp)))
      change (full (v ::ₘ s)).totalDegree ≤ _
      rw [show full (v ::ₘ s)=factor v*full s by simp [full],Multiset.card_cons]
      exact (totalDegree_mul ..).trans (by omega)
  · simp [full,factor,test,map_multiset_prod,Multiset.map_map]

variable [Fintype F] [DecidableEq F]

/--
id: F2443
from: [I0350, F0310, F2441, F2442, E02621]
keywords: [Schwartz-Zippel, false multiset, independent tag, repeated keys]

One pair of uniform field draws suffices for the error
bound with the larger of the two multiset cardinalities. -/
theorem once (a b : Bag F) (ne : a≠b) (s : Finset (Draw F))
    (ok : ∀ r ∈ s, test a r=test b r) :
    bound (Q F) (max a.card b.card) s := by
  refine Attempts.section_bound (fun r (_ : Unit) => test a r-test b r)
    () (full a-full b) (sub_ne_zero.mpr (mt (recover ..).mp ne)) ?_ ?_ s ?_
  · exact (totalDegree_sub ..).trans (max_le_max (degree a 0).1 (degree b 0).1)
  · intro r
    rw [map_sub,(degree a r).2,(degree b r).2]
  · exact fun r hr _ => sub_eq_zero.mpr (ok r hr)

/--
id: F2444
from: [I0350, F1468, F2443, E02621]
keywords: [independent trials, monic roots, repeated tags, conditional soundness]

Both coordinates must be fresh in each trial. No independence
of any messages made after these draws is assumed. -/
theorem twice (a b : Bag F) (ne : a≠b) (s : Finset (Draw F × Draw F))
    (ok : ∀ r ∈ s, test a r.1=test b r.1 ∧ test a r.2=test b r.2) :
    bound (Q F*Q F) (max a.card b.card * max a.card b.card) s := by
  let z := univ.filter fun r => test a r=test b r
  refine TwoPoints.twice z (once a b ne z (fun _ h => (mem_filter.mp h).2)) s ?_
  intro r hr
  exact ⟨mem_filter.mpr ⟨mem_univ _,(ok r hr).1⟩,mem_filter.mpr ⟨mem_univ _,(ok r hr).2⟩⟩

end
end Akita.DummyProduct
