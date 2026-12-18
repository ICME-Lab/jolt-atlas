import Akita.OddTotal
import Akita.OrientedLabels

/-! I0770. Enforce the odd total by the representation. The only
choice that is overwritten is at a causal key common to every row. -/
namespace Akita.AnchoredCorrection
open Finset OddTotal RoundTie OrientedLabels
noncomputable section
variable {I F : Type*}

section
variable [Fintype I] [DecidableEq I] [CommRing F]
def fill (a : I) (C : F) (e d : I → F) (i : I) : F :=
  d i + if i=a then C-(∑ j, (2*e j+d j)) else 0

/--
id: F5732
from: [I0770, E05444]
keywords: [affine projection, anchor key, correction, row total]

No validity assumption on the two scattered vectors is needed
to enforce a specified sum in the coefficient ring.
-/
theorem total (a : I) (C : F) (e d : I → F) :
    (∑ i, (2*e i+fill a C e d i)) = C := by
  simp only [fill,← add_assoc,sum_add_distrib]
  simp

/--
id: F5733
from: [I0770, F5732]
keywords: [affine projection, omitted key, completeness, anchor]

An admissible row has a preimage with a zero raw correction at
the anchor. Any choice at this one position gives the same row.
-/
theorem preimage (a : I) (C x : F) (e t : I → F)
    (h : (∑ i, (2*e i+t i)) = C) :
    fill a C e (fun i => t i + if i=a then x-t a else 0) = t := by
  funext j
  unfold fill
  have eq : (∑ i, (2*e i+(t i+if i=a then x-t a else 0))) = C+(x-t a) := by
    simp only [← add_assoc,sum_add_distrib] at h ⊢
    simp [h]
  rw [eq]
  by_cases hj : j=a <;> simp [hj]

/--
id: F5734
from: [I0770, F5666, E05444]
keywords: [rank one terminal, correction projection, key weights, dense product]

A common anchor moves both changes of weight to the key side
and leaves a known additive term. Zero column extensions cover
a terminal point that sees only part of the head.
-/
theorem contract (a : I) (C α β X : F) (e d Y : I → F) :
    (∑ i, X * Y i * (α * e i + β * fill a C e d i)) =
    C * β * X * Y a +
      (∑ i, X * e i * (α * Y i - 2 * β * Y a)) +
      (∑ i, X * d i * (β * (Y i - Y a))) := by
  let R := C-(∑ j, (2*e j+d j))
  have eq : (∑ i, X * Y i * (α * e i + β * fill a C e d i)) =
      (∑ i, X * Y i * (α * e i + β * d i)) + X * Y a * β * R := by
    have h (i : I) : X * Y i * (α * e i + β * fill a C e d i) =
        X * Y i * (α * e i + β * d i) + if i=a then X * Y a * β * R else 0 := by
      by_cases hi : i=a <;> simp [fill,R,hi]
      ring
    simp only [h,sum_add_distrib]
    simp
  rw [eq]
  dsimp [R]
  rw [mul_sub,mul_sum,show X*Y a*β*C=C*β*X*Y a by ring,← add_sub_assoc,
    add_comm _ (C*β*X*Y a),add_sub_assoc,← sum_sub_distrib,add_assoc,← sum_add_distrib]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  ring

end

section
variable [Fintype I] [DecidableEq I]

/--
id: F5735
from: [I0770, F5707, F5732]
keywords: [integer lift, anchored scatter, crossing, normalization]

If the lookup constrains the true current value and the projected
correction at every site, the usual width bound implies the crossing.
No row challenge or bound on the raw correction is used.
-/
theorem crossing (a : I) (e f t : I → ℤ) (M B : ℤ) (d : I → ZMod P)
    (nonneg : ∀ i, 0 ≤ e i) (cap : ∀ i, f i ≤ B)
    (allowed : ∀ i, 0 ≤ t i ∧ t i ≤ 2*(f i-e i))
    (size : |2*M+1| ≤ (Fintype.card I:ℤ)*(2*B))
    (small : 2*((Fintype.card I:ℤ)*(2*B)) < (P:ℤ))
    (hit : ∀ i, (t i : ZMod P) =
      fill a ((2*M+1:ℤ) : ZMod P) (fun j => (e j : ZMod P)) d i) :
    (∑ i, e i) ≤ M ∧ M < ∑ i, f i := by
  apply OddTotal.lift e f (fun i => 2*e i+t i) M B nonneg cap _ size small
  · rw [Int.cast_sum]
    simp only [Int.cast_add,Int.cast_mul,Int.cast_ofNat,hit]
    exact total a _ _ _
  · intro i
    have h := allowed i
    dsimp only
    omega

/--
id: F5736
from: [I0770, F5701, E05443]
keywords: [pivot, unit correction, repeated key, odd increment]

Remove a single unit at the pivot. The remaining correction is
twice a nonnegative integral multiplicity with one copy per unit
of the missing mass.
-/
theorem copies (e w : I → ℤ) (M : ℤ) (p : I)
    (lo : ∀ i, 2*e i ≤ w i) (mass : (∑ i, w i) = 2*M+1)
    (odd : w p%2=1) (even : ∀ i, i ≠ p → w i%2=0) :
    ∃ m : I → ℤ, (∀ i, 0 ≤ m i) ∧
      (∀ i, w i = 2*e i + 2*m i + if i=p then 1 else 0) ∧
      (∑ i, m i) = M-(∑ i, e i) := by
  let m := fun i => (w i-2*e i)/2
  have eq (i : I) : w i = 2*e i + 2*m i + if i=p then 1 else 0 := by
    unfold m
    by_cases hip : i=p
    · subst i
      simp only [if_true]
      omega
    · rw [if_neg hip]
      have hi := even i hip
      omega
  refine ⟨m,fun i => Int.ediv_nonneg (sub_nonneg.mpr (lo i)) (by decide),eq,?_⟩
  have h := Finset.sum_congr (show (univ : Finset I) = univ from rfl) fun i _ => eq i
  rw [mass,sum_add_distrib,sum_add_distrib,← mul_sum,← mul_sum] at h
  simp only [sum_ite_eq',mem_univ,if_true] at h
  omega

/--
id: F5737
from: [I0770, F5701, F5702, F5736]
keywords: [odd total, disjoint streams, address capacity, current support]

An honest crossing fits all positive current sites, all weight-two
copies and the one pivot in M+1 addresses, including duplicates.
-/
theorem budget (e f : I → ℤ) (M : ℤ)
    (nonneg : ∀ i, 0 ≤ e i) (edge : ∀ i, e i ≤ f i)
    (lo : (∑ i, e i) ≤ M) (hi : M < ∑ i, f i) :
    ∃ (p : I) (m : I → ℤ), (∀ i, 0 ≤ m i) ∧
      test e f (fun i => 2*e i + 2*m i + if i=p then 1 else 0) M ∧
      count e + (∑ i, m i) + 1 ≤ M+1 := by
  obtain ⟨w,hw,_,p,odd,rest⟩ := build e f (priority e) M edge (priority_order e).1 lo hi
  obtain ⟨m,nn,eq,hm⟩ := copies e w M p (fun i => (hw.1 i).1) hw.2 odd
    (by intro i h; have hd := rest i h; omega)
  refine ⟨p,m,nn,?_,?_⟩
  · rw [← funext eq]
    exact hw
  have cost : count e ≤ ∑ i, e i := by
    refine sum_le_sum fun i _ => ?_
    unfold active
    have h := nonneg i
    split <;> omega
  omega
end
section
variable {B : Type*} [Field B]
variable (E : B × B → F) (s : Finset I) (g : I → B) (o : I → Bool)
  (p : I → Labels B) (D : Multiset (B × Bool × Labels B))
  (legal : B → Bool → Labels B → Prop)

def options := D.map fun z => encode E z.1 z.2.1 z.2.2

/--
id: F5738
from: [I0770, F5658, F5659, E05445]
keywords: [relational lookup, orientation, allowed set, injective projection]

The same gap may occur with different admissible corrections.
The predicate must cover both orientations of each tuple.
-/
theorem force (inj : Function.Injective E)
    (allowed : ∀ z ∈ D, legal z.1 z.2.1 z.2.2)
    (eq : actual E s g o p = options E D) :
    ∀ i ∈ s, legal (g i) (o i) (p i) := by
  intro i hi
  have mem : encode E (g i) (o i) (p i) ∈ options E D := by
    rw [← eq]
    exact Multiset.mem_map.mpr ⟨i,hi,rfl⟩
  obtain ⟨⟨k,h,q⟩,hk,same⟩ := Multiset.mem_map.mp mem
  obtain ⟨rfl,rfl,rfl⟩ := OrientedLabels.inject E inj k (g i) h (o i) q (p i) same
  exact allowed _ hk

open Suffix
variable [Field F] [Fintype F]

/--
id: F5739
from: [I0770, F0310, F2540, F2541, F5660, F5738]
keywords: [lookup projection, relation, conditional risk, odd mass, allowed labels]

The one-trial error bound uses the larger multiplicity sum.
Alternative choices per dictionary key introduce no further
factor if both multisets are fixed before the draws.
-/
theorem risk (inj : Function.Injective E)
    (allowed : ∀ z ∈ D, legal z.1 z.2.1 z.2.2)
    (bad : ¬∀ i ∈ s, legal (g i) (o i) (p i))
    (u : Finset (TupleClasses.Draw F 2))
    (ok : ∀ r ∈ u, TupleClasses.test (actual E s g o p) r =
      TupleClasses.test (options E D) r) :
    bound (Q F) (max s.card D.card) u := by
  classical
  let x := actual E s g o p
  let y := options E D
  have ne : x ≠ y := mt (force E s g o p D legal inj allowed) bad
  refine Attempts.section_bound (fun r (_ : Unit) => TupleClasses.test x r-TupleClasses.test y r)
    () (TupleClasses.full x-TupleClasses.full y)
    (sub_ne_zero.mpr (mt (TupleClasses.recover ..).mp ne)) ?_ ?_ u ?_
  · refine (MvPolynomial.totalDegree_sub ..).trans ?_
    simpa [x,y,actual,options] using max_le_max (TupleClasses.degree x 0).1
      (TupleClasses.degree y 0).1
  · intro r
    rw [map_sub,(TupleClasses.degree x r).2,(TupleClasses.degree y r).2]
  exact fun r hr _ => sub_eq_zero.mpr (ok r hr)
end
end
end Akita.AnchoredCorrection
