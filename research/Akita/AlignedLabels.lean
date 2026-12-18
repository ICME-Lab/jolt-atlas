import Akita.AnchoredCorrection

/-! I0771. Pack the two orientations of the same scalar together.
Allow any relation on the unencoded records. -/
namespace Akita.AlignedLabels
open OrientedLabels Suffix
variable {R B F : Type*} {d : ℕ}

section
variable (enc : R → TupleClasses.Row F d) (actual allowed : Multiset R) (ok : R → Prop)

/--
id: F5752
from: [I0771, F5738]
keywords: [injective encoding, allowed relation, multiset membership]

One violated predicate distinguishes the encoded bags whenever
the reference bag satisfies it and the packing is injective.
-/
theorem separate (inj : Function.Injective enc) (valid : ∀ x ∈ allowed, ok x)
    (bad : ¬∀ x ∈ actual, ok x) : actual.map enc ≠ allowed.map enc := by
  intro eq
  apply bad
  intro x hx
  have h : enc x ∈ allowed.map enc := by
    rw [← eq]
    exact Multiset.mem_map.mpr ⟨x,hx,rfl⟩
  obtain ⟨y,hy,same⟩ := Multiset.mem_map.mp h
  exact inj same ▸ valid y hy

variable [Field F] [Fintype F]

/--
id: F5753
from: [I0771, F0310, F2540, F2541, F5739, F5752]
keywords: [tuple relation, independent slopes, single test, conditional bound]

The one-trial cost of a violated relation is independent of
the number of packed coordinates and allowed alternatives.
All bag entries are fixed before drawing the point.
-/
theorem once (inj : Function.Injective enc) (valid : ∀ x ∈ allowed, ok x)
    (bad : ¬∀ x ∈ actual, ok x)
    (u : Finset (TupleClasses.Draw F d))
    (accept : ∀ r ∈ u, TupleClasses.test (actual.map enc) r =
      TupleClasses.test (allowed.map enc) r) :
    bound (Q F) (max actual.card allowed.card) u := by
  classical
  let x := actual.map enc
  let y := allowed.map enc
  have ne : x ≠ y := separate enc actual allowed ok inj valid bad
  refine Attempts.section_bound (fun r (_ : Unit) => TupleClasses.test x r-TupleClasses.test y r)
    () (TupleClasses.full x-TupleClasses.full y)
    (sub_ne_zero.mpr (mt (TupleClasses.recover ..).mp ne)) ?_ ?_ u ?_
  · refine (MvPolynomial.totalDegree_sub ..).trans ?_
    simpa [x,y] using max_le_max (TupleClasses.degree x 0).1 (TupleClasses.degree y 0).1
  · intro r
    rw [map_sub,(TupleClasses.degree x r).2,(TupleClasses.degree y r).2]
  exact fun r hr _ => sub_eq_zero.mpr (accept r hr)

/--
id: F5754
from: [I0771, F2543, F5752]
keywords: [tuple relation, independent points, repeated test, multiset comparison]

Two independent full points give the square of the same
conditional bound for fixed raw records and allowed bag.
-/
theorem twice (inj : Function.Injective enc) (valid : ∀ x ∈ allowed, ok x)
    (bad : ¬∀ x ∈ actual, ok x)
    (u : Finset (TupleClasses.Draw F d × TupleClasses.Draw F d))
    (accept : ∀ r ∈ u, TupleClasses.test (actual.map enc) r.1 =
      TupleClasses.test (allowed.map enc) r.1 ∧
      TupleClasses.test (actual.map enc) r.2 = TupleClasses.test (allowed.map enc) r.2) :
    bound (Q F*Q F) (max actual.card allowed.card * max actual.card allowed.card) u := by
  classical
  simpa only [Multiset.card_map] using TupleClasses.twice _ _
    (separate enc actual allowed ok inj valid bad) u accept
end

variable [Field B]
abbrev Site (B : Type*) := B × Bool × Labels B

def pack (E : B × B → F) (z : Site B) : TupleClasses.Row F 2 :=
  let p := z.2.2
  (E (z.1, bit B z.2.1), ![E ((p false).1,(p true).1),E ((p false).2,(p true).2)])

/--
id: F5755
from: [I0771, F5658, F5752, E05447]
keywords: [aligned orientation, basis injection, paired tuple, six scalar entries]

Both unchecked preimages survive the packing, including any
false contributions in an unused orientation.
-/
theorem inject (E : B × B → F) (inj : Function.Injective E) :
    Function.Injective (pack E) := by
  rintro ⟨g,o,p⟩ ⟨k,h,q⟩ same
  have a : (g,bit B o)=(k,bit B h) := inj (congrArg Prod.fst same)
  have b : ((p false).1,(p true).1)=((q false).1,(q true).1) :=
    inj (congrArg (fun z => z.2 0) same)
  have c : ((p false).2,(p true).2)=((q false).2,(q true).2) :=
    inj (congrArg (fun z => z.2 1) same)
  obtain ⟨ea, _⟩ := Prod.mk.inj a
  obtain ⟨b₀,b₁⟩ := Prod.mk.inj b
  obtain ⟨c₀,c₁⟩ := Prod.mk.inj c
  refine Prod.ext ea (Prod.ext ?_ ?_)
  · change o=h
    have eq : bit B o = bit B h := congrArg Prod.snd a
    cases o <;> cases h <;> simp [bit] at eq ⊢
  change p=q
  funext i
  cases i
  · exact Prod.ext b₀ c₀
  exact Prod.ext b₁ c₁

/--
id: F5756
from: [I0771, F5666, F5743, F5755]
keywords: [shared orientation multiplier, independent labels, anchored mass]

Packing in this order gives the same orientation multiplier
on both labels. Only the public marker uses the constant basis.
-/
theorem shared [CommRing F] (g o u r s eH eL tH tL : F) :
    (g+u*o) + r*(eH+u*eL) + (2*s)*(tH+u*tL) =
    g+u*o + (r*eH+2*s*tH) + u*(r*eL+2*s*tL) := by
  ring

end Akita.AlignedLabels
