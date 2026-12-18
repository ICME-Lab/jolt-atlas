import Akita.ExactStrips
import Akita.TupleClasses

/-! I0762. One packed site has one true causal key. Each of its
two preimages has its own pair of virtual labels. -/
namespace Akita.OrientedLabels
open Finset ExactStrips Suffix
noncomputable section
variable {I B F : Type*} [Field B]

/--
id: F5657
from: [I0762, F2983, F2984, E05382]
keywords: [paired heads, future edge, orientation, inverse address]

Every entry in either full square reaches the packed rectangle.
It selects its own side exactly on the causal triangle.
-/
theorem address (n t k : ℕ) (h : Bool) (ht : t<n) (hk : k<n) :
    let z := inverse n (h,t,k)
    z.1<n ∧ z.2≤n ∧ ((slot n z.1 z.2).1=h ↔ k≤t) := by
  cases h <;> simp only [inverse,slot,Bool.false_eq_true,if_false,if_true] <;>
    split <;> simp <;> omega

def bit (B : Type*) [Field B] (o : Bool) : B := if o then 1 else 0
abbrev Labels (B : Type*) := Bool → B × B

def encode (E : B × B → F) (g : B) (o : Bool) (p : Labels B) : TupleClasses.Row F 2 :=
  (E (g,(p false).1), ![E ((p false).2,(p true).1),E ((p true).2,bit B o)])

def row (a : B → B × B) (g : B) (o : Bool) : Labels B :=
  fun h => if h=o then a g else 0

/--
id: F5658
from: [I0762, F2539, F5597, E05381]
keywords: [six base values, orientation, three extension coefficients, injection]

A true key and its orientation remain separate even on
unrestricted base entries, as do all four virtual labels.
-/
theorem inject (E : B × B → F) (inj : Function.Injective E)
    (g k : B) (o h : Bool) (p q : Labels B)
    (same : encode E g o p = encode E k h q) : g=k ∧ o=h ∧ p=q := by
  have a : (g,(p false).1)=(k,(q false).1) := inj (congrArg Prod.fst same)
  have b : ((p false).2,(p true).1)=((q false).2,(q true).1) :=
    inj (congrArg (fun z => z.2 0) same)
  have c : ((p true).2,bit B o)=((q true).2,bit B h) :=
    inj (congrArg (fun z => z.2 1) same)
  refine ⟨congrArg Prod.fst a,?_,?_⟩
  · have y : bit B o = bit B h := congrArg Prod.snd c
    cases o <;> cases h <;> simp [bit] at *
  funext x
  cases x
  · exact Prod.ext (congrArg Prod.snd a) (congrArg Prod.fst b)
  exact Prod.ext (congrArg Prod.snd b) (congrArg Prod.fst c)

variable (E : B × B → F) (s : Finset I) (g : I → B) (o : I → Bool)
  (p : I → Labels B) (D : Multiset (B × Bool)) (a : B → B × B)

def actual := s.val.map fun i => encode E (g i) (o i) (p i)
def expected := D.map fun z => encode E z.1 z.2 (row a z.1 z.2)
def good := ∀ i ∈ s, (g i,o i) ∈ D ∧ p i = row a (g i) (o i)

/--
id: F5659
from: [I0762, F5597, F5658]
keywords: [multiset equality, two orientations, zero future aggregate, allowed keys]

An exact multiset comparison forces both pairs at every site,
without relying on unique gaps or unique record destinations.
-/
theorem force (inj : Function.Injective E)
    (eq : actual E s g o p = expected E D a) : good s g o p D a := by
  intro i hi
  have mem : encode E (g i) (o i) (p i) ∈ expected E D a := by
    rw [← eq]
    exact Multiset.mem_map.mpr ⟨i,hi,rfl⟩
  obtain ⟨⟨k,h⟩,hk,same⟩ := Multiset.mem_map.mp mem
  obtain ⟨rfl,rfl,H⟩ := inject E inj k (g i) h (o i) _ _ same
  exact ⟨hk,H.symm⟩

variable [Field F]

/--
id: F5660
from: [I0762, F0310, F2540, F2541, F5659]
keywords: [one trial, two slopes, orientation, conditional error, product lookup]

A wrong key or label aggregate costs at most one field unit
per site of the larger bag. All six entries per row are fixed
before drawing the two slopes and pole.
-/
theorem risk [Fintype F] (inj : Function.Injective E) (bad : ¬good s g o p D a)
    (u : Finset (TupleClasses.Draw F 2))
    (ok : ∀ r ∈ u, TupleClasses.test (actual E s g o p) r =
      TupleClasses.test (expected E D a) r) :
    bound (Q F) (max s.card D.card) u := by
  classical
  let x := actual E s g o p
  let y := expected E D a
  have ne : x ≠ y := mt (force E s g o p D a inj) bad
  refine Attempts.section_bound (fun r (_ : Unit) => TupleClasses.test x r-TupleClasses.test y r)
    () (TupleClasses.full x-TupleClasses.full y)
    (sub_ne_zero.mpr (mt (TupleClasses.recover ..).mp ne)) ?_ ?_ u ?_
  · refine (MvPolynomial.totalDegree_sub ..).trans ?_
    simpa [x,y,actual,expected] using max_le_max (TupleClasses.degree x 0).1
      (TupleClasses.degree y 0).1
  · intro r
    rw [map_sub,(TupleClasses.degree x r).2,(TupleClasses.degree y r).2]
  exact fun r hr _ => sub_eq_zero.mpr (ok r hr)

/--
id: F5661
from: [I0762, F2543, F5659]
keywords: [independent trials, paired heads, conditional error, two tag draws]

Two independent whole trials on the same fixed sites and table
square the preceding fraction.
-/
theorem twice [Fintype F] [DecidableEq F] (inj : Function.Injective E)
    (bad : ¬good s g o p D a)
    (u : Finset (TupleClasses.Draw F 2 × TupleClasses.Draw F 2))
    (ok : ∀ r ∈ u, TupleClasses.test (actual E s g o p) r.1 =
      TupleClasses.test (expected E D a) r.1 ∧ TupleClasses.test (actual E s g o p) r.2 =
      TupleClasses.test (expected E D a) r.2) :
    bound (Q F * Q F) (max s.card D.card * max s.card D.card) u := by
  simpa only [actual,expected,Multiset.card_map,Finset.card_val] using
    TupleClasses.twice _ _ (mt (force E s g o p D a inj) bad) u ok

/--
id: F5662
from: [I0762, F2984, F5657, F5659]
keywords: [causal restriction, folded labels, future cell, paired attention]

Reading the pair at the original head and times gives the genuine
label on the full causal triangle and zero on the rest of its square.
-/
theorem read (n : ℕ) (key : Bool × ℕ × ℕ → B) (P : ℕ → ℕ → Labels B)
    (pass : ∀ i c, i<n → c≤n → P i c = row a (key (slot n i c)) (slot n i c).1)
    (h : Bool) (t k : ℕ) (ht : t<n) (hk : k<n) :
    let z := inverse n (h,t,k)
    P z.1 z.2 h = if k≤t then a (key (h,t,k)) else 0 := by
  obtain ⟨hi,hc,side⟩ := address n t k h ht hk
  dsimp only
  rw [pass _ _ hi hc,row]
  by_cases le : k≤t
  · rw [(cover h ht le).2.2,if_pos le,if_pos rfl]
  rw [if_neg le,if_neg (Ne.symm (mt side.mp le))]

end
end Akita.OrientedLabels
