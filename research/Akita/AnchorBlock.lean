import Akita.RotaryEnergy
import Akita.OddTotal

/-! I0774. Compose the authenticated anchor, the valid-address fiber
and the switched checks. Duplicate records have distinct physical IDs. -/
namespace Akita.AnchorBlock
open Finset RoundTie SwitchedTail
variable {I R J : Type*} [Fintype J]

def gap (a diag score : ℤ) := a+diag-score

def scatter (s : Finset R) (g : R → I → ℤ) (T : ℤ) (i : I) :=
  ∑ r ∈ s, (g r i-T)

/--
id: F5799
from: [I0774, I0775, F5798, F5789, E05478]
keywords: [pinned shift, anchor gap, field score, switched tail]

Recover the integer formula for a true gap in the proof field
using a direct anchor equation.
-/
theorem pin (a diag score : ℤ) (shift : ZMod P) (anchor : shift-diag=a) :
    shift-score=(gap a diag score : ZMod P) := by
  unfold gap
  push_cast
  rw [←anchor]
  ring

/--
id: F5800
from: [I0774, F5784, F5789]
keywords: [valid address, fiber cardinality, singleton record, scatter]

Count and offsets originate in the same fiber of physical record
IDs. Two identical records are still counted twice.
-/
theorem fiber (s : Finset R) (g : R → I → ℤ) (T : ℤ)
    (one : (s.card:ℤ)≤1) :
    (s=∅ ∧ ∀ i, scatter s g T i=0) ∨
      ∃ r, s={r} ∧ ∀ i, scatter s g T i=g r i-T := by
  by_cases h : s.card=0
  · have e := card_eq_zero.mp h
    left
    simp [e,scatter]
  · obtain ⟨r,e⟩ := card_eq_one.mp (show s.card=1 by omega)
    right
    exact ⟨r,e,by simp [e,scatter]⟩

/--
id: F5801
from: [I0774, I0775, F5798, F5800, F5790]
keywords: [lift radius, single record, anchored shift, threshold, block gap]

Use a bounded record only after incidence. The face value of
the threshold is included for the no-record case.
-/
theorem radius (s : Finset R) (g : R → I → ℤ) (a diag T c : ℤ) (score : I → ℤ)
    (ha : 0≤a ∧ a<2^17) (ht : 0≤T ∧ T≤17231) (hc : 0≤c ∧ c≤56919)
    (t : Finset I) (table : ∀ r ∈ s, ∀ i ∈ t, 0≤g r i ∧ g r i<2^17)
    (spread : ∀ i ∈ t, |diag-score i|≤2^23)
    (one : (s.card:ℤ)≤1) :
    ∀ i ∈ t, |gap a diag (score i)-T-scatter s g T i-c|≤2^23+2^19 := by
  intro i hi
  have u := abs_le.mp (spread i hi)
  rw [abs_le,gap]
  rcases fiber s g T one with ⟨_,h⟩|⟨r,e,h⟩
  · rw [h]
    omega
  · have v := table r (by simp [e]) i hi
    rw [h]
    omega

def check (s : Finset R) (g : R → I → ℤ) (shift : ZMod P) (T c w : ℤ)
    (t : Finset I) (score : I → ℤ) : Prop :=
  let m : ZMod P := s.card
  let u (i : I) := shift-score i-T-(∑ r ∈ s, ((g r i : ZMod P)-T))-c
  (∑ i ∈ t, u i*(u i-1+m))+2*w=c*(c+3)

/--
id: F5802
from: [I0774, F5799, F5789]
keywords: [field check, cast, virtual offsets, additive scatter]

Only linear combinations of the two scattered arrays enter the
factors. The field identity represents the integer polynomial
modulo P before any lift.
-/
theorem cast (s : Finset R) (g : R → I → ℤ) (shift : ZMod P)
    (a diag T c w : ℤ) (t : Finset I) (score : I → ℤ)
    (anchor : shift-diag=a) :
    check s g shift T c w t score ↔
      (∑ i ∈ t, (cost (s.card:ℤ) (gap a diag (score i)-T-scatter s g T i-c) : ZMod P))
        +2*w=c*(c+3) := by
  unfold check
  dsimp only
  have e (i : I) : shift-score i-T-(∑ r ∈ s, ((g r i : ZMod P)-T))-c =
      ((gap a diag (score i)-T-scatter s g T i-c : ℤ):ZMod P) := by
    rw [pin a diag (score i) shift anchor]
    unfold scatter
    push_cast
    rfl
  simp_rw [e]
  simp only [cost, Int.cast_mul, Int.cast_add, Int.cast_sub, Int.cast_one, Int.cast_natCast]

/--
id: F5803
from: [I0774, I0775, F5789, F5791, F5800, F5801, F5802, E05484]
keywords: [switched block, true gap, zero extension, exact selection, characteristic]

The result uses the integer gap reconstructed from a single linear
anchor. A valid record forces every lane, even a zero label. A miss
proves the entire group fits the zero tail of the finite dictionary.
-/
theorem sound (s : Finset R) (g : R → I → ℤ) (shift : ZMod P)
    (a diag T c w : ℤ) (t : Finset I) (score : I → ℤ)
    (ha : 0≤a ∧ a<2^17) (ht : 0≤T ∧ T≤17231) (hc : 0≤c ∧ c≤56919)
    (hw : 0≤w ∧ w<65536) (size : t.card≤2^17) (small : (s.card:ℤ)+c<P)
    (table : ∀ r ∈ s, ∀ i ∈ t, 0≤g r i ∧ g r i<2^17)
    (spread : ∀ i ∈ t, |diag-score i|≤2^23)
    (anchor : shift-diag=a)
    (count : (s.card:ZMod P)*(s.card-1+c)=0)
    (scoreTest : check s g shift T c w t score) :
    (s=∅ ∧ ∀ i ∈ t, T≤gap a diag (score i) ∧ gap a diag (score i)<2^17) ∨
    (∃ r, s={r} ∧ ∀ i ∈ t, gap a diag (score i)=g r i) := by
  let d (i : I) := gap a diag (score i)-T
  have cap : (t.card:ℤ)*((2^23+2^19)*(2^23+2^19+1))+2*w<P := by
    unfold P
    omega
  have limit : c*(c+3)<P := by
    have u : c*(c+3) ≤ 56919*(56919+3) := by gcongr <;> omega
    unfold P
    omega
  have z (h : (s.card:ℤ)=0) : ∀ i ∈ t, scatter s g T i=0 := by
    simp [scatter,card_eq_zero.mp (show s.card=0 by omega)]
  have good := certify t d (scatter s g T) c s.card w (2^23+2^19)
    hc.1 (by positivity) hw.1 small z
    (radius s g a diag T c score ha ht hc t table spread) cap limit
    (by simpa using count)
    ((cast s g shift a diag T c w t score anchor).mp scoreTest)
  rcases good with ⟨m0,tail⟩|⟨m1,_,_,hit⟩
  · left
    refine ⟨card_eq_zero.mp (by omega),?_⟩
    intro i hi
    simpa [d] using address c (d i) T ht hc.2 (tail i hi)
  · right
    obtain ⟨r,e⟩ := card_eq_one.mp (show s.card=1 by omega)
    refine ⟨r,e,?_⟩
    intro i hi
    simpa [d,scatter,e] using hit i hi


/--
id: F5804
from: [I0774, F5786, F5802, F3394]
keywords: [empty fiber, completeness, positive margin, integer slack]

Every passing center with its exact slack satisfies the field check.
-/
theorem omitBlock (g : R → I → ℤ) (shift : ZMod P) (a diag T c w : ℤ)
    (t : Finset I) (score : I → ℤ) (anchor : shift-diag=a)
    (margin : MomentTail.margin t (fun i => gap a diag (score i)-T) c=w+1) :
    check ∅ g shift T c w t score := by
  rw [cast ∅ g shift a diag T c w t score anchor]
  have p := (SwitchedTail.empty t _ c w).mpr margin
  have e := congrArg (fun x : ℤ => (x:ZMod P)) p
  push_cast at e
  simpa [scatter] using e

/--
id: F5805
from: [I0774, F5787, F5802]
keywords: [singleton fiber, explicit fallback, true gap, completeness]

A direct copy of all genuine table gaps always works, including
on a block for which no center can pass.
-/
theorem keepBlock (r : R) (g : R → I → ℤ) (shift : ZMod P)
    (a diag T : ℤ) (t : Finset I) (score : I → ℤ) (anchor : shift-diag=a)
    (exactCopy : ∀ i ∈ t, gap a diag (score i)=g r i) :
    check {r} g shift T 0 0 t score := by
  rw [cast {r} g shift a diag T 0 0 t score anchor]
  rw [sum_eq_zero (fun i hi => by simp [scatter,exactCopy i hi,cost])]
  simp

/--
id: F5806
from: [I0774, I0767, F5700, F5803]
keywords: [odd mass, sparse value, zero tail, boundary correction]

A miss requires only a zero current value. Its preceding value
may be positive as long as zero remains an admissible choice.
-/
theorem labels (s : Finset R) (g w : R → ℤ) (E F : ℤ → ℤ) (G T : ℤ)
    (select : (s=∅ ∧ T≤G ∧ G<2^17) ∨ ∃ r, s={r} ∧ G=g r)
    (silent : T≤G → G<2^17 → E G=0 ∧ 0≤F G)
    (allowed : ∀ r ∈ s, 2*E (g r)≤w r ∧ w r≤2*F (g r)) :
    (∑ r ∈ s, E (g r))=E G ∧
    2*E G≤(∑ r ∈ s, w r) ∧ (∑ r ∈ s, w r)≤2*F G := by
  rcases select with ⟨rfl,lo,hi⟩|⟨r,e,h⟩
  · have u := silent lo hi
    simp only [sum_empty]
    omega
  · have u := allowed r (by simp [e])
    simpa [e,h] using u

/--
id: F5807
from: [I0774, I0767, F5707, F4135, F5806]
keywords: [row normalization, odd witness, sparse current, exact value, diagonal]

The ordinary diagonal formula and the two crossing inequalities
follow together. A directly checked fragment can use singleton
fibers. No threshold comparison for the predecessor on a miss is
needed beyond nonnegativity.
-/
theorem row (s : J → Finset R) (g w : J → R → ℤ) (E F : ℤ → ℤ)
    (G y : J → ℤ) (diag T M B : ℤ)
    (select : ∀ i, (s i=∅ ∧ T≤G i ∧ G i<2^17) ∨ ∃ r, s i={r} ∧ G i=g i r)
    (silent : ∀ u, T≤u → u<2^17 → E u=0 ∧ 0≤F u)
    (allowed : ∀ i, ∀ r ∈ s i, 2*E (g i r)≤w i r ∧ w i r≤2*F (g i r))
    (nonneg : ∀ i, 0≤E (G i)) (cap : ∀ i, F (G i)≤B)
    (size : |2*M+1| ≤ (Fintype.card J:ℤ)*(2*B))
    (small : 2*((Fintype.card J:ℤ)*(2*B)) < (P:ℤ))
    (total : ((∑ i, ∑ r ∈ s i, w i r : ℤ) : ZMod P)=((2*M+1:ℤ):ZMod P)) :
    ((∑ i, E (G i))≤M ∧ M<(∑ i, F (G i))) ∧
    (∑ i, E (G i)*y i)+(M-∑ i, E (G i))*diag =
      M*diag+∑ i, (∑ r ∈ s i, E (g i r))*(y i-diag) := by
  have p (i : J) := labels (s i) (g i) (w i) E F (G i) T
    (select i) (silent _) (allowed i)
  constructor
  · exact OddTotal.lift (fun i => E (G i)) (fun i => F (G i))
      (fun i => ∑ r ∈ s i, w i r) M B nonneg cap (fun i => (p i).2) size small total
  · rw [CenteredMass.diagonal (fun i => E (G i)) y diag M]
    congr 1
    exact sum_congr rfl fun i _ => by rw [(p i).1]

end Akita.AnchorBlock
