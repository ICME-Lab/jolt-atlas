import Akita.TaggedProducts
import Akita.ColumnLookup

/-! I0324. A known residue on one distinguished symbol suffices,
with arbitrary fixed field values in all other histogram entries. -/
namespace Akita.MarkerResidues
open Finset LateResidues ColumnLookup TaggedProducts AnchoredTags
noncomputable section
variable {I F : Type*} [Field F] [DecidableEq F] {p : ℕ}

def admitted (s : Finset I) (k : I → F) (D : Finset F) (m : F) (H : ℕ) : Prop :=
  (∀ i ∈ s, k i ∈ D) ∧ (fiber s k m).card = H

/--
id: F2299
from: [I0324, F0666, F0954, E02534]
keywords: [unit weight, residue, marker count, characteristic, unrestricted field values]

The missing-key test and the exact marker count only require
a lift of the real occurrence counts and one declared number.
-/
theorem force [CharP F p] (s : Finset I) (k : I → F) (D : Finset F) (c : F → F)
    (m : F) (H : ℕ) (len : s.card < p) (sm : H < p) (mark : m ∈ D) (known : c m = H)
    (ok : ∀ x ∈ poles s k D, bins s k (fun _ => 1) x = pad D c x) :
    admitted s k D m H := by
  have cnt (x : F) (hx : x ∈ poles s k D) :
      ((fiber s k x).card:F) = pad D c x := by simpa [bins] using ok x hx
  constructor
  · intro i hi
    by_contra miss
    have eq := cnt (k i) (mem_union_left _ (mem_image_of_mem k hi))
    rw [pad,if_neg miss] at eq
    exact Poles.missing (F:=F) (p:=p) (fiber s k (k i)).card
      ⟨card_pos.mpr ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩,lt_of_le_of_lt (card_filter_le _ _) len⟩ eq
  · have eq := cnt m (mem_union_right _ mark)
    rw [pad,if_pos mark,known] at eq
    exact CharP.natCast_injOn_Iio F p
      (show (fiber s k m).card < p from lt_of_le_of_lt (card_filter_le _ _) len) sm eq

/--
id: F2300
from: [I0324, F1811, F2299, E02534]
keywords: [two poles, fixed residue, unit direction, rational lookup, soundness]

Two independent poles suffice for a fixed incorrect membership
or marker count claim. No range claim about the other bins enters.
-/
theorem risk [CharP F p] [Fintype F] (s : Finset I) (k : I → F) (D : Finset F)
    (c : F → F) (m : F) (H : ℕ) (len : s.card < p) (sm : H < p)
    (mark : m ∈ D) (known : c m = H) (bad : ¬ admitted s k D m H)
    (a : Finset (F × F)) (ok : ∀ z ∈ a, passes s k (fun _ => 1) D c z.1 ∧
       passes s k (fun _ => 1) D c z.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F) ((s.card+D.card-1)*(s.card+D.card-1)) a := by
  refine both _ _ _ _ _ ?_ a ok
  by_contra! h
  exact bad (force s k D c m H len sm mark known fun x hx => sub_eq_zero.mp (h x hx))

/--
id: F2301
from: [I0324, F2288, E02534]
keywords: [typed residual, arbitrary bins, matching witness, marker preference]

Pick a valid residual for each key, preferring the distinguished
zero whenever the key equals its encoded field value.
-/
theorem choose (s : Finset I) (k : I → F) (D : Finset F) (κ : F) (M : ℤ) (H : ℕ)
    (R : ℤ → ℤ → Prop) (zero : R M 0)
    (cover : ∀ v ∈ D, ∃ t r, R t r ∧ v=(r:F)+κ*t)
    (ok : admitted s k D (κ*M) H) :
    ∃ hit rem : I → ℤ, H ≤ #{i ∈ s | hit i=M} ∧ ∀ i ∈ s,
      R (hit i) (rem i) ∧ k i=(rem i:F)+κ*hit i := by
  have one (i : I) : ∃ t r : ℤ, (k i=κ*M → t=M) ∧ (i ∈ s → R t r ∧ k i=(r:F)+κ*t) := by
    by_cases eq : k i=κ*M
    · exact ⟨M,0,fun _ => rfl,fun _ => ⟨zero,by simp [eq]⟩⟩
    by_cases hi : i ∈ s
    · obtain ⟨t,r,e⟩ := cover _ (ok.1 i hi)
      exact ⟨t,r,fun h => (eq h).elim,fun _ => e⟩
    exact ⟨M,0,fun _ => rfl,fun h => (hi h).elim⟩
  choose t r e using one
  refine ⟨t,r,?_,fun i => (e i).2⟩
  rw [← ok.2]
  apply card_le_card
  intro i hi
  obtain ⟨m,h⟩ := mem_filter.mp hi
  exact mem_filter.mpr ⟨m,(e i).1 h⟩

/--
id: F2302
from: [I0324, F2282, F2301, E02534]
keywords: [integer recovery, marked maximum, reciprocal histogram, translated residual, plateau]

Once membership and the marker mass have been forced, apply the
same anchored-tag proof without constructing an integer histogram.
-/
theorem recoverRow {κ : F} {M B : ℤ} (sep : Separated κ M B)
    (cells : Finset I) (score start tag : I → ℤ) (m : I → F) (w : I → I)
    (D : Finset F) (H : ℕ) (marks : #{i ∈ cells | tag i=M} ≤ H)
    (tt : ∀ i ∈ cells, 0 ≤ tag i ∧ tag i ≤ M)
    (R : ℤ → ℤ → Prop) (zero : R M 0)
    (cover : ∀ v ∈ D, ∃ t r, R t r ∧ v=(r:F)+κ*t)
    (th : ∀ t r, R t r → 0 ≤ t ∧ t ≤ M) (unique : ∀ r, R M r → r=0)
    (mem : ∀ i ∈ cells, w i ∈ cells) (row : ∀ i ∈ cells, m i=m (w i))
    (marked : ∀ i ∈ cells, tag (w i)=M)
    (origin : ∀ i ∈ cells, tag i=M → start i=0)
    (spread : ∀ i ∈ cells, ∀ t r v u, R t r → R v u →
      |score i-score (w i)| + |start i+r| + |start (w i)+u| ≤ B)
    (valid : ∀ i ∈ cells, ∀ r, R (tag i) r → 0 ≤ start i+r)
    (ok : admitted cells (query m κ score start tag) D (κ*M) H) :
    ∀ i ∈ cells, m i=(score (w i):F) ∧ score i ≤ score (w i) ∧
      R (tag i) (score (w i)-score i-start i) := by
  obtain ⟨t,r,count,e⟩ := choose _ _ _ _ _ _ R zero cover ok
  have g := recover sep cells score start tag r t m w tt (fun i hi => th _ _ (e i hi).1)
    mem row marked origin (fun i hi ht => unique _ (by rw [← ht]; exact (e i hi).1))
    (marks.trans count) (fun i hi => spread i hi _ _ _ _ (e i hi).1 (e _ (mem i hi)).1)
    (fun i hi et => valid i hi _ (by rw [← et]; exact (e i hi).1))
    (fun i hi => (e i hi).2)
  intro i hi
  obtain ⟨ht,hm,hg,le⟩ := g i hi
  refine ⟨hm,le,?_⟩
  rw [← ht,hg,add_sub_cancel_left]
  exact (e i hi).1

end
end Akita.MarkerResidues
