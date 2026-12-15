import Akita.FourRouter

/-! I0281. One range per candidate proves a set selected in decreasing
score order with increasing indices at ties, even with repeated claims. -/
namespace Akita.TopSet
open Finset
noncomputable section

variable {I J : Type*} [Fintype I] [LinearOrder I] [Fintype J]
variable {p : ℕ} {B L lo : ℤ}

def late (w i : I) : ℤ := if w < i then 1 else 0
def precedes (s : I → ℤ) (i j : I) := s j < s i ∨ (s i=s j ∧ i<j)

def wire (s r g : I → ℤ) (w : I) (B : ℤ) (v : ZMod p) :=
  ∀ i, 0 ≤ g i ∧ g i < B ∧
    (g i : ZMod p)=((s i-late w i+B*(1-r i) : ℤ) : ZMod p)-v

omit [Fintype I] in
/--
id: F1908
from: [I0281, F0058, E02308, E02311]
keywords: [integer lift, common offset, comparison, modular difference]

The same field offset cancels from two keys before lifting. The
integer difference is small even with bounded signed multiplicities. -/
theorem difference (s r g : I → ℤ) (w : I) (v : ZMod p)
    (hB : 0 < B) (size : 2*(B*(2*L+1)) < (p : ℤ))
    (hs : ∀ i, lo ≤ s i ∧ s i < lo+B)
    (hr : ∀ i, |r i| ≤ L) (hw : wire s r g w B v) (i j : I) :
    g i-g j+B*(r i-r j)=s i-late w i-(s j-late w j) := by
  have gi := hw i
  have gj := hw j
  have si := hs i
  have sj := hs j
  have a := hr i
  have b := hr j
  rw [abs_le] at a b
  have u := mul_le_mul_of_nonneg_left (show -(2*L) ≤ r i-r j by omega) hB.le
  have t := mul_le_mul_of_nonneg_left (show r i-r j ≤ 2*L by omega) hB.le
  refine Parity.no_wrap (p:=p) (M:=B*(2*L+1)) ?_ ?_ size ?_
  · rw [abs_le]
    constructor <;> nlinarith [gi.1,gi.2.1,gj.1,gj.2.1]
  · have : B ≤ B*(2*L+1) := by nlinarith
    rw [abs_le]
    unfold late
    split_ifs <;> omega
  · push_cast
    rw [gi.2.2,gj.2.2]
    push_cast
    ring

omit [Fintype I] in
/--
id: F1909
from: [I0281, F1908, E02311]
keywords: [multiplicity, adjacent values, score alphabet, integral spread]

Any two multiplicities differ by at most one, whether or not
one of the submitted addresses actually appears in the list. -/
theorem spread (s r g : I → ℤ) (w : I) (v : ZMod p)
    (hB : 0 < B) (size : 2*(B*(2*L+1)) < (p : ℤ))
    (hs : ∀ i, lo ≤ s i ∧ s i < lo+B)
    (hr : ∀ i, |r i| ≤ L) (hw : wire s r g w B v) (i j : I) :
    r i ≤ r j+1 := by
  have d := difference s r g w v hB size hs hr hw i j
  by_contra! h
  have h2 := mul_le_mul_of_nonneg_left (show 2 ≤ r i-r j by omega) hB.le
  have si := hs i
  have sj := hs j
  have u := (hw i).1
  have t := (hw j).2.1
  unfold late at d
  rw [mul_comm B 2] at h2
  split_ifs at d <;> omega

omit [LinearOrder I] in
/--
id: F1910
from: [I0281, E02311]
keywords: [integral mass, bitness, signed count, extremal entry]

Spread one and an average in the unit interval force a binary row.
Only the mass bound and integer differences are required here. -/
theorem binary (r : I → ℤ) (h : ∀ i j, r i ≤ r j+1)
    (mass : 0 ≤ ∑ i, r i ∧ ∑ i, r i ≤ (Fintype.card I : ℤ)) (i : I) :
    r i=0 ∨ r i=1 := by
  have l : 0 ≤ r i := by
    by_contra! hn
    have t : ∑ j, r j < ∑ _j : I, (0 : ℤ) := by
      apply sum_lt_sum
      · intro j _
        have := h j i
        omega
      · exact ⟨i,mem_univ _,hn⟩
    simp only [sum_const_zero] at t
    omega
  have u : r i ≤ 1 := by
    by_contra! hn
    have t : ∑ _j : I, (1 : ℤ) < ∑ j, r j := by
      apply sum_lt_sum
      · intro j _
        have := h i j
        omega
      · exact ⟨i,mem_univ _,hn⟩
    simp at t
    omega
  omega

/--
id: F1911
from: [I0281, F1908, F1909, F1910, E02308]
keywords: [top-k, stable ties, priority, arbitrary offset]

Every admitted site precedes every rejected site. The offset need
not equal the last accepted score for this claim. -/
theorem partition (s r g : I → ℤ) (w : I) (v : ZMod p)
    (hB : 0 < B) (size : 2*(B*(2*L+1)) < (p : ℤ))
    (hs : ∀ i, lo ≤ s i ∧ s i < lo+B)
    (hr : ∀ i, |r i| ≤ L) (hw : wire s r g w B v)
    (mass : 0 ≤ ∑ i, r i ∧ ∑ i, r i ≤ (Fintype.card I : ℤ)) :
    (∀ i, r i=0 ∨ r i=1) ∧ (∀ i j, r i=1 → r j=0 → precedes s i j) := by
  refine ⟨binary r (spread s r g w v hB size hs hr hw) mass,?_⟩
  intro i j hi hj
  have d := difference s r g w v hB size hs hr hw i j
  rw [hi,hj,sub_zero,mul_one] at d
  have u := (hw i).1
  have t := (hw j).2.1
  unfold late at d
  unfold precedes
  split_ifs at d
  · left; omega
  · left; omega
  · exact (lt_or_eq_of_le (show s j ≤ s i by omega)).imp id
      (fun e => ⟨e.symm,by order⟩)
  · left; omega

def count (a : J → I) (i : I) : ℤ := ((univ.filter fun j => a j=i).card : ℤ)

/--
id: F1912
from: [I0281, E02311]
keywords: [address count, support, cardinality, sparse transpose]

Each list occurrence contributes one to the mass even before the
distinctness theorem applies. -/
theorem histogram (a : J → I) :
    (∀ i, |count a i| ≤ (Fintype.card J : ℤ)) ∧
    (∑ i, count a i) = (Fintype.card J : ℤ) ∧
    (∀ i, count a i=0 ↔ i ∉ Set.range a) := by
  refine ⟨?_,?_,?_⟩
  · intro i
    have := card_filter_le (s:=univ) (fun j => a j=i)
    rw [card_univ] at this
    unfold count
    rw [abs_of_nonneg (by positivity)]
    exact_mod_cast this
  · have one (i : I) : count a i = ∑ j, if a j=i then (1 : ℤ) else 0 := by
      rw [← sum_filter]; simp [count]
    simp_rw [one]
    rw [sum_comm]
    simp
  · intro i
    simp [count,Finset.filter_eq_empty_iff,Set.mem_range]

/--
id: F1913
from: [I0281, F1911, F1912, E02311, E02312]
keywords: [top-k, injective selection, last slot, sparse routing]

Submit a list with no distinctness proof. Its last slot defines
the cut, and any accepting range vector forces distinctness and
the correct set in decreasing score and increasing index order. -/
theorem sparse (s g : I → ℤ) (a : J → I) (last : J) (v : ZMod p)
    (hB : 0 < B) (size : 2*(B*(2*(Fintype.card J : ℤ)+1)) < (p : ℤ))
    (hk : Fintype.card J ≤ Fintype.card I)
    (hs : ∀ i, lo ≤ s i ∧ s i < lo+B)
    (hw : wire s (count a) g (a last) B v) :
    Function.Injective a ∧ ∀ j i, i ∉ Set.range a → precedes s (a j) i := by
  obtain ⟨hr,hc,hz⟩ := histogram a
  have hk' : (Fintype.card J : ℤ) ≤ Fintype.card I := by exact_mod_cast hk
  obtain ⟨bit,sep⟩ := partition s _ g (a last) v hB size hs hr hw
    (by rw [hc]; exact ⟨by positivity,hk'⟩)
  have one (j : J) : count a (a j)=1 :=
    (bit (a j)).resolve_left (fun h => (hz _).mp h ⟨j,rfl⟩)
  refine ⟨?_,fun j i hi => sep _ _ (one j) ((hz i).mpr hi)⟩
  intro j k e
  have t := one k
  unfold count at t
  have le : (univ.filter fun b => a b=a k).card ≤ 1 := by omega
  exact card_le_one.mp le j (mem_filter.mpr ⟨mem_univ j,e⟩)
    k (mem_filter.mpr ⟨mem_univ k,rfl⟩)

omit [Fintype I] in
/--
id: F1914
from: [I0281, E02312]
keywords: [threshold, honest encoding, tie break, tight alphabet]

The last selected site is the honest boundary. The alphabet
width may equal the score width, with no extra tie bit. -/
theorem encode (s r : I → ℤ) (w : I) (hB : 0 < B)
    (hs : ∀ i, lo ≤ s i ∧ s i < lo+B)
    (hr : ∀ i, r i=0 ∨ r i=1) (hit : r w=1)
    (h : ∀ i, r i=1 → i=w ∨ precedes s i w)
    (u : ∀ i, r i=0 → precedes s w i) :
    ∃ g : I → ℤ, g w=0 ∧ wire (p:=p) s r g w B (s w) := by
  refine ⟨fun i => s i-late w i+B*(1-r i)-s w,?_,?_⟩
  · simp [late,hit]
  intro i
  have si := hs i
  have sw := hs w
  have b : 0 ≤ s i-late w i+B*(1-r i)-s w ∧ s i-late w i+B*(1-r i)-s w < B := by
    unfold late
    rcases hr i with he|he
    · rcases u i he with t|⟨t,e⟩
      · rw [he,sub_zero,mul_one]; split_ifs <;> omega
      · rw [he,sub_zero,mul_one,if_pos e]; omega
    · rw [he,sub_self,mul_zero]
      rcases h i he with e|t|⟨t,e⟩
      · subst i; simp; exact hB
      · split_ifs <;> omega
      · rw [if_neg (not_lt_of_ge e.le)]; omega
  exact ⟨b.1,b.2,by push_cast; rfl⟩

omit [Fintype I] in
/--
id: F1915
from: [I0281, F1908, E02312]
keywords: [order statistic, attained threshold, selected score]

An authenticated zero at the last selected site identifies the
threshold and proves its exact rank among the selected sites. -/
theorem attain (s r g : I → ℤ) (w : I) (v : ZMod p)
    (hB : 0 < B) (size : 2*(B*(2*L+1)) < (p : ℤ))
    (hs : ∀ i, lo ≤ s i ∧ s i < lo+B)
    (hr : ∀ i, |r i| ≤ L) (hw : wire s r g w B v) (hit : r w=1) (z : g w=0) :
    (s w : ZMod p)=v ∧ ∀ i, r i=1 → i=w ∨ precedes s i w := by
  have val := (hw w).2.2
  simp [hit,z,late] at val
  refine ⟨sub_eq_zero.mp val.symm,?_⟩
  intro i hi
  by_cases he : i=w
  · exact Or.inl he
  right
  have d := difference s r g w v hB size hs hr hw i w
  simp only [hit,hi,sub_self,mul_zero,z,sub_zero,late,lt_self_iff_false,if_false] at d
  have gi := (hw i).1
  unfold precedes
  rcases lt_or_gt_of_ne he with l|l
  · rw [if_neg (not_lt_of_ge l.le)] at d
    exact (lt_or_eq_of_le (show s w ≤ s i by omega)).imp id (fun h => ⟨h.symm,l⟩)
  · rw [if_pos l] at d
    left; omega

/--
id: F1916
from: [I0281, F1903, E02312]
keywords: [address projection, lookup, suffix, transpose]

For arbitrary selector coefficients, fold the mass and the cut
into the K address reads. No extra address is evaluated. -/
theorem transpose {F : Type*} [CommRing F] (y : J → I → F) (last : J)
    (f s : I → F) (v b : F) :
    (∑ i, f i*(s i-v-(∑ j, if j < i then y last j else 0)+b*(1-∑ t, y t i))) =
    (∑ i, f i*(s i-v+b)) - (∑ t, ∑ i, b*f i*y t i) -
      ∑ j, (∑ i, if j < i then f i else 0)*y last j := by
  have e : (∑ i, f i*(∑ j, if j < i then y last j else 0)) =
      ∑ j, (∑ i, if j < i then f i else 0)*y last j := by
    simp only [mul_sum,sum_mul,mul_ite,ite_mul,mul_zero,zero_mul]
    rw [sum_comm]
  rw [← e, sum_comm (f:=fun t i => b*f i*y t i),← sum_sub_distrib,← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  rw [← mul_sum]
  ring

end
end Akita.TopSet
