import Akita.DeltaBand
import Mathlib.Data.Nat.ModEq

/-! I0433. A fixed block of initial keys and a sliding window at a
dyadic occurrence width, with a separate global head in the empty slots. -/
namespace Akita.SinkSlots
open Finset
variable {S W i j k c T : ℕ}

def live (S W i j : ℕ) := j ≤ i ∧ (j < S ∨ i < j+W)
instance (S W i j : ℕ) : Decidable (live S W i j) := by unfold live; infer_instance
def place (S W j : ℕ) := if j < S then j else S + (j-S)%W

/--
id: F2948
from: [I0433, F0687, F0688]
keywords: [attention sink, rolling cache, occurrence layout, column bound]

A live key fits both the fixed width and the prefix ending at its query. -/
theorem inside (hw : 0 < W) (h : live S W i j) :
    place S W j < min (i+1) (S+W) := by
  have := Nat.mod_lt (j-S) hw
  have := Nat.mod_le (j-S) W
  unfold place
  unfold live at h
  split <;> omega

/--
id: F2949
from: [I0433, F0687, F0688, F2948]
keywords: [sliding attention, residue, injective slot, recent keys]

Two valid keys in one row at the same slot coincide, including
when the moving window is not a power of two. -/
theorem unique (a : live S W i j) (b : live S W i k)
    (same : place S W j=place S W k) : j=k := by
  unfold live at a b
  unfold place at same
  split_ifs at same with u v <;> try omega
  have eq : (j-S) ≡ (k-S) [MOD W] := Nat.add_left_cancel same
  have gap : |((k-S:ℕ):ℤ) - ((j-S:ℕ):ℤ)| < W := by
    rw [abs_lt]; omega
  have := eq.eq_of_abs_lt gap
  omega

/--
id: F2950
from: [I0433, F2948, F2949]
keywords: [dense prefix, unique key, modulo window, causal attention]

Every slot in the compact prefix has a unique live key. -/
theorem filled (hw : 0 < W) (hc : c < min (i+1) (S+W)) :
    ∃! j, live S W i j ∧ place S W j=c := by
  by_cases h : c < S
  · have h1 : live S W i c := ⟨by omega,.inl h⟩
    refine ⟨c,⟨h1,by simp [place,h]⟩,?_⟩
    rintro j ⟨hj,e⟩
    exact unique hj h1 (by simpa [place,h] using e)
  let x := c+W*((i-c)/W)
  have dec := Nat.mod_add_div (i-c) W
  have small := Nat.mod_lt (i-c) hw
  have xs : S ≤ x := by unfold x; omega
  have ok : live S W i x := by unfold live x; omega
  have value : place S W x=c := by
    rw [place,if_neg (not_lt.mpr xs),show x-S=(c-S)+W*((i-c)/W) by unfold x; omega,
      Nat.add_mul_mod_self_left,Nat.mod_eq_of_lt (show c-S<W by omega)]
    omega
  refine ⟨x,⟨ok,value⟩,?_⟩
  rintro j ⟨hj,e⟩
  exact unique hj ok (e.trans value.symm)

/--
id: F2951
from: [I0433, F2948, F2950]
keywords: [attention mask, slot image, row histogram, padding]

The row bijection covers an initial interval and no other slots. -/
theorem image (hw : 0 < W) (hi : i < T) :
    ((range T).filter (live S W i)).image (place S W) =
      range (min (i+1) (S+W)) := by
  ext c
  simp only [mem_image,mem_filter,mem_range]
  constructor
  · rintro ⟨j,⟨_,hj⟩,rfl⟩
    exact inside hw hj
  · intro hc
    obtain ⟨j,⟨hj,e⟩,_⟩ := filled hw hc
    exact ⟨j,⟨hj.1.trans_lt hi,hj⟩,e⟩

variable {R : Type*} [CommRing R]

/--
id: F2952
from: [I0433, F0691, F2949, F2951]
keywords: [row mass, occurrence coefficient, active slot, sink]

A row-only terminal reads a prefix of the column factors. -/
theorem mass (hw : 0 < W) (hi : i < T) (v : ℕ → R) :
    ∑ j ∈ (range T).filter (live S W i), v (place S W j) =
      ∑ c ∈ range (min (i+1) (S+W)), v c := by
  rw [← image hw hi]
  symm
  apply sum_image
  intro j hj k hk eq
  exact unique (mem_filter.mp hj).2 (mem_filter.mp hk).2 eq

def untilKey (T S W j : ℕ) := if j < S then T else min T (j+W)
def pref (T : ℕ) (x : ℕ → R) (e : ℕ) := ∑ i ∈ range T, if i < e then x i else 0

/--
id: F2953
from: [I0433, F0692, F0694, F2372, F2678]
keywords: [physical key, interval transpose, GQA, sliding attention, prefix difference]

Every later key contributes to one interval with a fixed slot.
A sink key contributes through the last query. -/
theorem transpose (T S W : ℕ) (x v y : ℕ → R) :
    (∑ i ∈ range T, ∑ j ∈ range T, if live S W i j then
      x i*v (place S W j)*y j else 0) =
    ∑ j ∈ range T, (pref T x (untilKey T S W j)-pref T x j)*v (place S W j)*y j := by
  rw [sum_comm]
  refine sum_congr rfl fun j hj => ?_
  simp only [pref,← sum_sub_distrib,sum_mul]
  refine sum_congr rfl fun i hi => ?_
  have := mem_range.mp hi
  unfold untilKey live
  split_ifs <;> first | ring1 | omega

def put (b r : ℕ) := (r/b,b+r%b)

/--
id: F2954
from: [I0433, F0687, F0688, F2948]
keywords: [mirror tail, high diagonal, spare slots, packing]

For B=2b the upper-right b by b block is never used by
a local head. A contiguous high diagonal can be stored here. -/
theorem vacant {b r : ℕ} (hb : 0 < b) (hr : r < b*b) :
    (put b r).1 < b ∧ (put b r).2 < 2*b ∧
    ∀ j, live S W (put b r).1 j → place S W j ≠ (put b r).2 := by
  have lo : r/b < b := (Nat.div_lt_iff_lt_mul hb).mpr hr
  have hi := Nat.mod_lt r hb
  simp only [put]
  refine ⟨lo,by omega,?_⟩
  intro j h
  have := Nat.mod_le (j-S) W
  unfold live at h
  unfold place
  split <;> omega

/--
id: F2955
from: [I0433, F0687, F2954]
keywords: [diagonal recovery, rectangular tail, slot decode]

The same spare rectangle distinguishes every two diagonal indices. -/
theorem restore {b r : ℕ} (_hb : 0 < b) :
    b*(put b r).1 + ((put b r).2-b) = r := by
  simp only [put,Nat.add_sub_cancel_left]
  exact (Nat.add_comm _ _).trans (Nat.mod_add_div r b)

/--
id: F2956
from: [I0433, F0690, F2954, F2955]
keywords: [paired head, diagonal functional, padded occurrence, mixed mask]

Apply each tail coefficient at its actual packed address. The other
columns retain their original row and column factors. -/
theorem inject {b n : ℕ} (hb : 0 < b)
    (a v f : ℕ → R) :
    ∑ p ∈ (range n).image (put b), a p.1*v p.2*f (b*p.1+(p.2-b)) =
      ∑ r ∈ range n, a (r/b)*v (b+r%b)*f r := by
  have inj : Set.InjOn (put b) (↑(range n) : Set ℕ) := by
    intro j _ k _ h
    rw [← restore (r:=j) hb,h,restore hb]
  rw [sum_image inj]
  refine sum_congr rfl fun r hr => ?_
  rw [restore hb]
  rfl

end Akita.SinkSlots
