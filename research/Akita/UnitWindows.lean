import Akita.ShiftRank
import Akita.LowBitOperators
import Mathlib.Data.Fin.Tuple.Sort

/-! I0308. Slot pressure of signed shifts and an optimal ordering
of bounded digit copies for long inputs. -/
namespace Akita.UnitWindows
open Finset
variable {I J K : Type*} [Fintype J] [Fintype K] {n : ℕ}

/--
id: F2170
from: [I0308, I0306, F1734, F2128, F2159, E02466]
keywords: [signed permutation, exact slot pressure, cyclic windows, symmetric box]

For an independently variable input digit box the local test
depends only on absolute mass. Negacyclic signs do not change it.
-/
theorem slot (w : I → J → ℤ) (s : K → I ≃ I) (eps : I → K → ℤ)
    (signs : ∀ i k, |eps i k| = 1) (i : I) (c M : ℤ) (hc : 0 ≤ c) :
    (∀ u : K × J → ℤ, (∀ t, |u t| ≤ c) →
      |∑ t, (eps i t.1 * w (s t.1 i) t.2) * u t| ≤ M) ↔
    (∑ k, ∑ j, |w (s k i) j|) * c ≤ M := by
  rw [DerivedCommitment.box (fun t : K × J => eps i t.1 * w (s t.1 i) t.2) c M hc]
  simp only [Fintype.sum_prod_type, abs_mul, signs, one_mul]

/--
id: F2171
from: [I0308, F1734, F2170, E02466]
keywords: [weight mass, shift count, signed digit, packing lower bound]

Averaging the local capacity tests gives a bound independent
of the ordering of the columns, shifts or lanes.
-/
theorem total [Fintype I] (w : I → J → ℤ) (s : K → I ≃ I) (N : ℤ)
    (fit : ∀ i, ∑ k, ∑ j, |w (s k i) j| ≤ N) :
    (Fintype.card K : ℤ) * (∑ i, ∑ j, |w i j|) ≤ (Fintype.card I : ℤ) * N := by
  have h := sum_le_sum (s := (univ : Finset I)) fun i _ => fit i
  rw [sum_comm] at h
  have eq (k : K) : (∑ i, ∑ j, |w (s k i) j|) = ∑ i, ∑ j, |w i j| :=
    (s k).sum_comp (fun i => ∑ j, |w i j|)
  simpa only [eq, sum_const, card_univ, nsmul_eq_mul] using h

def across (d c : Fin n → ℕ) (h : ℕ) :=
  ((univ.filter (fun i => d i ≤ h)).image c) ∩
    ((univ.filter (fun i => h < d i)).image c)

def extra (d c : Fin n → ℕ) (width : ℕ) := ∑ h ∈ range width, #(across d c h)

/--
id: F2172
from: [I0308, F2158, E02465, E02466]
keywords: [interval, degree cut, copy span, occupied levels]

A copy pays one extra position for every degree cut separating
two of its units.
-/
theorem cut (d c : Fin n → ℕ) (h a : ℕ) :
    a ∈ across d c h ↔ ∃ i j, d i ≤ h ∧ h < d j ∧ c i = a ∧ c j = a := by
  simp only [across, mem_inter, mem_image, mem_filter, mem_univ, true_and]
  constructor
  · rintro ⟨⟨i,u,r⟩,⟨j,v,t⟩⟩
    exact ⟨i,j,u,v,r,t⟩
  · rintro ⟨i,j,u,v,r,t⟩
    exact ⟨⟨i,u,r⟩,⟨j,v,t⟩⟩

/--
id: F2173
from: [I0308, F2172, E02465]
keywords: [consecutive assignment, unique crossing, degree cut, sorted units]

In a consecutive allocation at most one copy crosses each boundary.
-/
theorem single {d c : Fin n → ℕ} (hd : Monotone d) (hc : Monotone c) (h : ℕ) :
    #(across d c h) ≤ 1 := by
  apply card_le_one.mpr
  intro a ha b hb
  obtain ⟨i,j,l,r,u,v⟩ := (cut _ _ _ _).mp ha
  obtain ⟨i',j',l',r',u',v'⟩ := (cut _ _ _ _).mp hb
  have ij : i < j' := hd.reflect_lt (l.trans_lt r')
  have ji : i' < j := hd.reflect_lt (l'.trans_lt r)
  exact le_antisymm (by rw [← u,← v']; exact hc ij.le) (by rw [← u',← v]; exact hc ji.le)

/--
id: F2174
from: [I0308, F2172, E02466]
keywords: [prefix, sorting, copy size, uncrossing, gap preservation]

If the old allocation respects a degree cut, reordering its labels
into sorted order preserves that cut. Labels are ordered by minima.
-/
theorem preserve {d : Fin n → ℕ} (hd : Monotone d) (c : Fin n → ℕ)
    (e : Equiv.Perm (Fin n)) (he : Monotone (c ∘ e)) (lo : ℕ → ℕ)
    (hl : Monotone lo) (h : ℕ) (same : ∀ i, d i ≤ h ↔ lo (c i) ≤ h) :
    ∀ i, d i ≤ h ↔ lo (c (e i)) ≤ h := by
  let s := univ.filter fun i => d i ≤ h
  let t := univ.filter fun i => d (e i) ≤ h
  have count : #s = #t := by
    have x := Equiv.sum_comp e (fun i => if d i ≤ h then (1:ℕ) else 0)
    simpa [s,t] using x.symm
  have eq : s = t := by
    by_cases st : s ⊆ t
    · exact eq_of_subset_of_card_le st count.ge
    obtain ⟨i,hi,nt⟩ := not_subset.mp st
    have li : d i ≤ h := (mem_filter.mp hi).2
    have miss : ¬lo (c (e i)) ≤ h := fun w =>
      nt (mem_filter.mpr ⟨mem_univ _, (same _).mpr w⟩)
    refine (eq_of_subset_of_card_le (show t ⊆ s from ?_) count.le).symm
    intro j hj
    have small := (same (e j)).mp (mem_filter.mp hj).2
    have lt : j < i := lt_of_not_ge fun ge => miss ((hl (he ge)).trans small)
    exact mem_filter.mpr ⟨mem_univ _, (hd lt.le).trans li⟩
  intro i
  rw [← same]
  have := show i ∈ s ↔ i ∈ t by rw [eq]
  simpa [s,t] using this

/--
id: F2175
from: [I0308, F2172, F2173, F2174, E02466]
keywords: [uncrossing, optimal order, fixed copy sizes, minimum span]

Sort copy labels by their least occupied degree and refill
consecutively. Every cut costs at most what it did originally.
-/
theorem uncross {d : Fin n → ℕ} (hd : Monotone d) (c : Fin n → ℕ)
    (lo : ℕ → ℕ) (hl : Monotone lo) (low : ∀ i, lo (c i) ≤ d i)
    (hit : ∀ i, ∃ j, c j = c i ∧ d j = lo (c i)) (h : ℕ) :
    #(across d (c ∘ Tuple.sort c) h) ≤ #(across d c h) := by
  have mon := Tuple.monotone_sort c
  by_cases p : 0 < #(across d c h)
  · exact (single hd mon h).trans p
  have same (i : Fin n) : d i ≤ h ↔ lo (c i) ≤ h := by
    refine ⟨fun v => (low i).trans v, fun v => le_of_not_gt fun gt => ?_⟩
    obtain ⟨j,hj,hx⟩ := hit i
    exact p (card_pos.mpr ⟨c i, (cut _ _ _ _).mpr ⟨j,i,hx.le.trans v,gt,hj,rfl⟩⟩)
  have after := preserve hd c (Tuple.sort c) mon lo hl h same
  by_contra! z
  obtain ⟨a,ha⟩ := card_pos.mp (lt_of_le_of_lt (Nat.zero_le _) z)
  obtain ⟨i,j,l,r,u,v⟩ := (cut _ _ _ _).mp ha
  have eq : c (Tuple.sort c i) = c (Tuple.sort c j) := u.trans v.symm
  exact (not_le_of_gt r) ((after j).mpr (eq ▸ (after i).mp l))

/--
id: F2176
from: [I0308, F2175, E02466]
keywords: [copy allocation, sum of lengths, digit intervals, weight units]

The new allocation has the very same loads at every label and
cannot increase the sum of all spans.
-/
theorem sorted {d : Fin n → ℕ} (hd : Monotone d) (c : Fin n → ℕ)
    (lo : ℕ → ℕ) (hl : Monotone lo) (low : ∀ i, lo (c i) ≤ d i)
    (hit : ∀ i, ∃ j, c j = c i ∧ d j = lo (c i)) (width : ℕ) :
    ∃ a : Fin n → ℕ, Monotone a ∧ (∀ u : ℕ → ℕ, ∑ i, u (a i) = ∑ i, u (c i)) ∧
      extra d a width ≤ extra d c width := by
  refine ⟨c ∘ Tuple.sort c, Tuple.monotone_sort c, fun u => ?_, ?_⟩
  · exact Equiv.sum_comp (Tuple.sort c) (fun i => u (c i))
  · exact sum_le_sum fun h _ => uncross hd c lo hl low hit h

/--
id: F2177
from: [I0308, F2158, F2173, E02465]
keywords: [ordered fill, slot count, row length, radix interval]

Filling copies of N slots consecutively has an overhead of at most
one position per possible cut, regardless of the number of copies.
-/
theorem fill {d : Fin n → ℕ} (hd : Monotone d) (N k width : ℕ)
    (pos : 0 < N) (fits : n ≤ k*N) :
    let a := fun i : Fin n => i.val/N
    (∀ i, a i < k) ∧ (∀ j, #{i | a i = j} ≤ N) ∧ extra d a width ≤ width := by
  let a := fun i : Fin n => i.val/N
  have mon : Monotone a := fun _ _ h => Nat.div_le_div_right h
  refine ⟨fun i => (Nat.div_lt_iff_lt_mul pos).mpr (i.isLt.trans_le fits),fun j => ?_,?_⟩
  · change #{i | a i = j} ≤ N
    rw [← card_range N]
    apply card_le_card_of_injOn (fun i : Fin n => i.val%N)
      (fun _ _ => mem_range.mpr (Nat.mod_lt _ pos))
    intro i hi m hm he
    have eq : i.val/N=m.val/N := (mem_filter.mp hi).2.trans (mem_filter.mp hm).2.symm
    apply Fin.ext
    exact (Nat.mod_add_div i.val N).symm.trans
      (by rw [eq,show i.val%N=m.val%N from he,Nat.mod_add_div])
  · exact (sum_le_sum (s := range width) fun h _ => single hd mon h).trans (by simp)

/--
id: F2178
from: [I0308, F2177, E02465]
keywords: [optimal copies, long input, span bound, peak overlap]

When the whole weight support has smaller span than the input
length, no extra copy can pay for itself by shortening the spans.
-/
theorem count (e width k more cheap other : ℕ)
    (long : width < e) (small : cheap ≤ width) (add : k < more) :
    k*e+cheap < more*e+other := by
  have x := Nat.mul_le_mul_right e add
  rw [Nat.succ_mul] at x
  omega

/--
id: F2179
from: [I0308, F2153, F2172, E02462, E02465]
keywords: [contiguous digit interval, nonoverlap, radix shift, disjoint packing]

An interval allocated through its last digit plus the input tail
contains every shifted coefficient without a carry into the next interval.
-/
theorem inside (off a b l r e : ℕ) (lo : l ≤ a) (hi : a ≤ r) (digit : b < e) :
    off ≤ off+(a-l)+b ∧ off+(a-l)+b < off+(r-l)+e ∧
    l+(a-l+b) = a+b := by omega

end Akita.UnitWindows
