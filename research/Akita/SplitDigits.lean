import Akita.OddCapacity

/-! I0767. Relative overhead of the single split in the ordered fill.
Count low binary digits by successive halving. -/
namespace Akita.SplitDigits
open Finset

def ones : ℕ → ℕ → ℕ
  | 0, _ => 0
  | k+1, n => n%2 + ones k (n/2)

/--
id: F5757
from: [I0756, I0767, E05453]
keywords: [binary carry, endpoint split, three addends, popcount]

In a+b+c with c a single bit the outgoing carry is another
single bit. The high word loses exactly one bit of width.
-/
theorem step (a b c : ℕ) (hc : c ≤ 1) :
    ∃ t : ℕ, t ≤ 1 ∧ (a+b+c)/2 = a/2+b/2+t ∧
      a%2+b%2+c = (a+b+c)%2+2*t := by
  exact ⟨(a%2+b%2+c)/2,by omega,by omega,by omega⟩

/--
id: F5758
from: [I0756, I0767, F5757]
keywords: [binary multiplicity, merged run, subadditivity, logical chunks]

Merging equal labels cannot increase the number of required
chunks, including when a singleton is absorbed into the run.
-/
theorem merge (k a b c : ℕ) (hc : c ≤ 1) :
    ones k (a+b+c) ≤ ones k a + ones k b + c := by
  induction k generalizing a b c with
  | zero => simp [ones]
  | succ k ih =>
    obtain ⟨t,ht,h,eq⟩ := step a b c hc
    simp only [ones,h]
    have p := ih (a/2) (b/2) t ht
    omega

/--
id: F5759
from: [I0767, F5757, F5758, E05453]
keywords: [binary chunks, pivot, relative capacity, carry bound]

Below 2^(k+1) the extra count from a split into two parts
and an optional singleton is at most k. No carry leaves the top.
-/
theorem overhead (k a b c : ℕ) (hc : c ≤ 1) (width : a+b+c < 2^(k+1)) :
    ones (k+1) a + ones (k+1) b + c ≤ ones (k+1) (a+b+c) + k := by
  induction k generalizing a b c with
  | zero =>
    norm_num [ones] at *
    omega
  | succ k ih =>
    obtain ⟨t,ht,h,eq⟩ := step a b c hc
    rw [pow_succ] at width
    have p := ih (a/2) (b/2) t ht (by omega)
    change a%2+ones (k+1) (a/2) + (b%2+ones (k+1) (b/2)) + c ≤
      (a+b+c)%2+ones (k+1) ((a+b+c)/2)+(k+1)
    rw [h]
    omega

/--
id: F5760
from: [I0756, F5757]
keywords: [binary chunks, finite width, positive support, padding]

A width-k value needs at most k low digits. A nonzero value
in that range needs at least one.
-/
theorem bounds (k n : ℕ) (h : n < 2^k) :
    ones k n ≤ k ∧ (ones k n = 0 ↔ n = 0) := by
  induction k generalizing n with
  | zero => simp [ones,show n=0 by omega]
  | succ k ih =>
    rw [pow_succ] at h
    have p := ih (n/2) (by omega)
    rw [ones]
    omega

/--
id: F5761
from: [I0767, F5704, F5759, F5760]
keywords: [odd singleton, zero boundary, 4096 mass, relative capacity]

At a positive current label the original count is at most
4096. At the zero boundary only the full copies and pivot
survive. In either case the increase is at most twelve.
-/
theorem pivot (a b n : ℕ) (old : 0<n) (depth : ℕ) (big : n<2^depth)
    (parts : (n=a+b+1 ∧ n≤4096) ∨ (a≤4096 ∧ b=0)) :
    ones 13 a + ones 13 b + 1 ≤ ones depth n + 12 := by
  have pos := (bounds depth n big).2
  have same (i j n : ℕ) (hi : n<2^i) (hj : n<2^j) : ones i n=ones j n := by
    induction i generalizing j n with
    | zero =>
      have z : n=0 := by omega
      rw [ones,((bounds j n hj).2.mpr z)]
    | succ i ih =>
      cases j with
      | zero =>
        have z : n=0 := by omega
        rw [((bounds (i+1) n hi).2.mpr z)]
        rfl
      | succ j =>
        rw [pow_succ] at hi hj
        rw [ones,ones,ih j (n/2) (by omega) (by omega)]
  rcases parts with ⟨rfl,w⟩|⟨w,rfl⟩
  · rw [same depth 13 _ big (by omega)]
    exact overhead 12 a b 1 (by decide) (by omega)
  · have h : ones 13 a ≤ 12 := by
      by_cases eq : a=4096
      · rw [eq]
        decide
      rw [same 13 12 a (by omega) (by omega)]
      exact (bounds 12 a (by omega)).1
    have z := (bounds 13 0 (by decide)).2.mpr rfl
    omega

/--
id: F5762
from: [I0767, F5701, F5759, F5761]
keywords: [one split class, additive overhead, runs, dyadic chunks]

A single split with the indicated local price applies only once
per row. Deletions and contractions can only improve this bound.
-/
theorem row {G : Type*} [DecidableEq G] (s : Finset G) (p : G) (hp : p∈s)
    (before after : G → ℕ) (k : ℕ)
    (pivotCost : after p ≤ before p+k)
    (other : ∀ i ∈ s, i ≠ p → after i ≤ before i) :
    (∑ i ∈ s, after i) ≤ (∑ i ∈ s, before i)+k := by
  have h : ∀ i ∈ s, after i ≤ before i+if i=p then k else 0 := by
    intro i hi
    by_cases hx : i=p
    · simpa [hx] using pivotCost
    simpa [hx] using other i hi hx
  simpa [sum_add_distrib,hp] using sum_le_sum h
end Akita.SplitDigits
