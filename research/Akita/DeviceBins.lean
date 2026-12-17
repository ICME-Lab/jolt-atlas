import Akita.SharedBins
import Akita.FoldedCover

/-! I0587. Unordered updates to one base coordinate in a histogram.
A pending item includes its correction between the two atomic calls.
The scheduler chooses any pending item, including any repeated value. -/
namespace Akita.DeviceBins
open Finset RoundTie

abbrev R : ℕ := 2^64
variable {I J : Type}

/--
id: F3918
from: [I0587, F0517, E04161]
keywords: [histogram, limb accumulator, 64-bit addition, worst-case fan-in]

Two separate word accumulators suffice through 2^32 + 1 contributions,
including every partial sum. The threshold is tight for the low digit.
-/
theorem counters (s : Finset I) (v : I → ℕ)
    (cap : s.card ≤ 2^32+1) (small : ∀ i ∈ s, v i < R) :
    (∑ i ∈ s, v i % 2^32) < R ∧ (∑ i ∈ s, v i / 2^32) < R ∧
    (2^32+1)*(2^32-1) = R-1 ∧ R ≤ (2^32+2)*(2^32-1) := by
  have lim (d : I → ℕ) (h : ∀ i ∈ s, d i < 2^32) : (∑ i ∈ s, d i) < R := by
    calc
      _ ≤ ∑ _ ∈ s, ((2:ℕ)^32-1) := sum_le_sum (fun i hi => by have := h i hi; omega)
      _ = s.card * (2^32-1) := by simp
      _ < R := by unfold R; omega
  refine ⟨lim _ (fun i _ => Nat.mod_lt _ (by decide)), lim _ ?_, by decide⟩
  intro i hi
  have := small i hi
  unfold R at this
  omega

/--
id: F3919
from: [I0587, F0518, F0519, F3918, E04161]
keywords: [Akita, late reduction, radix, unordered histogram, base coordinate]

One correction by 59 and one conditional subtraction suffice even for
the recombined counters. The mass can exceed the old 80-bit envelope.
-/
theorem joined (s : Finset I) (v : I → ℕ)
    (cap : s.card ≤ 2^32+1) (small : ∀ i ∈ s, v i < R) :
    let n := (∑ i ∈ s, v i%2^32) + 2^32 * (∑ i ∈ s, v i/2^32)
    n < 2^97 ∧ SharedBins.reduce n = (∑ i ∈ s, v i) % P := by
  dsimp only
  have ⟨a,b,_⟩ := counters s v cap small
  unfold R at a b
  have h : (∑ i ∈ s, v i%2^32) + 2^32 * (∑ i ∈ s, v i/2^32) = ∑ i ∈ s, v i := by
    rw [mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => Nat.mod_add_div _ _
  rw [h]
  have red (n : ℕ) (hn : n < 2^97) : SharedBins.reduce n = n % P := by
    have t : n = SharedBins.shrink n + P * (n/R) := by
      unfold SharedBins.shrink P R
      omega
    have e : n % P = SharedBins.shrink n % P := by
      conv => lhs; rw [t]
      exact Nat.add_mul_mod_self_left _ _ _
    have r : SharedBins.shrink n < 2*P := by unfold SharedBins.shrink P; omega
    rw [e]
    unfold SharedBins.reduce
    split
    · exact (Nat.mod_eq_of_lt ‹_›).symm
    · rw [Nat.mod_eq_sub_mod (by omega : P ≤ SharedBins.shrink n)]
      exact (Nat.mod_eq_of_lt (by omega)).symm
  have hn : (∑ i ∈ s, v i) < 2^97 := by omega
  exact ⟨hn, red _ hn⟩

structure Bin where
  word : ℕ
  pending : Multiset ℕ

def valid (b : Bin) : Prop := b.word < R ∧ ∀ x ∈ b.pending, x < R
def energy (b : Bin) : ℕ := b.word + b.pending.sum + b.pending.card * P

inductive Tick : Bin → Bin → Prop
  | plain (w x : ℕ) (q : Multiset ℕ) (h : w+x < R) :
      Tick ⟨w,x ::ₘ q⟩ ⟨w+x,q⟩
  | wrap (w x : ℕ) (q : Multiset ℕ) (h : R ≤ w+x) :
      Tick ⟨w,x ::ₘ q⟩ ⟨w+x-R,59 ::ₘ q⟩

inductive Run : Bin → ℕ → Bin → Prop
  | idle (a : Bin) : Run a 0 a
  | step {a b c : Bin} {k : ℕ} (t : Tick a b) (r : Run b k c) : Run a (k+1) c

/--
id: F3920
from: [I0587, E04162]
keywords: [Akita, atomic addition, interleaving, end-around carry, potential function]

Every atomic update consumes exactly P of potential. An overflow
schedules one addition of 59, even if this update was itself a correction.
-/
theorem tick {a b : Bin} (t : Tick a b) (h : valid a) :
    valid b ∧ energy a = energy b + P := by
  cases t with
  | plain w x q hx =>
    simp only [valid, energy, Multiset.sum_cons, Multiset.card_cons,
      Multiset.mem_cons, Nat.add_mul, one_mul] at *
    exact ⟨⟨hx,fun i hi => h.2 i (.inr hi)⟩, by omega⟩
  | wrap w x q hx =>
    simp only [valid, energy, Multiset.sum_cons, Multiset.card_cons,
      Multiset.mem_cons, P, R] at *
    have := h.2 x (.inl rfl)
    refine ⟨⟨by omega,?_⟩,by omega⟩
    rintro i (rfl|hi)
    · decide
    exact h.2 i (.inr hi)

/--
id: F3921
from: [I0587, F3920, E04162]
keywords: [arbitrary scheduler, histogram, exact work, finite run, GPU]

The potential identity telescopes over any legal schedule. Pending
increments need not be processed in submission order.
-/
theorem account {a b : Bin} {k : ℕ} (run : Run a k b) (h : valid a) :
    valid b ∧ energy a = energy b + k*P := by
  induction run with
  | idle => exact ⟨h,by simp⟩
  | step t _ ih =>
    obtain ⟨v,he⟩ := tick t h
    obtain ⟨u,eq⟩ := ih v
    exact ⟨u,by rw [he,eq, Nat.add_mul, one_mul, add_assoc]⟩

/--
id: F3922
from: [I0587, F3920, E04162]
keywords: [atomic addition, termination, progress, correction scheduling]

There is no stuck nonempty queue and every step decreases the natural
measure. This models atomic linearization, with no assertion about a
particular device's scheduling fairness.
-/
theorem finish (a : Bin) (h : valid a) : ∃ k w, Run a k ⟨w,0⟩ := by
  by_cases he : a.pending = 0
  · exact ⟨0,a.word,by rw [← he]; exact Run.idle a⟩
  have move : ∃ b, Tick a b := by
    obtain ⟨w,q⟩ := a
    obtain ⟨x,hx⟩ := Multiset.exists_mem_of_ne_zero (show q ≠ 0 from he)
    obtain ⟨s,hq⟩ := Multiset.exists_cons_of_mem hx
    subst q
    exact if lt : w+x < R then ⟨_,.plain _ _ _ lt⟩ else ⟨_,.wrap _ _ _ (by omega)⟩
  obtain ⟨b,t⟩ := move
  obtain ⟨v,e⟩ := tick t h
  obtain ⟨k,w,r⟩ := finish b v
  exact ⟨k+1,w,.step t r⟩
termination_by energy a
decreasing_by rw [e];exact Nat.lt_add_of_pos_right (by decide)

/--
id: F3923
from: [I0587, F3921, F3922, F0519, E04162]
keywords: [modular addition, single accumulator, schedule independence, work bound, contention]

A nonempty bucket of N canonical contributions takes at most 2N−1
atomic additions. Every completed schedule yields the same coordinate
after one conditional subtraction, regardless of the number of keys.
-/
theorem canonical (s : Finset I) (v : I → ℕ) (h : ∀ i ∈ s, v i < P)
    (k w : ℕ) (r : Run ⟨0,s.val.map v⟩ k ⟨w,0⟩) :
    (s.Nonempty → k < 2*s.card) ∧ w < R ∧
    (if w < P then w else w-P) = (∑ i ∈ s, v i) % P := by
  have ok : valid ⟨0,s.val.map v⟩ := by
    refine ⟨show 0 < R by decide,?_⟩
    intro x hx
    obtain ⟨i,hi,rfl⟩ := Multiset.mem_map.mp hx
    exact (h i hi).trans (by decide)
  obtain ⟨good,e⟩ := account r ok
  have eq : (∑ i ∈ s, v i) + s.card*P = w + k*P := by
    simp only [energy,Multiset.sum_zero,Multiset.card_zero,Multiset.card_map,
      Nat.zero_add,Nat.zero_mul,Nat.add_zero] at e
    exact e
  refine ⟨?_,good.1,?_⟩
  · intro hne
    have bound : (∑ i ∈ s, v i) < ∑ _ ∈ s, P :=
      sum_lt_sum_of_nonempty hne h
    simp only [sum_const, smul_eq_mul] at bound
    unfold P at *
    omega
  have res := congrArg (· % P) eq
  dsimp only at res
  rw [Nat.add_mul_mod_self_right,Nat.add_mul_mod_self_right] at res
  rw [res]
  have hw := good.1
  change w < R at hw
  unfold P R at *
  split
  · exact (Nat.mod_eq_of_lt ‹_›).symm
  · rw [Nat.mod_eq_sub_mod (by omega : 18446744073709551557 ≤ w)]
    exact (Nat.mod_eq_of_lt (by omega)).symm

/--
id: F3924
from: [I0587, F3921, F3923, E04162]
keywords: [atomic addition, tight worst case, adversarial input, repeated weight]

A bucket full of −1 witnesses the worst case for all practical positive
lengths. The work bound holds with equality for every completed schedule.
-/
theorem tight (s : Finset I) (pos : s.Nonempty) (size : s.card ≤ P-59)
    (k w : ℕ) (r : Run ⟨0,s.val.map (fun _ => P-1)⟩ k ⟨w,0⟩) :
    k + 1 = 2*s.card ∧ w = P-s.card := by
  have ok : valid ⟨0,s.val.map (fun _ => P-1)⟩ := by
    refine ⟨show 0 < R by decide,?_⟩
    intro x hx
    obtain ⟨_,_,rfl⟩ := Multiset.mem_map.mp hx
    decide
  obtain ⟨good,e⟩ := account r ok
  have eq : (∑ _ ∈ s, (P-1)) + s.card*P = w + k*P := by
    simp only [energy,Multiset.sum_zero,Multiset.card_zero,Multiset.card_map,
      Nat.zero_add,Nat.zero_mul,Nat.add_zero] at e
    exact e
  have hw : w < R := good.1
  have hp := card_pos.mpr pos
  rw [sum_const,smul_eq_mul] at eq
  unfold P R at *
  omega

/--
id: F3925
from: [I0587, F1363, F3923, E04162]
keywords: [histogram, atomic scatter, linear projection, repeated key, weighted lookup]

One finished counter per key realizes the repeated-key projection,
even when each key has a different order of atomic updates.
-/
theorem weighted {A : Type*} [Field A] [CharP A P] [Fintype I] [Fintype J] [DecidableEq I]
    (slot : J → I) (v : J → ℕ) (x : I → A) (small : ∀ j, v j < P)
    (k w : I → ℕ)
    (r : ∀ i, Run ⟨0,(univ.filter (fun j => slot j = i)).val.map v⟩ (k i) ⟨w i,0⟩) :
    (∑ i, ((if w i < P then w i else w i-P : ℕ) : A) * x i) =
      ∑ j, (v j : A) * x (slot j) := by
  rw [FoldedCover.transpose slot (fun j => (v j : A)) x]
  refine sum_congr rfl fun i _ => ?_
  rw [(canonical _ _ (fun j _ => small j) _ _ (r i)).2.2]
  have lift (n : ℕ) : ((n % P : ℕ) : A) = (n : A) := by
    have r := congrArg (fun a : ℕ => (a : A)) (Nat.mod_add_div n P)
    simpa only [Nat.cast_add,Nat.cast_mul,CharP.cast_eq_zero A P,zero_mul,add_zero] using r
  rw [lift, Nat.cast_sum, sum_filter, FoldedCover.scatter]

/--
id: F3926
from: [I0587, F3918, E04161]
keywords: [Qwen3-0.6B, occurrence budget, triangle, weighted histogram, radix scan]

In the largest admitted request, even a collapse of all keys to one
slot stays below the split-counter threshold. The packed prefix scan
also has no carry from its count of edits to the count of extra scores.
-/
theorem sites (t r : ℕ) (a : r ≤ t) (b : t ≤ 1024) :
    84*1024*t + 448*(t*(t+1)/2) ≤ 2^32+1 ∧
    (112*t+149*r)*1024 < 2^32 := by
  have : t * (t+1) ≤ 1024*(1024+1) := Nat.mul_le_mul b (Nat.succ_le_succ b)
  omega

end Akita.DeviceBins
