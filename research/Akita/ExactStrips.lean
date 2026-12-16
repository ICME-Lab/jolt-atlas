import Akita.AlignedRuns
import Akita.SinkSlots

/-! I0438. Exact-length paired causal reads with no per-head rounding. -/
namespace Akita.ExactStrips
open Finset QuotientReads

def slot (n i c : ℕ) : Bool × ℕ × ℕ :=
  if c ≤ i then (false,i,c) else (true,n-1-i,n-c)

def inverse (n : ℕ) (t : Bool × ℕ × ℕ) : ℕ × ℕ :=
  if t.1 then (n-1-t.2.1,n-t.2.2) else t.2

/--
id: F2983
from: [I0438, I0149, F0687, E03057]
keywords: [two heads, rectangular packing, triangular attention, exact length]

The two triangles, including both diagonals, fill one rectangle.
This holds at both odd and even lengths.
-/
theorem valid {n i c : ℕ} (hi : i<n) (hc : c≤n) :
    let z := slot n i c
    z.2.1<n ∧ z.2.2≤z.2.1 ∧ inverse n z=(i,c) := by
  unfold slot
  split <;> simp [inverse] <;> omega

/--
id: F2984
from: [I0438, F2983]
keywords: [exact packing, reflected triangle, inverse coordinate]

Every active key has the indicated unique preimage by F2983.
-/
theorem cover {n i j : ℕ} (h : Bool) (hi : i<n) (hj : j ≤ i) :
    let z := inverse n (h,i,j)
    z.1<n ∧ z.2≤n ∧ slot n z.1 z.2=(h,i,j) := by
  cases h
  · simp [inverse,slot,hj,hi]
    omega
  · have g : ¬ n-j ≤ n-1-i := by omega
    simp [inverse,slot,g]
    omega

/--
id: F2985
from: [I0438, I0433, F2948, F2950, F2951, E03057]
keywords: [exact prompt, rotating window, paired prefix, arbitrary capacity]

Before the window first fills, the domain is causal. In every
subsequent row every local slot is occupied exactly once.
-/
theorem localRows {T S W i : ℕ} (hw : 0<W) (hi : i<T) :
    (i < S+W → ∀ j, SinkSlots.live S W i j ↔ j ≤ i) ∧
    (S+W ≤ i → ∀ c < S+W, ∃! j, j<T ∧ SinkSlots.live S W i j ∧ SinkSlots.place S W j=c) := by
  constructor
  · intro h j
    unfold SinkSlots.live
    omega
  · intro h c hc
    obtain ⟨j,⟨hj,e⟩,unique⟩ := SinkSlots.filled hw (S:=S) (i:=i) (c:=c) (by omega)
    refine ⟨j,⟨hj.1.trans_lt hi,hj,e⟩,?_⟩
    exact fun k hk => unique k hk.2

-- A strip has shape (2^exponent) by height, with the first axis low.
abbrev Strips := List (ℕ × ℕ)
def area (l : Strips) := (l.map (fun v => (2:ℕ)^v.1*v.2)).sum
def scan (l : Strips) := (l.map (fun v => (2:ℕ)^v.1+v.2)).sum

inductive Tiles : ℕ → ℕ → Strips → Prop
  | empty (x : ℕ) : Tiles x 0 []
  | flip {x y l} : Tiles x y l → Tiles y x l
  | cut {x y e l} : 2^e ≤ x → Tiles (x-2^e) y l → Tiles x y ((e,y)::l)

/--
id: F2986
from: [I0438, E03057]
keywords: [dyadic decomposition, area, no padding, rectangle cut]

Each recursive cut partitions the same integer rectangle.
-/
theorem exactArea {x y : ℕ} {l : Strips} (h : Tiles x y l) : area l=x*y := by
  induction h with
  | empty => simp [area]
  | flip _ ih => rw [ih,mul_comm]
  | @cut x y e l ok _ ih =>
    change 2^e*y+area l=x*y
    rw [ih,← add_mul,Nat.add_sub_of_le ok]

def good (x y : ℕ) (l : Strips) :=
  Tiles x y l ∧ scan l ≤ 3*(x+y) ∧
  (∀ v ∈ l, (2:ℕ)^v.1 ≤ max x y) ∧ l.Pairwise (fun u v => v.1≤u.1)

/--
id: F2987
from: [I0438, F2986, E03057]
keywords: [dyadic strip, linear scan, arbitrary length, longer side]

At every step choose the largest dyadic strip on the longer axis.
Its two side lengths sum to at most three times the width removed.
The widths never increase, even across changes of orientation.
-/
theorem strips (x y : ℕ) : ∃ l, good x y l := by
  suffices aux : ∀ n a b : ℕ, a+b=n → ∃ l, good a b l from aux (x+y) x y rfl
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    have peel (a b : ℕ) (le : b≤a) (total : a+b=n) : ∃ l, good a b l := by
      by_cases z : b=0
      · subst b
        exact ⟨[], Tiles.empty a, by simp [scan], by simp, by simp⟩
      let e := a.log2
      have lo : 2^e≤a := Nat.log2_self_le (by omega : a≠0)
      have hi : a<2^e*2 := by simpa only [e,pow_succ] using Nat.lt_log2_self (n:=a)
      have pos : 0<2^e := by positivity
      obtain ⟨l,shape,price,small,order⟩ := ih (a-2^e+b) (by omega) _ _ rfl
      refine ⟨(e,b)::l, Tiles.cut lo shape, ?_, ?_, ?_⟩
      · change 2^e+b+scan l≤3*(a+b)
        omega
      · intro v hv
        rcases List.mem_cons.mp hv with rfl|h
        · exact lo.trans (le_max_left _ _)
        · exact (small _ h).trans (by omega)
      · refine List.pairwise_cons.mpr ⟨?_,order⟩
        intro v hv
        have hv' := small v hv
        change v.1≤e
        by_contra! fail
        have : 2^(e+1) ≤ (2:ℕ)^v.1 := Nat.pow_le_pow_right (by decide) fail
        rw [pow_succ] at this
        omega
    intro a b total
    by_cases h : b≤a
    · exact peel a b h total
    obtain ⟨l,shape,cost,cap,order⟩ := peel b a (by omega) (by omega)
    refine ⟨l,shape.flip,by omega,?_,order⟩
    rwa [max_comm]

/--
id: F2988
from: [I0438, I0371, F0920, F2556, F2987]
keywords: [multilinear evaluation, strip alignment, separable coefficient, packed forest]

Arbitrary high lengths are possible. The complete preceding strips
produce a whole number of low-axis chunks at this width.
-/
theorem factors {F : Type*} [Field F] (l : Strips) (x y : List F)
    (order : ∀ v ∈ l, x.length≤v.1) :
    ∃ k : ℕ, area l=2^x.length*k ∧ ∀ i < 2^x.length, ∀ j : ℕ,
      weight (x++y) (area l+2^x.length*j+i) = weight x i * weight y (k+j) := by
  obtain ⟨k,h⟩ := AlignedRuns.aligned x.length l order
  refine ⟨k,h,?_⟩
  intro i hi j
  rw [show area l = _ from h, ← mul_add, PackedForest.factorWeight _ _ _ _ hi]

/--
id: F2989
from: [I0438, F2987, F2988]
keywords: [forest boundary, high cut, linear scan, low-axis replication]

Splitting the high dimension to change trees duplicates just
one low axis in the sum of the side lengths.
-/
theorem highCut (d a b : ℕ) :
    d*(a+b) = d*a+d*b ∧ d+a+(d+b)=d+(a+b)+d := by
  exact ⟨Nat.mul_add .., by omega⟩

/--
id: F2990
from: [I0438, F0919, F2987, F2989, E03057]
keywords: [exact forest, arbitrary tail, power of two, binary decomposition]

At a new block start, choose the largest allowed power of two
under the remaining area. Every pending low axis divides it.
-/
theorem next (cap a n : ℕ) (small : a ≤ cap) (pending : 2^a ≤ n) :
    2^a ∣ 2^min cap n.log2 ∧ (2:ℕ)^min cap n.log2 ≤ n := by
  have pos : 0 < (2:ℕ)^a := by positivity
  have hn : n ≠ 0 := by omega
  exact ⟨pow_dvd_pow 2 (le_min small ((Nat.le_log2 hn).mpr pending)),
    (Nat.pow_le_pow_right (by decide) (min_le_right cap _)).trans (Nat.log2_self_le hn)⟩

end Akita.ExactStrips
