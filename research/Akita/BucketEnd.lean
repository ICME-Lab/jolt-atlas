import Akita.FiberCover
import Akita.DirectGaps

/-! I0427. Exact bucket search for mixed zero tails and fixed-width positions. -/
namespace Akita.BucketEnd
open Finset FiberCover
variable {I : Type*} {B C U a : ℕ}

def marks (s : Finset I) (D : I → ℕ) (b : ℕ) := s.filter (fun i => b ≤ D i)
def rankOf (D T : I → ℕ) (b : ℕ) (i : I) := (D i - T i) / (b - T i)
def largest (s : Finset I) (D T : I → ℕ) (b : ℕ) := s.sup (rankOf D T b)
def bytes (k w : ℕ) := (k*w+7)/8
def body (s : Finset I) (D T : I → ℕ) (p b : ℕ) :=
  bytes (marks s D b).card (p + Nat.clog 2 (largest s D T b))
def price (s : Finset I) (D T : I → ℕ) (p u cost b : ℕ) :=
  need b u * cost + body s D T p b

/--
id: F2904
from: [I0427, I0327, F2309]
keywords: [mixed zero tail, shifted exception, nonzero class, integer division]

The support of the exact displacements does not need a type tag. -/
theorem support (D T : I → ℕ) (i : I) (valid : T i < B) :
    0 < rankOf D T B i ↔ B ≤ D i := by
  have h : 0 < B-T i := by omega
  unfold rankOf
  rw [← Nat.succ_le_iff,Nat.le_div_iff_mul_le h,Nat.succ_mul,Nat.zero_mul]
  omega

/--
id: F2905
from: [I0427, I0340]
keywords: [sparse displacement, heterogeneous class, antitone maximum]

Every wider valid alphabet has a subset of the marks and a weakly
smaller maximum class, even with a different plateau per key. -/
theorem shrink (s : Finset I) (D T : I → ℕ) (valid : ∀ i ∈ s, T i < B)
    (wider : B ≤ C) :
    marks s D C ⊆ marks s D B ∧ largest s D T C ≤ largest s D T B := by
  constructor
  · intro i hi
    obtain ⟨mem,large⟩ := mem_filter.mp hi
    exact mem_filter.mpr ⟨mem,wider.trans large⟩
  · unfold largest
    apply Finset.sup_le
    intro i hi
    exact le_trans (Nat.div_le_div_left (Nat.sub_le_sub_right wider (T i))
      (Nat.sub_pos_of_lt (valid i hi))) (Finset.le_sup (f:=rankOf D T B) hi)

/--
id: F2906
from: [I0427, F2905]
keywords: [fixed width, byte rounding, interval price, antitone list]

Byte rounding preserves monotonicity of the body. -/
theorem antitoneBody (s : Finset I) (D T : I → ℕ) (p : ℕ)
    (valid : ∀ i ∈ s, T i < B) (wider : B ≤ C) :
    body s D T p C ≤ body s D T p B := by
  obtain ⟨h,j⟩ := shrink s D T valid wider
  exact Nat.div_le_div_right (Nat.add_le_add_right (Nat.mul_le_mul (card_le_card h)
    (Nat.add_le_add_left (Nat.clog_mono_right 2 j) p)) 7)

/--
id: F2907
from: [I0427, F2290, F2906]
keywords: [Akita padding, polynomial capacity, bucket endpoint, optimal search]

Increasing B all the way to the polynomial boundary cannot raise
padded bytes, including the list. -/
theorem endpoint (s : Finset I) (D T : I → ℕ) (p cost : ℕ)
    (valid : ∀ i ∈ s, T i < B) (pos : 0 < B) (capU : 0 < U) :
    let E := need B U * U
    B ≤ E ∧ need E U = need B U ∧ price s D T p U cost E ≤ price s D T p U cost B := by
  let E := need B U * U
  have hi : B ≤ E := (cap pos capU).mp le_rfl
  have h : need E U = need B U := by
    apply le_antisymm ((cap (pos.trans_le hi) capU).mpr le_rfl)
    unfold need
    exact Nat.add_le_add_right (Nat.div_le_div_right (Nat.sub_le_sub_right hi 1)) 1
  refine ⟨hi,h,?_⟩
  change price s D T p U cost E ≤ _
  unfold price
  rw [h]
  exact Nat.add_le_add_left (antitoneBody s D T p valid hi) _

/--
id: F2908
from: [I0427, F2907]
keywords: [empty list, monotone padding, sufficient alphabet, finite search]

As soon as the alphabet covers all gaps, any additional polynomial
has no list saving left. -/
theorem emptyList (s : Finset I) (D T : I → ℕ) (p cost u : ℕ)
    (full : ∀ i ∈ s, D i < B) (wider : B ≤ C) :
    body s D T p B = 0 ∧ price s D T p u cost B ≤ price s D T p u cost C := by
  have z : marks s D B = ∅ := eq_empty_iff_forall_notMem.mpr fun i hi =>
    (not_le.mpr (full i (mem_filter.mp hi).1)) (mem_filter.mp hi).2
  have zz : body s D T p B = 0 := by simp [body,z,bytes]
  have mono : need B u ≤ need C u := Nat.add_le_add_right
    (Nat.div_le_div_right (Nat.sub_le_sub_right wider 1)) 1
  refine ⟨zz,?_⟩
  unfold price
  rw [zz,add_zero]
  exact (Nat.mul_le_mul_right _ mono).trans (Nat.le_add_right _ _)

/--
id: F2909
from: [I0427, F2905]
keywords: [sparse support, byte tie, integer packing]

At eight or more position bits, one more exception strictly increases
the byte charge whenever width does not decrease. -/
theorem strictBody {k l w z : ℕ} (cost : 8 ≤ w) (more : k < l) (wide : w ≤ z) :
    bytes k w < bytes l z := by
  have h := Nat.mul_le_mul (show k+1 ≤ l by omega) wide
  rw [Nat.add_mul,one_mul] at h
  unfold bytes
  omega

/--
id: F2910
from: [I0427, F2905, F2909]
keywords: [bucket tie, fixed width, unchanged positions]

Tying the endpoint from below requires exactly the same shifted
positions. The encoded class integers can still change. -/
theorem sameMarks (s : Finset I) (D T : I → ℕ) (pos : 8 ≤ a)
    (valid : ∀ i ∈ s, T i < B) (wider : B ≤ C)
    (tie : body s D T a B ≤ body s D T a C) :
    marks s D B = marks s D C := by
  obtain ⟨h,j⟩ := shrink s D T valid wider
  symm
  apply eq_of_subset_of_card_le h
  by_contra! more
  exact (not_lt.mpr tie) (strictBody (pos.trans (Nat.le_add_right a _)) more
    (Nat.add_le_add_left (Nat.clog_mono_right 2 j) a))

/--
id: F2911
from: [I0427, F2910]
keywords: [packed class bits, byte slack, maximum class]

With a fixed positive population, the unused bits in the last byte
give an exact class cutoff. -/
theorem allowance {k a m J : ℕ} (positive : 0 < k) (room : a ≤ (8*m)/k) :
    bytes k (a + Nat.clog 2 J) ≤ m ↔ J ≤ 2^((8*m)/k-a) := by
  rw [← Nat.clog_le_iff_le_pow (by decide : 1 < 2)]
  have h : a + Nat.clog 2 J ≤ (8*m)/k ↔ (a + Nat.clog 2 J)*k ≤ 8*m :=
    Nat.le_div_iff_mul_le positive
  rw [Nat.mul_comm (a + Nat.clog 2 J) k] at h
  unfold bytes
  omega

/--
id: F2912
from: [I0427, F2904, F2911]
keywords: [inverse shift, class threshold, smallest key table]

Translate the cap on the largest class to an explicit lower bound
on B for each occupied type. -/
theorem inverse (s : Finset I) (D T : I → ℕ) (m : ℕ)
    (valid : ∀ i ∈ s, T i < B) :
    largest s D T B ≤ m ↔ ∀ i ∈ s, T i + (D i-T i)/(m+1) + 1 ≤ B := by
  rw [largest,Finset.sup_le_iff]
  refine forall_congr' fun i => forall_congr' fun hi => ?_
  have h := valid i hi
  have e : (D i-T i)/(m+1) < B-T i ↔ D i-T i < (B-T i)*(m+1) :=
    Nat.div_lt_iff_lt_mul (by omega)
  rw [mul_comm (B-T i)] at e
  rw [rankOf,← Nat.lt_succ_iff,Nat.div_lt_iff_lt_mul (by omega),Nat.succ_eq_add_one,← e]
  omega

/--
id: F2913
from: [I0427, F2905, F2906, F2910, F2911, F2912]
keywords: [minimum raw table, exact tie, padded bytes, heterogeneous units]

The smallest alphabet tying a nonempty endpoint body is given by
the unshifted peaks and a per-type largest-class cutoff. -/
theorem tie (s : Finset I) (D T : I → ℕ) (p : ℕ) (pos : 8 ≤ p)
    (valid : ∀ i ∈ s, T i < B) (wider : B ≤ C)
    (pop : 0 < (marks s D C).card) :
    let k := (marks s D C).card
    let m := body s D T p C
    let j := 2^((8*m)/k-p)
    body s D T p B = m ↔ (∀ i ∈ s, D i < C → D i < B) ∧
      (∀ i ∈ s, T i + (D i-T i)/(j+1) + 1 ≤ B) := by
  let k := (marks s D C).card
  let m := body s D T p C
  let j := 2^((8*m)/k-p)
  have room : p ≤ (8*m)/k := by
    rw [Nat.le_div_iff_mul_le pop,mul_comm p]
    have h := Nat.mul_le_mul_left k (Nat.le_add_right p (Nat.clog 2 (largest s D T C)))
    unfold m body bytes
    change k*p ≤ 8*((k*(p+Nat.clog 2 (largest s D T C))+7)/8)
    omega
  have cond (eq : marks s D B = marks s D C) :
      body s D T p B ≤ m ↔ ∀ i ∈ s, T i + (D i-T i)/(j+1) + 1 ≤ B := by
    rw [body,eq,allowance pop room,inverse _ _ _ j valid]
  constructor
  · intro h
    have eq := sameMarks s D T pos valid wider h.le
    refine ⟨?_,(cond eq).mp h.le⟩
    intro i hi lt
    by_contra! ge
    have e : i ∈ marks s D B := mem_filter.mpr ⟨hi,ge⟩
    exact (not_le.mpr lt) (mem_filter.mp (eq ▸ e : i ∈ marks s D C)).2
  · rintro ⟨low,rank⟩
    have eq : marks s D B = marks s D C := by
      apply Subset.antisymm _ (shrink s D T valid wider).1
      intro i hi
      obtain ⟨mem,le⟩ := mem_filter.mp hi
      exact mem_filter.mpr ⟨mem,le_of_not_gt fun lt => (not_le.mpr (low i mem lt)) le⟩
    exact le_antisymm ((cond eq).mpr rank) (antitoneBody s D T p valid wider)

end Akita.BucketEnd
