import Akita.AlignedRuns
import Akita.SpectrumSize

/-! I0374. Public description of a joint frequency spectrum.
The only assumption about the enumeration is a bound on the
rank as a function of the vector's total multiplicity. -/
namespace Akita.VectorSpectrum
open Finset SpectrumSize

def budget (b r : ℕ) := (2*b)^r+b^r

/--
id: F2576
from: [I0374, F2545, F2546, E02705, E02706, E02707]
keywords: [vector partitions, rank, frequency vector, mass threshold, dyadic quotient]

Distinct positive indices with this power bound pay either for
a small rank or for enough local mass to limit their number.
-/
theorem band (s : Finset ℕ) (cost f : ℕ → ℕ) (b r h q : ℕ)
    (pos : 0<b) (cap : ∑ i ∈ s, cost i ≤ b^(r+1))
    (lev : q*(r+1) ≤ h) (inj : Set.InjOn f s)
    (span : ∀ i ∈ s, 0<f i ∧ f i*2^h ≤ (2*cost i)^r) :
    s.card*2^q ≤ budget b r := by
  let small := fun i => cost i < b*2^q
  have lo : (s.filter small).card ≤ (2*b)^r/2^q := by
    have t : (s.filter small).card ≤ (Icc 1 ((2*b)^r/2^q)).card := by
      refine card_le_card_of_injOn f ?_ (inj.mono (filter_subset _ _))
      intro i hi
      obtain ⟨mem,w⟩ := mem_filter.mp hi
      obtain ⟨p,v⟩ := span i mem
      refine mem_Icc.mpr ⟨p,(Nat.le_div_iff_mul_le (by positivity)).mpr ?_⟩
      apply Nat.le_of_mul_le_mul_right _ (by positivity : 0<(2^q)^r)
      calc
        _ = f i*2^(q*(r+1)) := by rw [pow_mul,pow_succ]; ring
        _ ≤ f i*2^h := Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) lev)
        _ ≤ _ := v
        _ ≤ (2*(b*2^q))^r := Nat.pow_le_pow_left (Nat.mul_le_mul_left _ (le_of_lt w)) _
        _ = _ := by rw [← mul_assoc,mul_pow]
    simpa [Nat.card_Icc] using t
  have hi : (s.filter fun i => ¬small i).card*2^q ≤ b^r := by
    apply Nat.le_of_mul_le_mul_right _ pos
    rw [← pow_succ]
    calc
      _ = ∑ _i ∈ s.filter (fun i => ¬small i), b*2^q := by
        rw [sum_const,smul_eq_mul]; ring
      _ ≤ ∑ i ∈ s.filter (fun i => ¬small i), cost i :=
        sum_le_sum fun i hi => le_of_not_gt (mem_filter.mp hi).2
      _ ≤ _ := (sum_le_sum_of_subset_of_nonneg (filter_subset _ _)
        (fun _ _ _ => Nat.zero_le _)).trans cap
  rw [← card_filter_add_card_filter_not small (s:=s),add_mul]
  exact Nat.add_le_add ((Nat.le_div_iff_mul_le (by positivity)).mp lo) hi

/--
id: F2577
from: [I0374, F2547, F2576, E02707]
keywords: [rank gap, interleaved frequency, quotient spacing, vector spectrum]

Only the preceding gaps of the positive occupied ranks need be encoded.
At a large gap, divide the rank by the bit scale.
-/
theorem gapCount (s : Finset ℕ) (w m g : ℕ → ℕ) (b r h q : ℕ)
    (pos : 0<b) (cap : ∑ i ∈ s, w i*m i ≤ b^(r+1))
    (lev : q*(r+1) ≤ h) (rank : ∀ i ∈ s, i ≤ (2*w i)^r)
    (live : ∀ i ∈ s, 0<m i) (lim : ∀ i ∈ s, g i ≤ i)
    (space : ∀ i ∈ s, ∀ j ∈ s, i < j → i+g j ≤ j) :
    (high s g h).card*2^q ≤ budget b r := by
  have sub : high s g h ⊆ s := filter_subset _ _
  refine band _ (fun i => w i*m i) (fun i => i/2^h) b r h q pos
    ((sum_le_sum_of_subset_of_nonneg sub (fun _ _ _ => Nat.zero_le _)).trans cap) lev ?_ ?_
  · have inc (i j : ℕ) (hi : i ∈ high s g h) (hj : j ∈ high s g h) (lt : i<j) :
        i/2^h < j/2^h := by
      apply (Nat.le_div_iff_mul_le (by positivity)).mpr
      rw [Nat.succ_mul]
      exact (Nat.add_le_add (Nat.div_mul_le_self ..) (mem_filter.mp hj).2).trans
        (space i (sub hi) j (sub hj) lt)
    intro i hi j hj e
    rcases lt_trichotomy i j with a|a|a
    · exact False.elim ((inc i j hi hj a).ne e)
    · exact a
    · exact False.elim ((inc j i hj hi a).ne e.symm)
  · intro i hi
    constructor
    · exact Nat.div_pos ((mem_filter.mp hi).2.trans (lim i (sub hi))) (by positivity)
    · exact (Nat.div_mul_le_self ..).trans ((rank i (sub hi)).trans
        (Nat.pow_le_pow_left (Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_right _ (live i (sub hi)))) _))

/--
id: F2578
from: [I0374, F2546, F2576, E02707]
keywords: [class length, vector partition, joint frequencies, power bound]

The unshifted rank fits the same bound for all large class sizes.
-/
theorem lengthCount (s : Finset ℕ) (w m : ℕ → ℕ) (b r h q : ℕ)
    (pos : 0<b) (ar : 0<r) (cap : ∑ i ∈ s, w i*m i ≤ b^(r+1))
    (lev : q*(r+1) ≤ h) (rank : ∀ i ∈ s, 0 < i ∧ i ≤ (2*w i)^r) :
    (high s m h).card*2^q ≤ budget b r := by
  have sub : high s m h ⊆ s := filter_subset _ _
  refine band _ (fun i => w i*m i) id b r h q pos
    ((sum_le_sum_of_subset_of_nonneg sub (fun _ _ _ => Nat.zero_le _)).trans cap) lev
    (Function.injective_id.injOn) ?_
  intro i hi
  obtain ⟨p,v⟩ := rank i (sub hi)
  refine ⟨p,?_⟩
  rw [← Nat.mul_assoc, mul_pow]
  exact Nat.mul_le_mul v ((mem_filter.mp hi).2.trans (Nat.le_self_pow ar.ne' _))

/--
id: F2579
from: [I0374, F2548, F2563, E02707]
keywords: [geometric series, bit count, vector multiplicity, threshold count]

Charge r+1 consecutive bit levels to a single integer halving.
-/
theorem series (c : ℕ → ℕ) (r Z d : ℕ)
    (cap : ∀ h q, q*(r+1) ≤ h → c h*2^q ≤ Z) :
    ∑ i ∈ range d, c i ≤ (r+1)*(2*Z) := by
  have t (n : ℕ) : (∑ i ∈ range (n*(r+1)), c i) ≤
      (r+1)*∑ q ∈ range n, Z/2^q := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Nat.succ_mul,sum_range_add,sum_range_succ (fun q => Z/2^q) n,mul_add (r+1)]
      refine Nat.add_le_add ih ?_
      have h := sum_le_card_nsmul (range (r+1)) (fun i => c (n*(r+1)+i)) (Z/2^n)
        fun i _ => (Nat.le_div_iff_mul_le (by positivity)).mpr (cap _ _ (Nat.le_add_right ..))
      simpa [smul_eq_mul] using h
  have sub : range d ⊆ range (d*(r+1)) :=
    range_mono (Nat.le_mul_of_pos_right _ (Nat.succ_pos _))
  exact ((sum_le_sum_of_subset_of_nonneg sub (fun _ _ _ => Nat.zero_le _)).trans (t d)).trans
    (Nat.mul_le_mul_left _ (AlignedRuns.halves Z d))

/--
id: F2580
from: [I0374, F2549, F2550, F2577, F2578, F2579, E02706, E02707]
keywords: [vector spectrum, gamma code, public shape, metadata, affine images]

For b^(r+1) at least the total mass, a pair of gamma codes per
positive vector rank costs at most a constant depending on r times b^r.
-/
theorem bitsBound (s : Finset ℕ) (w m g : ℕ → ℕ) (b r : ℕ)
    (pos : 0<b) (ar : 0<r) (cap : ∑ i ∈ s, w i*m i ≤ b^(r+1))
    (rank : ∀ i ∈ s, 0 < i ∧ i ≤ (2*w i)^r) (live : ∀ i ∈ s, 0<m i)
    (lim : ∀ i ∈ s, 0<g i ∧ g i ≤ i)
    (space : ∀ i ∈ s, ∀ j ∈ s, i < j → i+g j ≤ j) :
    (∑ i ∈ s, (2*(g i).log2+1+(2*(m i).log2+1))) ≤ 8*(r+1)*budget b r := by
  have gb : (∑ i ∈ s, ((g i).log2 + 1)) ≤ (r+1)*(2*budget b r) := by
    rw [bits s g (∑ i ∈ s, g i) fun i hi =>
      ⟨(lim i hi).1,single_le_sum (f:=g) (fun _ _ => Nat.zero_le _) hi⟩]
    apply series
    exact fun h q hv => gapCount s w m g b r h q pos cap hv
      (fun i hi => (rank i hi).2) live (fun i hi => (lim i hi).2) space
  have mb : (∑ i ∈ s, ((m i).log2 + 1)) ≤ (r+1)*(2*budget b r) := by
    rw [bits s m (∑ i ∈ s, m i) fun i hi =>
      ⟨live i hi,single_le_sum (f:=m) (fun _ _ => Nat.zero_le _) hi⟩]
    apply series
    exact fun h q hv => lengthCount s w m b r h q pos ar cap hv rank
  calc
    _ ≤ ∑ i ∈ s, (2*((g i).log2+1)+2*((m i).log2+1)) := by
      exact sum_le_sum fun i _ => by omega
    _ = 2*(∑ i ∈ s, ((g i).log2+1))+2*(∑ i ∈ s, ((m i).log2+1)) := by
      rw [sum_add_distrib,← mul_sum,← mul_sum]
    _ ≤ 2*((r+1)*(2*budget b r))+2*((r+1)*(2*budget b r)) :=
      Nat.add_le_add (Nat.mul_le_mul_left _ gb) (Nat.mul_le_mul_left _ mb)
    _ = _ := by ring

end Akita.VectorSpectrum
