import Akita.FrequencyClasses

/-! I0369. A bound on both the public data and the number
of occupied states of an exponent tree for a lookup. -/
namespace Akita.SpectrumSize
open Finset

def mass (s : Finset ℕ) (m : ℕ → ℕ) := ∑ j ∈ s, j*m j
def layer (s : Finset ℕ) (h : ℕ) := (s.image fun j => j/2^h).erase 0
def high (s : Finset ℕ) (a : ℕ → ℕ) (h : ℕ) := s.filter fun j => 2^h ≤ a j

/--
id: F2545
from: [I0369, F2537, E02688]
keywords: [exponent trie, distinct quotients, cardinality, frequency classes]

A quotient costs at least its value times the dyadic unit at
this level. Multiple equal quotients cost at least as much.
-/
theorem quotients (s : Finset ℕ) (m : ℕ → ℕ) (live : ∀ j ∈ s, 0<m j) (h : ℕ) :
    (layer s h).card^2 * 2^h ≤ 2*mass s m := by
  let f := fun j : ℕ => j/2^h
  have into : ∀ j ∈ s, f j ∈ s.image f := fun j hj => mem_image_of_mem _ hj
  have cap : (∑ q ∈ s.image f, q*2^h) ≤ mass s m := by
    unfold mass
    rw [← sum_fiberwise_of_maps_to into]
    apply sum_le_sum
    intro q hq
    obtain ⟨j,hj,rfl⟩ := mem_image.mp hq
    have e : j ∈ s.filter (fun i => f i=f j) := mem_filter.mpr ⟨hj,rfl⟩
    exact (Nat.div_mul_le_self _ _).trans ((Nat.le_mul_of_pos_right j (live j hj)).trans
      (single_le_sum (f := fun i => i*m i) (fun _ _ => Nat.zero_le _) e))
  have v : (∑ q ∈ layer s h, q)*2^h ≤ mass s m := by
    rw [sum_mul]
    exact (sum_le_sum_of_subset_of_nonneg (erase_subset 0 (s.image f))
      (fun _ _ _ => Nat.zero_le _)).trans cap
  have c := FrequencyClasses.triangle (layer s h) fun j hj => Nat.pos_of_ne_zero (mem_erase.mp hj).1
  have e : (layer s h).card^2 ≤ 2*∑ q ∈ layer s h, q := by
    rw [sq]
    exact (Nat.mul_le_mul_left _ (Nat.le_succ _)).trans c
  apply (Nat.mul_le_mul_right (2^h) e).trans
  rw [Nat.mul_assoc]
  exact Nat.mul_le_mul_left _ v

/--
id: F2546
from: [I0369, F2537, E02690]
keywords: [bucket lengths, distribution, threshold count, frequency classes]

Many large lengths force a large total mass even on the
smallest possible positive class labels.
-/
theorem lengths (s : Finset ℕ) (m : ℕ → ℕ) (pos : ∀ j ∈ s, 0<j) (h : ℕ) :
    (high s m h).card^2 * 2^h ≤ 2*mass s m := by
  have sub : high s m h ⊆ s := filter_subset _ _
  have c := FrequencyClasses.triangle (high s m h) fun j hj => pos _ (sub hj)
  have e : (high s m h).card^2 ≤ 2*∑ q ∈ high s m h, q := by
    rw [sq]
    exact (Nat.mul_le_mul_left _ (Nat.le_succ _)).trans c
  apply (Nat.mul_le_mul_right (2^h) e).trans
  rw [Nat.mul_assoc,sum_mul]
  apply Nat.mul_le_mul_left
  exact (sum_le_sum fun i hi => Nat.mul_le_mul_left i (mem_filter.mp hi).2).trans
    (sum_le_sum_of_subset_of_nonneg sub (fun _ _ _ => Nat.zero_le _))

/--
id: F2547
from: [I0369, F2545, E02691]
keywords: [preceding gap, quotient, distinct counts, Elias gamma code]

Two labels preceded by a large enough gap cannot share a
dyadic quotient. The same quotient tree pays for the gaps.
-/
theorem gaps (s : Finset ℕ) (g : ℕ → ℕ) (cap : ∀ j ∈ s, g j ≤ j)
    (space : ∀ i ∈ s, ∀ j ∈ s, i < j → i+g j ≤ j) (h : ℕ) :
    (high s g h).card ≤ (layer s h).card := by
  apply card_le_card_of_injOn (fun j => j/2^h)
  · intro j hj
    obtain ⟨e,w⟩ := mem_filter.mp hj
    apply mem_erase.mpr
    refine ⟨Nat.ne_of_gt ?_,mem_image_of_mem _ e⟩
    exact (Nat.le_div_iff_mul_le (by positivity)).mpr (by rw [Nat.succ_mul,Nat.zero_mul,zero_add]; exact w.trans (cap j e))
  · have inc (i j : ℕ) (hi : i ∈ high s g h) (hj : j ∈ high s g h) (lt : i < j) :
        i/2^h < j/2^h := by
      obtain ⟨e,w⟩ := mem_filter.mp hj
      have u := space i (mem_filter.mp hi).1 j e lt
      apply (Nat.le_div_iff_mul_le (by positivity)).mpr
      rw [Nat.succ_mul]
      exact (Nat.add_le_add (Nat.div_mul_le_self ..) w).trans u
    intro i hi j hj eq
    rcases lt_trichotomy i j with hlt|e|hgt
    · exact False.elim ((inc i j hi hj hlt).ne eq)
    · exact e
    · exact False.elim ((inc j i hj hi hgt).ne eq.symm)

/--
id: F2548
from: [I0369, F2545, F2546, E02691]
keywords: [dyadic sum, integer square root, geometric bound, occupied exponent states]

Pair adjacent levels and telescope an integer potential.
The bound is independent of the last visited level.
-/
theorem series (c : ℕ → ℕ) (N : ℕ) (cap : ∀ h, c h ^ 2 * 2^h ≤ 2*N) (d : ℕ) :
    ∑ h ∈ range d, c h ≤ 4 * Nat.sqrt (2*N) := by
  let L := Nat.sqrt (2*N)
  have entry (i h : ℕ) (le : 2*i ≤ h) : c h ≤ L/2^i := by
    apply (Nat.le_div_iff_mul_le (by positivity)).mpr
    apply Nat.le_sqrt.mpr
    rw [← sq,mul_pow,← pow_mul, Nat.mul_comm i 2]
    exact (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) le)).trans (cap h)
  have both (m : ℕ) : (∑ h ∈ range (2*m), c h) + 4 * (L/2^m) ≤ 4*L := by
    induction m with
    | zero => simp
    | succ m ih =>
      rw [Nat.mul_succ,show 2*m+2=2*m+1+1 by omega,sum_range_succ,sum_range_succ,
        pow_succ,← Nat.div_div_eq_div_mul]
      have := entry m (2*m) le_rfl
      have := entry m (2*m+1) (by omega)
      omega
  have s : range d ⊆ range (2*d) := range_mono (by omega)
  exact (sum_le_sum_of_subset_of_nonneg s (fun _ _ _ => Nat.zero_le _) (f := c)).trans
    ((Nat.le_add_right ..).trans (both d))

/--
id: F2549
from: [I0369, F2548, E02690]
keywords: [bit length, threshold count, gamma encoding, integer lengths]

An exact double count of the payload bits of positive integers.
-/
theorem bits (s : Finset ℕ) (a : ℕ → ℕ) (H : ℕ)
    (size : ∀ i ∈ s, 0 < a i ∧ a i ≤ H) :
    (∑ i ∈ s, ((a i).log2+1)) = ∑ h ∈ range H, (high s a h).card := by
  simp only [high,card_filter]
  rw [sum_comm]
  apply sum_congr rfl
  intro i hi
  obtain ⟨pos,ult⟩ := size i hi
  have e : (range H).filter (fun h => 2^h ≤ a i) = range ((a i).log2+1) := by
    ext h
    rw [mem_filter,mem_range,mem_range, Nat.lt_succ_iff, Nat.le_log2 pos.ne']
    exact ⟨And.right,fun w => ⟨(Nat.lt_two_pow_self.trans_le (w.trans ult)),w⟩⟩
  rw [← card_filter,e,card_range]

/--
id: F2550
from: [I0369, F2545, F2546, F2547, F2548, F2549, E02690, E02691]
keywords: [frequency distribution, Elias gamma code, metadata bound, public lengths]

Two gamma codes per positive class cover the preceding gap
and its length. The zero class follows from the table size.
-/
theorem metadata (s : Finset ℕ) (g m : ℕ → ℕ) (pos : ∀ i ∈ s, 0 < i)
    (live : ∀ i ∈ s, 0 < m i) (cap : ∀ i ∈ s, 0 < g i ∧ g i ≤ i)
    (space : ∀ i ∈ s, ∀ j ∈ s, i < j → i+g j ≤ j) :
    (∑ i ∈ s, (2*(g i).log2+1+(2*(m i).log2+1))) ≤ 16*Nat.sqrt (2*mass s m) := by
  have big (i : ℕ) (hi : i ∈ s) : i*m i ≤ mass s m :=
    single_le_sum (f := fun j => j*m j) (fun _ _ => Nat.zero_le _) hi
  have gsum : (∑ i ∈ s, ((g i).log2 + 1)) ≤ 4*Nat.sqrt (2*mass s m) := by
    rw [bits s g (mass s m) (by
      intro i hi
      exact ⟨(cap i hi).1, (cap i hi).2.trans
        ((Nat.le_mul_of_pos_right i (live i hi)).trans (big i hi))⟩)]
    apply series
    intro h
    exact (Nat.mul_le_mul_right _ (Nat.pow_le_pow_left
      (gaps s g (fun i hi => (cap i hi).2) space h) 2)).trans (quotients s m live h)
  have msum : (∑ i ∈ s, ((m i).log2 + 1)) ≤ 4*Nat.sqrt (2*mass s m) := by
    rw [bits s m (mass s m) (by
      intro i hi
      exact ⟨live i hi, (Nat.le_mul_of_pos_left _ (pos i hi)).trans (big i hi)⟩)]
    exact series _ _ (lengths s m pos) _
  apply le_trans (b := 2*(∑ i ∈ s, ((g i).log2+1))+2*(∑ i ∈ s, ((m i).log2+1)))
  · rw [mul_sum,mul_sum,← sum_add_distrib]
    exact sum_le_sum fun i _ => by omega
  omega

end Akita.SpectrumSize
