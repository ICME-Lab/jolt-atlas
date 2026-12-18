import Akita.DirectTrial

/-! I0717. From an integral combination of a small number of
permuted queries to a finite support count. -/
namespace Akita.LocalExtraction
open Finset ShortRectangle Suffix
variable {A T U : Type*} {p : ℕ}

/--
id: F5395
from: [I0491, I0516, I0717, F3335, F3472, E05141, E05142, E05143]
keywords: [signed combination, local decoding, integral representative, query cost]

An exact signed combination of short readings recovers a
representative with the sum of their absolute budgets.
-/
theorem combine (s : Finset T) (z : T → ZMod p) (w : T → ℤ)
    (x : ZMod p) (K : ℤ) (e : ℤ) (unit : |e|=1)
    (signs : ∀ i ∈ s, |w i|=1) (short : ∀ i ∈ s, near K (z i))
    (eq : (∑ i ∈ s, (w i : ZMod p)*z i)=(e : ZMod p)*x) :
    near (s.card*K) x := by
  classical
  choose! y b t using short
  have u : e*e=1 := by rw [← sq,← sq_abs,unit,one_pow]
  refine ⟨e*(∑ i ∈ s, w i*y i),?_,?_⟩
  · rw [abs_mul,unit,one_mul]
    apply (abs_sum_le_sum_abs _ _).trans
    have le (i : T) (hi : i ∈ s) : |w i*y i|≤K := by
      rw [abs_mul,signs i hi,one_mul]
      exact b i hi
    simpa only [sum_const,nsmul_eq_mul] using sum_le_sum le
  · have a : ((∑ i ∈ s, w i*y i : ℤ) : ZMod p)=(e : ZMod p)*x := by
      rw [Int.cast_sum,← eq]
      exact sum_congr rfl fun i hi => by rw [Int.cast_mul,t i hi]
    rw [Int.cast_mul,a,← mul_assoc,← Int.cast_mul,u,Int.cast_one,one_mul]

/--
id: F5396
from: [I0377, I0717, F2588, E05142, E05143]
keywords: [permutation cover, double counting, smooth queries, failed supports]

Every seed has a failed query among m permutations. Averaging
over the seed bounds the fraction of successful seeds by (m−1)/m.
-/
theorem permutations [Fintype A] (s : Finset T) (g : T → Equiv.Perm A)
    (b : Finset A) (miss : ∀ a, ∃ i ∈ s, g i a ∉ b) :
    bound s.card (s.card-1) b := by
  classical
  let f (a : A) := s.filter fun i => g i a ∈ b
  have le (a : A) : (f a).card≤s.card-1 := by
    obtain ⟨i,h,t⟩ := miss a
    have lt := card_lt_card (show f a ⊂ s from
      ⟨filter_subset _ _,fun bad => t (mem_filter.mp (bad h)).2⟩)
    omega
  have same (i : T) : (∑ a, if g i a ∈ b then 1 else 0)=b.card := by
    rw [Equiv.sum_comp (g i) (fun a => if a ∈ b then (1:ℕ) else 0),← sum_filter]
    simp
  have h := sum_le_sum (s:=univ) fun a _ => le a
  unfold f at h
  simp only [card_filter] at h
  rw [sum_comm] at h
  simp only [same,sum_const,smul_eq_mul,card_univ] at h
  unfold bound
  rwa [mul_comm b.card,mul_comm (s.card-1)]

/--
id: F5397
from: [I0491, I0717, F5395, F5396, E05142, E05143]
keywords: [support extraction, signed target, shortness test, exact permutations]

For one wrong coordinate, every accepting set of supports obeys
the permutation bound. The target sign may depend on the seed.
-/
theorem recover [Fintype A] (s : Finset T) (g : T → Equiv.Perm A)
    (z : A → ZMod p) (w : T → ℤ) (x : ZMod p) (K : ℤ)
    (signs : ∀ i ∈ s, |w i|=1)
    (eq : ∀ a, ∃ e : ℤ, |e|=1 ∧ (∑ i ∈ s, (w i : ZMod p)*z (g i a))=(e : ZMod p)*x)
    (bad : ¬near (s.card*K) x) (b : Finset A) (ok : ∀ a ∈ b, near K (z a)) :
    bound s.card (s.card-1) b := by
  classical
  apply permutations s g
  intro a
  obtain ⟨e,t,h⟩ := eq a
  by_contra! good
  exact bad (combine s (fun i => z (g i a)) w x K e t signs
    (fun i hi => ok _ (good i hi)) h)

/--
id: F5398
from: [I0491, I0717, F3337, F5397, E05126, E05142]
keywords: [independent slots, adaptive answers, product bound, arbitrary supports]

The individual slot conditions need only be necessary. The
responses themselves may depend on all the supports together.
-/
theorem amplify [Fintype A] [Fintype U] [DecidableEq U] (b : U → Finset A)
    (q d : ℕ) (each : ∀ u, bound q d (b u)) (s : Finset (U → A))
    (ok : ∀ f ∈ s, ∀ u, f u ∈ b u) :
    bound (q^Fintype.card U) (d^Fintype.card U) s := by
  have sub := card_le_card (show s ⊆ Fintype.piFinset b from
    fun f h => Fintype.mem_piFinset.mpr (ok f h))
  rw [Fintype.card_piFinset] at sub
  unfold bound
  refine (Nat.mul_le_mul_right _ sub).trans ?_
  have le := prod_le_prod' (s:=univ) fun u _ => each u
  unfold bound at le
  simp only [prod_mul_distrib,prod_const,card_univ] at le
  rwa [Fintype.card_fun]

end Akita.LocalExtraction
