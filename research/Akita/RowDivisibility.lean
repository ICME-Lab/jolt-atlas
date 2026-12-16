import Akita.ColumnLookup
import Akita.SignedGate

/-! I0460. Lift just one row by subtracting two bounded responses
to binary polynomial filters. The other denominators disappear. -/
namespace Akita.RowDivisibility
open Finset Polynomial
noncomputable section
variable {I J : Type*} {b p q : ℕ}

abbrev Bits (b : ℕ) := Fin b → Bool
def bit (x : Bool) : ℤ := if x then 1 else 0
def word (x : Bits b) : ℤ[X] := ∑ i, monomial i.val (bit (x i))
def red (p : ℕ) := Polynomial.mapRingHom (Int.castRingHom (ZMod p))

/--
id: F3150
from: [I0460, I0087, F0225, E00925, E03261, E03267]
keywords: [row denominator, primitive vector, common divisor, prime witness]

A bad integer row has a reduced denominator with a prime divisor
which leaves at least one numerator nonzero. No factoring by the
participants is needed. -/
theorem primitive (t : ℕ) (a : J → ℤ) (ht : 0<t)
    (bad : ∃ j, ¬ (t:ℤ) ∣ a j) :
    ∃ (q r c : ℕ) (v : J → ℤ), Nat.Prime q ∧ q ∣ r ∧ 0<r ∧ 0<c ∧ t=c*r ∧
      (∀ j, a j=(c:ℤ)*v j) ∧ ∃ j, ¬ (q:ℤ) ∣ v j := by
  induction t using Nat.strong_induction_on generalizing a with
  | h t ih =>
    have ne : t ≠ 1 := by
      intro e
      subst t
      simp at bad
    obtain ⟨q,hq,div⟩ := Nat.exists_prime_and_dvd ne
    by_cases split : ∃ j, ¬(q:ℤ) ∣ a j
    · exact ⟨q,t,1,a,hq,div,ht,by decide,by simp,by simp,split⟩
    push Not at split
    choose w hw using split
    obtain ⟨r,hr⟩ := div
    have pos : 0<r := by
      by_contra! h
      rw [show r=0 by omega,mul_zero] at hr
      omega
    have less : r<t := by nlinarith [hq.one_lt]
    have nw : ∃ j, ¬(r:ℤ) ∣ w j := by
      obtain ⟨j,hj⟩ := bad
      refine ⟨j,fun h => hj ?_⟩
      rw [hw,hr,Nat.cast_mul]
      exact mul_dvd_mul_left _ h
    obtain ⟨l,s,c,v,hl,dv,ps,pc,eq,we,bd⟩ := ih r less w pos nw
    refine ⟨l,s,q*c,v,hl,dv,ps,Nat.mul_pos hq.pos pc,?_,?_,bd⟩
    · rw [hr,eq,mul_assoc]
    · intro j
      rw [hw,we,Nat.cast_mul,mul_assoc]

/--
id: F3151
from: [I0460, F3150, E03267]
keywords: [reduced row, proof field, numerator, quotient cancellation]

A common divisor of the integer representation can be removed
from the field identity without any division by zero. -/
theorem cancel [Fact p.Prime] (r c : ℕ) (v : ℤ) (u : ZMod p)
    (nz : (c:ZMod p)*r ≠ 0) (e : (c:ZMod p)*r*u=c*(v:ZMod p)) :
    (r:ZMod p)*u=v := by
  apply mul_left_cancel₀ (left_ne_zero_of_mul nz)
  rwa [← mul_assoc]

/--
id: F3152
from: [I0460, F1802, E00925, E03267]
keywords: [binary filter, exact coefficient, polynomial encoding]

Each of the b input bits has its own coefficient. -/
theorem index (x : Bits b) (i : Fin b) : (word x).coeff i.val = bit (x i) := by
  unfold word
  rw [finset_sum_coeff,sum_eq_single_of_mem i (mem_univ _),coeff_monomial_same]
  intro j _ ne
  exact coeff_monomial_of_ne _ (by omega)

/--
id: F3153
from: [I0460, F3152, E00925, E03267]
keywords: [binary polynomial, modular injection, prime factor, binary challenge]

Binary filter encoding is injective modulo every prime. -/
theorem distinct [Fact q.Prime] (u v : Bits b)
    (h : red q (word u) = red q (word v)) : u=v := by
  funext i
  change Polynomial.map _ (word u) = Polynomial.map _ (word v) at h
  have e := congrArg (fun p : (ZMod q)[X] => p.coeff i.val) h
  simp only [coeff_map,index,Int.coe_castRingHom] at e
  cases a : u i <;> cases d : v i <;> simp [a,d,bit] at e ⊢

private theorem shortWord (x : Bits b) (k : ℕ) : |(word x).coeff k| ≤ 1 := by
  by_cases h : k<b
  · rw [show k=(⟨k,h⟩:Fin b).val from rfl,index]
    unfold bit
    split <;> norm_num
  have z : (word x).coeff k = 0 := by
    unfold word
    rw [finset_sum_coeff]
    exact sum_eq_zero fun i _ => coeff_monomial_of_ne _ (by omega)
  simp [z]

/--
id: F3154
from: [I0460, F3152, F1802, E03267, E03269]
keywords: [convolution, binary polynomial difference, integer coefficient bound]

Subtracting two binary filters costs no extra factor of two
in the coefficient bound of their products with a fixed word. -/
theorem conv (u v g : Bits b) (k : ℕ) :
    |((word u-word v)*word g).coeff k| ≤ (b:ℤ) := by
  have e : word u-word v = ∑ i, monomial i.val (bit (u i)-bit (v i)) := by
    simp only [word,map_sub,sum_sub_distrib]
  rw [e,sum_mul,finset_sum_coeff]
  apply (abs_sum_le_sum_abs _ _).trans
  calc
    _ ≤ ∑ _i : Fin b, (1:ℤ) := by
      apply sum_le_sum
      intro i _
      rw [← C_mul_X_pow_eq_monomial,mul_assoc,coeff_C_mul,coeff_X_pow_mul']
      have d : |bit (u i)-bit (v i)| ≤ 1 := by
        unfold bit
        split <;> split <;> norm_num
      split
      · rw [abs_mul]
        simpa only [one_mul] using mul_le_mul d (shortWord g (k-i.val)) (abs_nonneg _) zero_le_one
      · simp
    _ = _ := by simp

variable [Fintype J]

def polyRow (v : J → ℤ) (g : J → Bits b) := ∑ j, C (v j)*word (g j)

def mass (v : J → ℤ) := ∑ j, |v j|

/--
id: F3155
from: [I0460, F3154, E03267, E03269]
keywords: [row difference, integer convolution, one-norm bound, signed coefficients]

The difference costs at most b times the reduced row mass. -/
theorem rowBound (v : J → ℤ) (g : J → Bits b) (u w : Bits b) (k : ℕ) :
    |((word u-word w)*polyRow v g).coeff k| ≤ (b:ℤ)*mass v := by
  unfold polyRow mass
  rw [mul_sum,finset_sum_coeff,mul_sum]
  apply (abs_sum_le_sum_abs _ _).trans
  apply sum_le_sum
  intro j _
  rw [mul_left_comm,coeff_C_mul,abs_mul,mul_comm (b:ℤ)]
  exact mul_le_mul_of_nonneg_left (conv u w (g j) k) (abs_nonneg _)

/--
id: F3156
from: [I0460, F3153, F3155, E03267]
keywords: [zero filter, column isolation, bad entry, polynomial ring]

Given all the other column filters, at most one word can kill
a fixed nonzero row modulo the selected prime. -/
theorem column [Fact q.Prime] (v : J → ℤ) (g h : J → Bits b) (j : J)
    (bad : ¬(q:ℤ) ∣ v j) (rest : ∀ i, i ≠ j → g i=h i)
    (a : red q (polyRow v g)=0) (d : red q (polyRow v h)=0) : g=h := by
  have sub : polyRow v g-polyRow v h = C (v j)*(word (g j)-word (h j)) := by
    unfold polyRow
    rw [←sum_sub_distrib,sum_eq_single_of_mem j (mem_univ _),mul_sub]
    intro i _ ne
    rw [rest i ne,sub_self]
  have e := congrArg (red q) sub
  rw [map_sub,a,d,sub_self,map_mul,map_sub] at e
  have nz : red q (C (v j)) ≠ 0 := by
    change Polynomial.map _ (C (v j)) ≠ 0
    rw [Polynomial.map_C]
    exact C_ne_zero.mpr (mt (ZMod.intCast_zmod_eq_zero_iff_dvd _ _).mp bad)
  have t := distinct (q:=q) _ _ (sub_eq_zero.mp (eq_zero_of_ne_zero_of_mul_left_eq_zero nz e.symm))
  funext i
  by_cases hi : i=j
  · exact hi ▸ t
  · exact rest i hi

/--
id: F3157
from: [I0460, F0058, F0333, F3155, E03267, E03269]
keywords: [difference lift, bounded coefficient list, variable divisor, signed interval]

Two short lists lift against a single reduced row modulus. -/
theorem lift (r : ℕ) (v : J → ℤ) (g : J → Bits b) (u w : Bits b) (K : ℤ) (a d : ℤ[X])
    (ha : ∀ k, |a.coeff k| ≤ K) (hd : ∀ k, |d.coeff k| ≤ K)
    (small : 2*K*r + (b:ℤ)*mass v < p)
    (e : red p (C (r:ℤ)*(a-d)) = red p ((word u-word w)*polyRow v g)) :
    C (r:ℤ)*(a-d) = (word u-word w)*polyRow v g := by
  apply Polynomial.ext
  intro k
  have z := congrArg (fun m : (ZMod p)[X] => m.coeff k) e
  change (Polynomial.map _ _).coeff k = (Polynomial.map _ _).coeff k at z
  rw [coeff_map,coeff_map] at z
  have m := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ p).mp z
  have a0 := ha k
  have d0 := hd k
  have t := rowBound v g u w k
  have bound : |(C (r:ℤ)*(a-d)).coeff k| ≤ 2*K*r := by
    rw [coeff_C_mul,coeff_sub,abs_mul,abs_of_nonneg (Nat.cast_nonneg _),mul_comm]
    apply mul_le_mul_of_nonneg_right _ (Nat.cast_nonneg _)
    rw [abs_le] at a0 d0 ⊢
    omega
  rw [abs_le] at t bound
  have y := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs m (by omega)
  omega

/--
id: F3158
from: [I0460, F3150, F3153, F3157, E00925, E03267]
keywords: [row isolation, binary filter, no zero divisors, conditional soundness]

Outside the bad column event, two passing row words must agree.
Only the prime factor of this one reduced denominator matters. -/
theorem unique [Fact q.Prime] (r : ℕ) (v : J → ℤ) (g : J → Bits b) (u w : Bits b)
    (K : ℤ) (a d : ℤ[X]) (div : q ∣ r) (nz : red q (polyRow v g) ≠ 0)
    (ha : ∀ k, |a.coeff k| ≤ K) (hd : ∀ k, |d.coeff k| ≤ K)
    (small : 2*K*r + (b:ℤ)*mass v < p)
    (e : red p (C (r:ℤ)*(a-d)) = red p ((word u-word w)*polyRow v g)) :
    u=w := by
  have z := congrArg (red q) (lift r v g u w K a d ha hd small e)
  have vanish : red q (C (r:ℤ)) = 0 := by
    change Polynomial.map _ _ = 0
    rw [Polynomial.map_C]
    simp only [Int.coe_castRingHom, Int.cast_natCast,(ZMod.natCast_eq_zero_iff r q).mpr div,map_zero]
  rw [map_mul,vanish,zero_mul,map_mul,map_sub] at z
  exact distinct _ _ (sub_eq_zero.mp (eq_zero_of_ne_zero_of_mul_right_eq_zero nz z.symm))

end
end Akita.RowDivisibility
