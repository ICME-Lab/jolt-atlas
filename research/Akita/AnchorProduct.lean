import Akita.AnchorPadding

/-! I0355. Subset soundness with a private correction multiplying
the real product. The auxiliary factor need not encode a valid count. -/
namespace Akita.AnchorProduct
open Finset MvPolynomial DummyRadix DummyProduct RadixProduct Suffix
noncomputable section
variable {F I : Type*} [Field F] {d : ℕ}

def atKey (x : F) : Bi F →+* Polynomial F :=
  eval₂Hom Polynomial.C (fun i => if i=0 then Polynomial.C x else Polynomial.X)

/--
id: F2468
from: [I0355, F2452, F2453, E02632]
keywords: [homogeneous interpolation, diagonal value, arbitrary digit, missing key]

Every field input has the correct diagonal value. At a fixed x
distinct from a this witnesses a nonzero polynomial in Y. -/
theorem survives (v : Grid d → F) (inj : Function.Injective v) (x a c : F)
    (ne : x≠a) : atKey x (digit v a c) ≠ 0 := by
  have w : ∑ j, weight v c j=1 := by
    unfold weight
    rw [← Polynomial.eval_finset_sum,Lagrange.sum_basis inj.injOn univ_nonempty,
      Polynomial.eval_one]
  have h : Polynomial.eval (x-a) (atKey x (digit v a c)) = (x-a)^d := by
    rw [digit,map_sum,Polynomial.eval_finset_sum]
    conv => rhs; rw [← one_mul ((x-a)^d),← w,sum_mul]
    refine sum_congr rfl fun j _ => ?_
    simp only [term,map_mul,map_pow,map_sub]
    simp [atKey,← pow_add,Nat.sub_add_cancel (Nat.le_of_lt_succ j.isLt)]
  intro e
  rw [e,Polynomial.eval_zero] at h
  exact pow_ne_zero _ (sub_ne_zero.mpr ne) h.symm

/--
id: F2469
from: [I0355, F2285, F2457, E02632]
keywords: [root membership, scalar product, missing root, specialization]

The plain occurrence product vanishes identically after
specializing the shift exactly at a member of its multiset. -/
theorem root (x : F) (k : Multiset F) : atKey x (plain k)=0 ↔ x ∈ k := by
  induction k using Multiset.induction_on with
  | empty => simp [plain]
  | cons a k ih =>
    rw [show plain (a ::ₘ k)=(X 0-C a)*plain k by simp [plain],map_mul,mul_eq_zero,ih]
    simp [atKey,sub_eq_zero,Polynomial.C_injective.eq_iff]

def rhs (L : Multiset F) (B t : ℕ) (s : Finset I) (v : Grid d → F)
    (a c : I → F) (w : I → ℕ) := plain L ^ B*table s v a c w*X 1^t

/--
id: F2470
from: [I0355, F2041, F2466, F2468, F2469, E02632]
keywords: [arbitrary anchor correction, private list, subset soundness, missing key]

The unknown correction A cannot cancel a missing root.
Every list address must be covered by the dictionary as well. -/
theorem missing (k L : Multiset F) (B t : ℕ) (A : Bi F)
    (s : Finset I) (v : Grid d → F) (inj : Function.Injective v)
    (a c : I → F) (w : I → ℕ) (x : F) (hx : x ∈ k)
    (outside : x ∉ L) (miss : ∀ i ∈ s, x≠a i) :
    plain k*A ≠ rhs L B t s v a c w := by
  intro e
  have eq := congrArg (atKey x) e
  rw [rhs,map_mul,(root x k).mpr hx,zero_mul,map_mul,map_mul,map_pow,table,map_prod,map_pow] at eq
  have h : atKey x (X 1)≠0 := by simp [atKey]
  refine mul_ne_zero (mul_ne_zero (pow_ne_zero _ (mt (root x L).mp outside)) ?_)
    (pow_ne_zero _ h) eq.symm
  refine prod_ne_zero_iff.mpr fun i hi => ?_
  rw [map_pow]
  exact pow_ne_zero _ (survives v inj x (a i) (c i) (miss i hi))

/--
id: F2471
from: [I0355, F2457, F2461, F2467, F2470, E02632]
keywords: [capacity, repeated address, dummy exponent, total degree]

Charge the larger of the corrected occurrence degree and
the table degree with the fully weighted excess list. -/
theorem degrees (k L : Multiset F) (B t : ℕ) (A : Bi F)
    (s : Finset I) (v : Grid d → F) (inj : Function.Injective v)
    (a c : I → F) (w : I → ℕ) :
    (plain k*A-rhs L B t s v a c w).totalDegree ≤
      max (k.card+A.totalDegree) (B*L.card+cap s w d+t) := by
  have small (m : Multiset F) : (plain m).totalDegree ≤ m.card := by
    simpa [target] using (forms m 0).2.2
  refine (totalDegree_sub ..).trans (max_le_max
    ((totalDegree_mul ..).trans (Nat.add_le_add_right (small k) _)) ?_)
  unfold rhs
  refine (totalDegree_mul ..).trans (Nat.add_le_add ?_ (by simp))
  exact (totalDegree_mul ..).trans (Nat.add_le_add
    ((totalDegree_pow ..).trans (Nat.mul_le_mul_left _ (small L)))
    (RadixProduct.degree s v a c w inj))

/--
id: F2472
from: [I0355, F0310, F1468, F2462, F2470, F2471, E02632]
keywords: [sparse address list, conditional loss, corrected histogram, two points]

The same two trials can check the main product using an
arbitrary early correction. Address verification is separate. -/
theorem risk [Fintype F] [DecidableEq F] (k L : Multiset F) (B t : ℕ) (A : Bi F)
    (s : Finset I) (v : Grid d → F) (inj : Function.Injective v)
    (a c : I → F) (w : I → ℕ) (x : F) (hx : x ∈ k)
    (outside : x ∉ L) (miss : ∀ i ∈ s, x≠a i)
    (D : ℕ) (size : max (k.card+A.totalDegree) (B*L.card+cap s w d+t)≤D)
    (h : Finset (Draw F × Draw F))
    (ok : ∀ r ∈ h, eval r.1 (plain k*A)=eval r.1 (rhs L B t s v a c w) ∧
      eval r.2 (plain k*A)=eval r.2 (rhs L B t s v a c w)) :
    bound (Q F*Q F) (D*D) h := by
  let P := plain k*A-rhs L B t s v a c w
  have ne : P≠0 := sub_ne_zero.mpr (missing k L B t A s v inj a c w x hx outside miss)
  let z := univ.filter fun r : Draw F => eval r P=0
  have loss : bound (Q F) D z := Attempts.section_bound
    (fun r (_ : Unit) => eval r P) () P ne ((degrees k L B t A s v inj a c w).trans size)
    (fun _ => rfl) z (fun _ g _ => (mem_filter.mp g).2)
  refine TwoPoints.twice z loss h ?_
  intro r hr
  exact ⟨mem_filter.mpr ⟨mem_univ _,by simp [P,(ok r hr).1]⟩,
    mem_filter.mpr ⟨mem_univ _,by simp [P,(ok r hr).2]⟩⟩

end
end Akita.AnchorProduct
