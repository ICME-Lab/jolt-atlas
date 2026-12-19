import Akita.Q4Forward

/-! I0814. Charge one common digest budget for the entire
verification including both domains of a pair. Rates are
measured in units of 1/q as in I0813. -/
namespace Akita.Q4HashCost
open Q4Prediction Q4Guarded Q4ProjectWork Q4Overhead Finset
open scoped Classical
noncomputable section
set_option maxRecDepth 4096
set_option exponentiation.threshold 2048

def visits (Q : ℕ) := Q+2^32
def work (Q : ℕ) := (visits Q)*(visits Q)+(visits Q).choose 2
def digest (Q : ℕ) := (work Q:ℝ)/denom
def support := denom^2

/--
id: F6775
from: [I0814, F5916, F6595, F6767]
keywords: [extension session, support, 256 bits, typed namespace]

Two exact extension elements and a 256-bit digest can
both use this lower bound on the answer set.
-/
theorem size : 2^255≤support ∧ support≤2^256 ∧ 0<denom := by decide

/--
id: F6776
from: [I0814, F6767, F6775]
keywords: [digest allowance, full proof, small budget, oracle count]

For every positive budget through 2^121, even a separate
2^32 calls for verification cost at most 1/32 of a field unit
per original query under this upper bound.
-/
theorem spare {Q : ℕ} (h : 1≤Q) (l : Q≤2^121) :
    32*digest Q≤Q := by
  have a : work Q≤2*(visits Q*visits Q) := by
    rw [work,two_mul,Nat.choose_two_right]
    exact Nat.add_le_add_left ((Nat.div_le_self _ _).trans
      (Nat.mul_le_mul_left _ (Nat.sub_le _ _))) _
  have b : visits Q*visits Q≤(2^121+2^33+2^64)*Q := by
    unfold visits
    nlinarith only [Nat.mul_le_mul_right Q l,Nat.mul_le_mul_left (2^64) h]
  have c : 32*(2*(2^121+2^33+2^64))≤denom := by decide
  have d : 32*work Q≤Q*denom := by
    rw [Nat.mul_comm Q]
    apply (Nat.mul_le_mul_left 32 (a.trans (Nat.mul_le_mul_left 2 b))).trans
    rw [← Nat.mul_assoc,← Nat.mul_assoc]
    exact Nat.mul_le_mul_right _ c
  rw [digest,← mul_div_assoc,div_le_iff₀ (by exact_mod_cast size.2.2)]
  exact_mod_cast d

variable {Ω : Type} [Fintype Ω] {s : Finset Ω} {p e : ℝ} {Q d k b : ℕ}

/-- A coupling as in Lemma 10.47 with the resolution rule
of F6763. Condition on all independent nondigest coins
before taking the weighted average over response trees. -/
structure Coupled (p : ℝ) (s : Finset Ω) (Q : ℕ) where
  X : Type
  Z : Type
  pool : Fintype Z
  mass : Z → ℝ
  nn : ∀ z, 0≤mass z
  full : ∑ z, mass z=1
  tree : Z → Steps X support (visits Q) (visits Q)
  cap : p≤1
  event : Finset Ω
  failure : Finset Ω
  real : p*Fintype.card Ω=event.card
  same : ∀ x ∈ event, x ∉ failure → x ∈ s
  law : (failure.card:ℝ)*support=
    (∑ z, mass z*units (tree z) ∅)*Fintype.card Ω

variable (a : Coupled p s Q)

/--
id: F6777
from: [I0814, F6766, F6767, F6775]
keywords: [coupling, uniform keys, real probability, proof digest]

Pay the digest loss once at the acceptance comparison,
without a factor for extraction reruns or checkpoint arities.
-/
theorem add [Nonempty Ω] (a : Coupled p s Q) {u : ℝ} (t : costs s u) :
    p*denom≤u+digest Q := by
  letI := a.pool
  have v : (∑ z, a.mass z*units (a.tree z) ∅)≤(work Q:ℝ) := by
    apply (sum_le_sum (s:=univ) fun z _ =>
      mul_le_mul_of_nonneg_left (total (a.tree z)) (a.nn z)).trans_eq
    rw [← sum_mul,a.full,one_mul,work]
  have sub : a.event ⊆ s ∪ a.failure := by
    intro x hx
    by_cases e : x ∈ a.failure
    · exact mem_union_right _ e
    exact mem_union_left _ (a.same x hx e)
  have diff : p*Fintype.card Ω-s.card≤a.failure.card := by
    rw [a.real,sub_le_iff_le_add']
    exact_mod_cast (card_le_card sub).trans (card_union_le _ _)
  have c := (mul_le_mul_of_nonneg_right diff (Nat.cast_nonneg (α:=ℝ) support)).trans
    (a.law.le.trans (mul_le_mul_of_nonneg_right v (by positivity)))
  have z : (0:ℝ)<denom := by exact_mod_cast size.2.2
  have g : (0:ℝ)<Fintype.card Ω := by exact_mod_cast Fintype.card_pos
  unfold support at c
  rw [Nat.cast_pow] at c
  unfold digest
  apply le_of_mul_le_mul_right _ z
  rw [add_mul,div_mul_cancel₀ _ z.ne']
  apply le_of_mul_le_mul_right _ g
  unfold costs at t
  linarith only [c,mul_le_mul_of_nonneg_right t z.le]

/--
id: F6778
from: [I0814, F6728, F6776, F6777]
keywords: [hashed transcript, all budgets, security bits, time-success ratio]

The prior integer comparison allowances remain sufficient
with this additional term. The probability cap suffices once
the target budget has been reached.
-/
theorem level (u : 1≤Q) (m : k≤2^38) (t : e≤(k:ℝ)*Q)
    (h : p*denom≤(d:ℝ)*Q+factor*e+tail+digest Q)
    (cap : p≤1) (g : b≤121) (r : (4*(d+k)+3)*2^b≤4*denom) :
    p*2^b≤Q := by
  by_cases high : 2^b≤Q
  · exact (mul_le_of_le_one_left (by positivity) cap).trans (by exact_mod_cast high)
  have l : Q≤2^121 := (le_of_not_ge high).trans (Nat.pow_le_pow_right (by decide) g)
  have a := Q4Budget.slack u m t
  have y := spare u l
  have j : (4*((d:ℝ)+k)+3)*2^b≤4*denom := by exact_mod_cast r
  have z : (0:ℝ)<denom := by exact_mod_cast size.2.2
  have v : 4*(p*denom)≤(4*((d:ℝ)+k)+3)*Q := by linarith only [h,a,y,Nat.cast_nonneg (α:=ℝ) Q]
  apply le_of_mul_le_mul_left _ (show (0:ℝ)<4*denom by positivity)
  calc
    _ = (4*(p*denom))*2^b := by ring
    _ ≤ (4*((d:ℝ)+k)+3)*Q*2^b := mul_le_mul_of_nonneg_right v (by positivity)
    _ = (4*((d:ℝ)+k)+3)*2^b*Q := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right j (by positivity)

end
end Akita.Q4HashCost
