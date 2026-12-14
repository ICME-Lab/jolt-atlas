import Akita.Clients

/-! Arithmetic part of the fresh-query accounting in FlashProve's
SOUNDNESS-PROOF-MAP, step 4. A new query may depend on the entire past.
This is a finite ideal experiment, without any claim that a hash or
a sponge implements that experiment. See I0107 for the missing hypotheses. -/

namespace Akita.Attempts
open Finset

variable {A F : Type*} {D n q : ℕ}

/--
id: F0307
from: [I0107, F0043]
keywords: [adaptive attempts, challenge reuse, first failure]

A replay cannot be the first transition to failure if every
replayed failure already occurred on an earlier query. The premise
concerns bad states, so identical reply bytes alone do not suffice.
-/
theorem first (bad fresh : ℕ → Prop)
    (copy : ∀ i, bad i → ¬ fresh i → ∃ j < i, bad j)
    (failure : ∃ i, bad i) : ∃ i, bad i ∧ fresh i := by
  classical
  let k := Nat.find failure
  have hk : bad k := Nat.find_spec failure
  refine ⟨k,hk,?_⟩
  by_contra h
  obtain ⟨j,hj,hb⟩ := copy k hk h
  exact (Nat.find_min failure hj) hb

section Field
variable [Field F] [DecidableEq F]

/--
id: F0308
from: [I0107, F0176, F0304]
keywords: [adaptive attempts, challenge reuse, disjoint errors]

The two clients may have disjoint bad challenges even at degree
one. Both differences change the Boolean sum.
-/
theorem distinct :
    let a := (Polynomial.X : Polynomial F)
    let b := a - Polynomial.C 1
    a.eval 0 + a.eval 1 ≠ 0 ∧ b.eval 0 + b.eval 1 ≠ 0 ∧
      (a.roots.toFinset ∪ b.roots.toFinset).card = 2 := by
  dsimp only
  rw [Polynomial.roots_X,Polynomial.roots_X_sub_C]
  simp

/--
id: F0309
from: [I0107, F0176, F0308]
keywords: [adaptive attempts, challenge reuse, shared scalar]

One ideal scalar draw checks both clients' already fixed
differences. No charge for the number of pairs of continuations.
-/
theorem shared (a b : Polynomial F) (da : a.natDegree ≤ D) (db : b.natDegree ≤ D) :
    (a.roots.toFinset ∪ b.roots.toFinset).card ≤ 2*D := by
  rw [two_mul]
  exact (card_union_le _ _).trans (Nat.add_le_add
    ((Multiset.toFinset_card_le _).trans ((Polynomial.card_roots' a).trans da))
    ((Multiset.toFinset_card_le _).trans ((Polynomial.card_roots' b).trans db)))

open MvPolynomial
variable [Fintype F]

/--
id: F0310
from: [I0107, F0175]
keywords: [adaptive attempts, challenge reuse, restricted polynomial]

If one fixed continuation has a nonzero restricted polynomial,
losing every continuation costs at most its degree divided by field
size. A whole vector is sampled at once, with unused entries allowed.
-/
theorem section_bound {B : Type*} (residual : (Fin n → F) → B → F) (b : B)
    (p : MvPolynomial (Fin n) F) (ne : p ≠ 0) (degree : p.totalDegree ≤ D)
    (at_b : ∀ x, residual x b = eval x p) (lose : Finset (Fin n → F))
    (all : ∀ x ∈ lose, ∀ y, residual x y = 0) :
    lose.card * Fintype.card F ≤ D * Fintype.card (Fin n → F) := by
  let zeros := univ.filter (fun x : Fin n → F => eval x p = 0)
  have ss : lose ⊆ zeros := fun x hx => mem_filter.mpr
    ⟨mem_univ _,(at_b x).symm.trans (all x hx b)⟩
  have bound := schwartz_zippel_totalDegree ne (univ : Finset F)
  rw [Fintype.piFinset_univ,card_univ] at bound
  have cross := (div_le_div_iff₀ (by positivity) (by positivity)).mp bound
  have nat : zeros.card * Fintype.card F ≤ p.totalDegree * Fintype.card F^n := by
    unfold zeros
    exact_mod_cast cross
  rw [Fintype.card_fun,Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ (card_le_card ss)).trans
    (nat.trans (Nat.mul_le_mul_right _ degree))

end Field

variable [Fintype A] [DecidableEq A]

/-- At each node the bad set is fixed before the reply. The next node
can select any prefix, client, relation or retry after seeing that reply.
The last index is a worst-case sum of the remaining charges. -/
inductive Trials (A : Type*) [Fintype A] (q : ℕ) : ℕ → ℕ → Type _
  | done : Trials A q 0 0
  | ask {n k : ℕ} (d : ℕ) (lose : Finset A)
      (cost : lose.card * q ≤ d * Fintype.card A)
      (next : A → Trials A q n k) : Trials A q (n+1) (d+k)

def hit : {m k : ℕ} → Trials A q m k → (Fin m → A) → ℕ
  | 0, _, .done, _ => 0
  | _+1, _, .ask _ lose _ next, x =>
    if x 0 ∈ lose then 1 else hit (next (x 0)) (Fin.tail x)

/--
id: F0311
from: [I0107, F0178, F0307, F0309, F0310]
keywords: [adaptive attempts, challenge reuse, query bound]

Count adaptive attempts at arbitrary previously seen nodes.
A per-query bound d/q gives a total budget of at most t*d/q for
t fresh queries. Queries with unequal bounds can be charged separately.
-/
theorem adaptive (tree : Trials A q n D) :
    (∑ x : Fin n → A, hit tree x) * q ≤ D * Fintype.card A^n := by
  induction tree with
  | done => simp [hit]
  | @ask m k d lose cost next ih =>
    let s := Fintype.card A
    let e : A × (Fin m → A) ≃ (Fin (m+1) → A) := Fin.consEquiv (fun _ => A)
    rw [← Equiv.sum_comp e,Fintype.sum_prod_type,sum_mul]
    have each (x : A) :
        (∑ y : Fin m → A, hit (Trials.ask d lose cost next) (e (x,y))) * q ≤
          (if x ∈ lose then s^m*q else 0) + k*s^m := by
      by_cases hx : x ∈ lose
      · simp [hit,e,Fin.consEquiv,hx,s]
      · simpa [hit,e,Fin.consEquiv,hx,s] using ih x
    refine (sum_le_sum fun x _ => each x).trans ?_
    rw [sum_add_distrib,← sum_filter,filter_mem_eq_inter,univ_inter,
      sum_const,sum_const,card_univ,smul_eq_mul,smul_eq_mul]
    unfold s
    calc
      _ = (lose.card*q)*Fintype.card A^m + k*Fintype.card A^(m+1) := by ring
      _ ≤ (d*Fintype.card A)*Fintype.card A^m + k*Fintype.card A^(m+1) :=
        Nat.add_le_add_right (Nat.mul_le_mul_right _ cost) _
      _ = _ := by ring

/--
id: F0312
from: [I0107, F0305, F0311]
keywords: [adaptive attempts, challenge reuse, retry budget]

Counting logical field-vector draws, allowing a distinct retry
budget. The numerical cutoffs concern the arithmetic term alone and
assume the stated cap of 24 and the stated per-draw codec loss.
-/
theorem cutoffs :
    let rate := (24:ℚ)/18446744073709551557^2 + 1/2^161
    (2+10+3+24+1:ℕ) = 40 ∧ 2*40 - (10+14:ℕ) = 56 ∧
    11184810 * rate < 1/2^100 ∧ 1/2^100 < 11184811 * rate ∧
    10 * rate < 1/2^120 ∧ 1/2^120 < 11 * rate ∧
    2^23 * rate < 1/2^100 ∧ 1/2^100 < 2^24 * rate := by norm_num

end Akita.Attempts
