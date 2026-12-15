import Akita.DummyRadix

/-! I0353. The entire radix table and true keys have one
bivariate product. Only the public capacity is used for the degree. -/
namespace Akita.RadixProduct
open Finset DummyRadix DummyProduct Suffix MvPolynomial
noncomputable section
variable {F I : Type*} [Field F] {d : ℕ}
def plain (k : Multiset F) : Bi F := (k.map fun a => X 0-C a).prod
def target (k : Multiset F) (t : ℕ) := plain k * X 1^t
def cap (s : Finset I) (w : I → ℕ) (d : ℕ) := ∑ i ∈ s, d*w i
def table (s : Finset I) (v : Grid d → F) (a c : I → F) (w : I → ℕ) :=
  ∏ i ∈ s, digit v (a i) (c i)^w i
def keys (s : Finset I) (a : I → F) (w : I → ℕ) (j : I → Grid d) :=
  ∑ i ∈ s, Multiset.replicate ((d-(j i).val)*w i) (a i)
def oneY (F : Type*) [Field F] : Bi F →+* Polynomial F :=
  eval₂Hom Polynomial.C (fun i => if i=0 then Polynomial.X else 1)

/--
id: F2457
from: [I0353, F2285, F2442, F2454, E02628]
keywords: [monomial target, Y specialization, key multiset, total degree]

The true side is a monomial in the dummy coordinate over F[z].
At Y=1 its coefficients recover exactly the original key product. -/
theorem forms (k : Multiset F) (t : ℕ) :
    liftY F (target k t) = Polynomial.C (TaggedProducts.poly k)*Polynomial.X^t ∧
    oneY F (target k t) = TaggedProducts.poly k ∧
    (target k t).totalDegree≤k.card+t := by
  refine ⟨?_,?_,?_⟩
  · simp only [target,plain,TaggedProducts.poly,map_mul,map_pow,map_multiset_prod,Multiset.map_map]
    simp [liftY]
  · simp only [target,plain,TaggedProducts.poly,map_mul,map_pow,map_multiset_prod,Multiset.map_map]
    simp [oneY]
  · have b : (plain k).totalDegree≤k.card := by
      induction k using Multiset.induction_on with
      | empty => simp [plain]
      | cons x k ih =>
        rw [show plain (x ::ₘ k)=(X 0-C x)*plain k by simp [plain],Multiset.card_cons]
        have e : (X 0-C x : Bi F).totalDegree≤1 := (totalDegree_sub ..).trans (by simp)
        exact (totalDegree_mul ..).trans (by omega)
    exact (totalDegree_mul ..).trans (Nat.add_le_add b ((totalDegree_pow ..).trans (by simp)))

/--
id: F2458
from: [I0353, F2453, F2456, F2457, E02628]
keywords: [grid membership, positive exponent, radix product, divisibility]

Every used digit is forced into the grid by a formal product
match. Repetition by a positive integral weight preserves divisibility. -/
theorem forced (s : Finset I) (v : Grid d → F) (a c : I → F) (w : I → ℕ)
    (pos : 0<d) (inj : Function.Injective v) (active : ∀ i ∈ s, w i≠0)
    (k : Multiset F) (t : ℕ) (e : table s v a c w=target k t) :
    ∃ j : I → Grid d, ∀ i ∈ s, c i=v (j i) := by
  classical
  have valid : ∀ i, ∃ j, i ∈ s → c i=v j := by
    intro i
    by_cases hi : i ∈ s
    · have b : digit v (a i) (c i) ∣ target k t := by
        rw [← e]
        exact (dvd_pow_self _ (active i hi)).trans
          (dvd_prod_of_mem (fun y => digit v (a y) (c y)^w y) hi)
      have y := map_dvd (liftY F) b
      rw [(forms k t).1] at y
      obtain ⟨j,h⟩ := DummyRadix.recover pos v inj (a i) (c i) _
        (Polynomial.monic_multisetProd_X_sub_C k).ne_zero t y
      exact ⟨j,fun _ => h⟩
    exact ⟨⟨0,by omega⟩,fun h => (hi h).elim⟩
  choose j hj using valid
  exact ⟨j,hj⟩

/--
id: F2459
from: [I0353, F2453, F2457, E02628]
keywords: [honest count, radix, repeated occurrences, exact dummy capacity]

For genuine digits the two-variable product uses the decoded
keys and exactly as many dummy factors as the unused capacity. -/
theorem honestTable (s : Finset I) (v : Grid d → F) (a c : I → F) (w : I → ℕ)
    (inj : Function.Injective v) (j : I → Grid d) (code : ∀ i ∈ s, c i=v (j i)) :
    let m := ∑ i ∈ s, (j i).val*w i
    table s v a c w=target (keys s a w j) m ∧ (keys s a w j).card+m=cap s w d := by
  classical
  dsimp only
  have h : plain (keys s a w j) = ∏ i ∈ s, (X 0-C (a i) : Bi F)^((d-(j i).val)*w i) := by
    clear code
    induction s using Finset.induction_on with
    | empty => simp [plain,keys]
    | @insert i s hi ih =>
      rw [prod_insert hi,← ih,keys,sum_insert hi]
      simp [plain,keys]
  constructor
  · rw [target,h,← prod_pow_eq_pow_sum,← prod_mul_distrib]
    refine prod_congr rfl fun i hi => ?_
    rw [code i hi,(DummyRadix.honest v inj (a i) 0 (j i)).1,term,mul_pow,pow_mul,pow_mul]
  · rw [keys,Multiset.card_sum,← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    rw [Multiset.card_replicate,← add_mul,Nat.sub_add_cancel (Nat.le_of_lt_succ (j i).isLt)]

/--
id: F2460
from: [I0353, F2285, F2457, F2458, F2459, E02628]
keywords: [radix histogram, exact multiplicities, binary packing, integer mass]

The only assumed mass is the public total capacity. The formal
identity forces honest digit semantics and the exact occurrence bag. -/
theorem exactTable (s : Finset I) (v : Grid d → F) (a c : I → F) (w : I → ℕ)
    (pos : 0<d) (inj : Function.Injective v) (active : ∀ i ∈ s, w i≠0)
    (k : Multiset F) (t : ℕ) (size : k.card+t=cap s w d) :
    table s v a c w=target k t ↔
    ∃ j : I → Grid d, (∀ i ∈ s, c i=v (j i)) ∧ keys s a w j=k := by
  constructor
  · intro e
    obtain ⟨j,h⟩ := forced s v a c w pos inj active k t e
    refine ⟨j,h,(TaggedProducts.formal _ _ 0).1.mp ?_⟩
    have g := congrArg (oneY F) ((honestTable s v a c w inj j h).1.symm.trans e)
    rwa [(forms ..).2.1,(forms ..).2.1] at g
  · rintro ⟨j,h,rfl⟩
    obtain ⟨l,b⟩ := honestTable s v a c w inj j h
    rwa [Nat.add_left_cancel (b.trans size.symm)] at l

/--
id: F2461
from: [I0353, F2453, F2457, E02628]
keywords: [total degree, table capacity, arbitrary radix, weighted digits]

A digit of capacity d and weight w contributes at most d w
to the total degree, including for a malformed code. -/
theorem degree (s : Finset I) (v : Grid d → F) (a c : I → F) (w : I → ℕ)
    (inj : Function.Injective v) :
    (table s v a c w).totalDegree≤cap s w d := by
  refine (totalDegree_finset_prod ..).trans (sum_le_sum fun i _ => ?_)
  have h := (DummyRadix.honest v inj (a i) (c i) ⟨0,by omega⟩).2
  rw [mul_comm d]
  exact (totalDegree_pow ..).trans (Nat.mul_le_mul_left _ h)

/--
id: F2462
from: [I0353, F0310, F1468, F2457, F2460, F2461, E02628]
keywords: [radix histogram, two independent trials, exact count recovery, conditional risk]

The squared scalar loss depends only on total capacity. Both
comparisons must use the same early codes and actual keys. -/
theorem risk [Fintype F] [DecidableEq F] (s : Finset I) (v : Grid d → F)
    (a c : I → F) (w : I → ℕ) (pos : 0<d) (inj : Function.Injective v)
    (active : ∀ i ∈ s, w i≠0) (k : Multiset F) (t : ℕ) (size : k.card+t=cap s w d)
    (bad : ¬∃ j : I → Grid d, (∀ i ∈ s, c i=v (j i)) ∧ keys s a w j=k)
    (b : Finset (Draw F × Draw F))
    (ok : ∀ r ∈ b, eval r.1 (table s v a c w)=eval r.1 (target k t) ∧
      eval r.2 (table s v a c w)=eval r.2 (target k t)) :
    bound (Q F*Q F) (cap s w d*cap s w d) b := by
  let P := table s v a c w-target k t
  have ne : P≠0 := sub_ne_zero.mpr (mt (exactTable s v a c w pos inj active k t size).mp bad)
  have low : P.totalDegree≤cap s w d := (totalDegree_sub ..).trans
    (max_le (degree s v a c w inj) ((forms k t).2.2.trans size.le))
  let z := univ.filter fun r : Draw F => eval r P=0
  have loss : bound (Q F) (cap s w d) z := Attempts.section_bound
    (fun r (_ : Unit) => eval r P) () P ne low (fun _ => rfl) z
    (fun _ h _ => (mem_filter.mp h).2)
  refine TwoPoints.twice z loss b ?_
  intro r hr
  exact ⟨mem_filter.mpr ⟨mem_univ _,by simp [P,(ok r hr).1]⟩,
    mem_filter.mpr ⟨mem_univ _,by simp [P,(ok r hr).2]⟩⟩

end
end Akita.RadixProduct
