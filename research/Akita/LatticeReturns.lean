import Akita.BalancedWalk
import Mathlib.Algebra.MonoidAlgebra.Basic

/-! I0315. Count the actual signed walks, including collisions between
several different choices of a pairing. -/
namespace Akita.LatticeReturns
open Finset Function AddMonoidAlgebra
set_option maxRecDepth 4096
noncomputable section
variable {I J L : Type} [DecidableEq I]

abbrev Alg (I : Type) := AddMonoidAlgebra ℕ (I → ℤ)
def unit (i : I) : I → ℤ := Pi.single i 1
def step (e : J → I) (x : J × Bool) : I → ℤ :=
  if x.2 then unit (e x.1) else -unit (e x.1)
def poly [Fintype J] (e : J → I) : Alg I := ∑ x : J × Bool, single (step e x) 1
def endpt (e : J → I) {n : ℕ} (x : Fin n → J × Bool) : I → ℤ := ∑ i, step e (x i)

def atZero : Alg I →+ ℕ where
  toFun p := p 0
  map_zero' := rfl
  map_add' _ _ := rfl

omit [DecidableEq I] in
private theorem evalSingle (v : I → ℤ) (a : ℕ) [Decidable (v=0)] :
    atZero (single v a) = if v = 0 then a else 0 := by
  change (single v a : Alg I) 0 = _
  rw [single_apply]

omit [DecidableEq I] in
private theorem evalScale (p : Alg I) (n : ℕ) : atZero (p*(n : Alg I)) = atZero p*n := by
  change (p*(n : Alg I)) 0 = p 0 * n
  rw [natCast_def,mul_single_zero_apply,Nat.cast_id]

omit [DecidableEq I] in
private theorem word {T : Type} (v : T → I → ℤ) (s : Finset T) :
    (∏ j ∈ s, (single (v j) 1 : Alg I)) = single (∑ j ∈ s, v j) 1 := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [one_def]
  | @insert a s ha ih => rw [prod_insert ha,sum_insert ha,ih,single_mul_single,one_mul]

/--
id: F2231
from: [I0315, E02506]
keywords: [signed walk, group algebra, endpoint, powers]

The coefficient of each endpoint counts tapes with their full multiplicity.
-/
theorem paths [Fintype J] (e : J → I) (n : ℕ) :
    poly e ^ n = ∑ x : Fin n → J × Bool, single (endpt e x) 1 := by
  unfold poly
  rw [Fintype.sum_pow]
  exact sum_congr rfl fun x _ => word (fun i => step e (x i)) univ

/--
id: F2232
from: [I0315, F2231, E02506]
keywords: [origin, signed monomial, returning tapes]

Taking the origin counts exactly the returning words.
-/
theorem tapes [Fintype I] [Fintype J] (e : J → I) (n : ℕ) :
    atZero (poly e ^ n) = #{x : Fin n → J × Bool | endpt e x = 0} := by
  rw [paths,map_sum]
  simp only [evalSingle,sum_boole,Nat.cast_id]

private theorem elsewhere (e : J → I) {n : ℕ} (x : Fin n → J × Bool)
    (i : I) (h : ∀ j, i ≠ e j) : endpt e x i = 0 := by
  unfold endpt
  rw [sum_apply]
  apply sum_eq_zero
  intro j _
  simp [step,unit,apply_ite (fun v : I → ℤ => v i),Pi.single_eq_of_ne (h _)]

/--
id: F2233
from: [I0315, E02506]
keywords: [independent coordinates, disjoint support, zero endpoint]

An endpoint sum on disjoint directions vanishes exactly when both
endpoints vanish.
-/
theorem independent (u : J → I) (v : L → I) (dis : ∀ i j, u i ≠ v j)
    {m n : ℕ} (x : Fin m → J × Bool) (y : Fin n → L × Bool) :
    endpt u x + endpt v y = 0 ↔ endpt u x = 0 ∧ endpt v y = 0 := by
  constructor
  · intro eq
    have h : endpt u x = 0 := by
      funext i
      by_cases p : ∃ j, u j = i
      · obtain ⟨j,rfl⟩ := p
        have hi := congrFun eq (u j)
        simpa only [Pi.add_apply,elsewhere v y (u j) (dis j),add_zero] using hi
      · exact elsewhere u x i fun j e => p ⟨j,e.symm⟩
    exact ⟨h, by rwa [h,zero_add] at eq⟩
  · rintro ⟨a,b⟩
    rw [a,b,zero_add]

/--
id: F2234
from: [I0315, F2231, F2233]
keywords: [product, disjoint walks, return coefficients]

Origin coefficients multiply for polynomials supported on the two
disjoint groups of directions.
-/
theorem split [Fintype I] [Fintype J] [Fintype L] (u : J → I) (v : L → I)
    (dis : ∀ i j, u i ≠ v j) (m n : ℕ) :
    atZero (poly u ^ m * poly v ^ n) =
      atZero (poly u ^ m) * atZero (poly v ^ n) := by
  rw [paths,paths,sum_mul,map_sum,map_sum,map_sum,sum_mul]
  refine sum_congr rfl fun x _ => ?_
  rw [mul_sum,map_sum,mul_sum]
  refine sum_congr rfl fun y _ => ?_
  simp only [single_mul_single,one_mul,evalSingle,independent u v dis]
  by_cases hx : endpt u x = 0 <;> by_cases hy : endpt v y = 0 <;> simp [hx,hy]

/--
id: F2235
from: [I0315, F2234, E02502]
keywords: [binomial convolution, lattice walks, disjoint alphabet]

Each split of the time indices contributes the product of the two
return counts times its binomial multiplicity.
-/
theorem convolution [Fintype I] [Fintype J] [Fintype L] (u : J → I) (v : L → I)
    (dis : ∀ i j, u i ≠ v j) (n : ℕ) :
    atZero ((poly u + poly v) ^ n) = ∑ i ∈ range (n+1),
      atZero (poly u ^ i) * atZero (poly v ^ (n-i)) * n.choose i := by
  rw [add_pow,map_sum]
  exact sum_congr rfl fun i _ => by rw [evalScale,split u v dis]

def base (n : ℕ) := if n%2=0 then n.choose (n/2) else 0

/--
id: F2236
from: [I0315, E02502, E02506]
keywords: [one-dimensional walk, central binomial coefficient, parity]

In one direction there must be equally many positive and negative steps.
-/
theorem one [Fintype I] [Fintype J] (e : J → I) (sz : Fintype.card J = 1) (n : ℕ) :
    atZero (poly e ^ n) = base n := by
  obtain ⟨inst⟩ := Fintype.card_eq_one_iff_nonempty_unique.mp sz
  let a := unit (e default)
  have p : poly e = single a 1 + single (-a) 1 := by
    rw [poly,Fintype.sum_prod_type,Fintype.sum_unique,Fintype.sum_bool]
    simp [step,a]
  have cancel (i : ℕ) : i • a + (n-i) • (-a) = 0 ↔ i = n-i := by
    constructor
    · intro h
      have g := congrFun h (e default)
      simp [Pi.add_apply,a,unit] at g
      omega
    · intro h
      rw [smul_neg,← h,add_neg_cancel]
  rw [p,add_pow,map_sum]
  have term (i : ℕ) : atZero ((single a 1 : Alg I)^i * single (-a) 1^(n-i) * (n.choose i : Alg I)) =
      if i = n-i then n.choose i else 0 := by
    rw [evalScale,single_pow,single_pow,single_mul_single,one_pow,one_pow,one_mul,
      evalSingle]
    simp only [cancel]
    split <;> simp
  simp_rw [term]
  unfold base
  split
  · rename_i he
    rw [sum_eq_single (n/2),if_pos (show n/2=n-n/2 by omega)]
    · intro i _ h
      exact if_neg (by omega)
    · intro h
      exact (h (mem_range.mpr (by omega))).elim
  · rename_i ho
    exact sum_eq_zero fun _ _ => if_neg (by omega)

def count : ℕ → ℕ → ℕ
  | 0, n => base n
  | k+1, n => ∑ i ∈ range (n+1), count k i * count k (n-i) * n.choose i

private theorem sumOf [Fintype J] [Fintype L] (e : J → I) (σ : (L ⊕ L) ≃ J) :
    poly e = poly (e ∘ σ ∘ Sum.inl) + poly (e ∘ σ ∘ Sum.inr) := by
  unfold poly
  rw [Fintype.sum_prod_type,← σ.sum_comp,Fintype.sum_sum_type,
    Fintype.sum_prod_type,Fintype.sum_prod_type]
  rfl

/--
id: F2237
from: [I0315, F2235, F2236]
keywords: [lattice walk, exact count, signed shifts, power of two]

The recurrence gives the exact number of returning length-n words
for any injective list of 2^k directions.
-/
theorem exactCount [Fintype I] (k n : ℕ) (J : Type) [Fintype J]
    (e : J → I) (inj : Injective e) (size : Fintype.card J = 2^k) :
    atZero (poly e ^ n) = count k n := by
  induction k generalizing n J with
  | zero => exact one e (by simpa using size) n
  | succ k ih =>
    let L := Fin (2^k)
    let σ := Fintype.equivOfCardEq (α := L ⊕ L) (β := J)
      (by rw [Fintype.card_sum,size];simp [L,pow_succ,mul_two])
    let u : L → I := e ∘ σ ∘ Sum.inl
    let v : L → I := e ∘ σ ∘ Sum.inr
    have dis : ∀ i j, u i ≠ v j :=
      fun i j h => Sum.inl_ne_inr (σ.injective (inj h))
    have hu : Injective u := inj.comp (σ.injective.comp Sum.inl_injective)
    have hv : Injective v := inj.comp (σ.injective.comp Sum.inr_injective)
    rw [sumOf e σ,convolution u v dis,count]
    exact sum_congr rfl fun i _ => by rw [ih i L u hu (Fintype.card_fin _),
      ih (n-i) L v hv (Fintype.card_fin _)]

/--
id: F2238
from: [I0315, F2232, F2237, F2229]
keywords: [walk return probability, signed support, independent labels]

A reference walk on the actual direction type can be priced using
the same recurrence regardless of the chosen lane order.
-/
theorem returns [Fintype I] {k : ℕ} (size : Fintype.card I = 2^k) (n : ℕ) :
    #{x : Fin n → I × Bool | endpt id x = 0} = count k n :=
  (tapes id n).symm.trans (exactCount k n I id injective_id size)


open Polynomial OrbitProjection
variable {K : Type*} [Field K] {m k : ℕ}

def loadPair (x : Slot m → ℤ) : Pair m :=
  fun i => (x (i,false), x (i,true))

def embed (p m : ℕ) : (Slot m → ℤ) →+ (ZMod p)[X] where
  toFun x := encode p (loadPair x)
  map_zero' := by simp [encode,loadPair,side]
  map_add' x y := by
    simp only [encode,loadPair,Pi.add_apply,side,Int.cast_add,map_add,add_mul,sum_add_distrib,
      mul_add]
    abel

/--
id: F2239
from: [I0315, F2233, E02506]
keywords: [signed walk, coefficient bound, arbitrary length]

Every coordinate of an endpoint is bounded by the walk length.
-/
theorem bounded (e : J → I) {n : ℕ} (x : Fin n → J × Bool) (i : I) :
    |endpt e x i| ≤ n := by
  rw [endpt,sum_apply]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  have h (j : Fin n) : |step e (x j) i| ≤ 1 := by
    by_cases he : i = e (x j).1
    · rw [he]
      unfold step
      split <;> simp [unit]
    · unfold step
      split <;> simp [unit,he]
  simpa using sum_le_sum (s := univ) (fun j _ => h j)

/--
id: F2240
from: [I0315, F2239, F2071, F0049]
keywords: [prime64, short polynomial, zero walk, unit, field component]

An integer walk of length n with 2n² below the characteristic cannot
become zero in a field component unless its integer endpoint is zero.
-/
theorem faithful (k : ℕ) (f : (ZMod prime)[X] →+* K)
    (rel : f (X^(2^(k+2)) + 1) = 0) {n : ℕ} (small : 2*n^2 < prime)
    (x : Fin n → Slot (2^(k+1)) × Bool) :
    f (embed prime _ (endpt id x)) = 0 ↔ endpt id x = 0 := by
  classical
  letI : Fact (Nat.Prime prime) := ⟨Carrier.prime64⟩
  refine ⟨fun hz => ?_,fun h => by rw [h,map_zero,map_zero]⟩
  by_contra h
  let m := 2^(k+1)
  have ne : loadPair (endpt id x) ≠ loadPair 0 := by
    intro e
    apply h
    funext ⟨i,b⟩
    cases b
    · exact congrArg Prod.fst (congrFun e i)
    · exact congrArg Prod.snd (congrFun e i)
  have low (i : Slot m) : (endpt id x i)^2 ≤ (n:ℤ)^2 :=
    sq_le_sq.mpr (by rw [abs_of_nonneg (Int.natCast_nonneg _)]; exact bounded id x i)
  have short : Close prime (loadPair (endpt id x)) (loadPair 0) := by
    intro i
    simp only [loadPair,Pi.zero_apply,sub_zero]
    refine (add_le_add (low (i,false)) (low (i,true))).trans_lt ?_
    rw [← two_mul]
    exact_mod_cast small
  have hn : ¬ prime ∣ 2^(k+3) := by
    intro dvd
    exact (by decide : ¬ prime ∣ 2) (Carrier.prime64.dvd_of_dvd_pow dvd)
  have un := difference (p := prime) ⟨2305843009213693944, by decide⟩ k hn
    2296021864060584341 (by decide) f rel short ne
  change IsUnit (f (embed prime m (endpt id x)) - f (embed prime m 0)) at un
  rw [hz,map_zero,map_zero,sub_zero] at un
  exact un.ne_zero rfl

def label (f : (ZMod prime)[X] →+* K) (m : ℕ) (j : Slot m × Bool) :=
  f (embed prime m (step id j))

def flip (m : ℕ) : Equiv.Perm (Slot m × Bool) where
  toFun x := (x.1,!x.2)
  invFun x := (x.1,!x.2)
  left_inv x := by simp
  right_inv x := by simp

/--
id: F2241
from: [I0315, F2240, F2224]
keywords: [sign symmetry, negacyclic, orbit label]

A uniform label provides both signs in every field component.
-/
theorem sign (f : (ZMod prime)[X] →+* K) (j : Slot m × Bool) :
    label f m (flip m j) = -label f m j := by
  rcases j with ⟨i,b⟩
  cases b <;> simp [label,flip,step]

variable [Fintype K] [DecidableEq K]

omit [Fintype K] in
/--
id: F2242
from: [I0315, F2238, F2240, F2226]
keywords: [reference count, signed rotation, exact return, finite field]

The reference return count required for balancing equals the
integer convolution count at every admissible field component.
-/
theorem reference (k : ℕ) (f : (ZMod prime)[X] →+* K)
    (rel : f (X^(2^(k+2)) + 1) = 0) {n : ℕ} (small : 2*n^2 < prime) :
    BalancedWalk.zeros (label f (2^(k+1))) (fun _ : Fin n => 1) = count (k+2) n := by
  have size : Fintype.card (Slot (2^(k+1))) = 2^(k+2) := by
    simp only [Slot,Fintype.card_prod,Fintype.card_fin,Fintype.card_bool]
    rw [show k+2=k+1+1 by omega,pow_succ _ (k+1)]
  rw [← returns size]
  unfold BalancedWalk.zeros
  apply congrArg Finset.card
  ext x
  simp only [mem_filter,mem_univ,true_and,one_mul]
  have h := faithful k f rel small x
  simp only [endpt,map_sum] at h
  exact h

/--
id: F2243
from: [I0315, F2230, F2241, F2242]
keywords: [coded projection, distance, signed monomial, conditional soundness]

The miss bound now requires only the field component, a distance
lower bound and an explicit integer inequality.
-/
theorem test [Fintype I] (k : ℕ) (f : (ZMod prime)[X] →+* K)
    (rel : f (X^(2^(k+2)) + 1) = 0) {n B : ℕ} (small : 2*n^2 < prime)
    (even : Even n) (pos : 0 < n) (a : I → K) (many : n ≤ #{i | a i ≠ 0})
    (bound : count (k+2) n * B ≤ (2^(k+3))^n)
    (ok : Finset (I → Slot (2^(k+1)) × Bool))
    (forces : ∀ x ∈ ok, ∑ i, a i * label f _ (x i) = 0) :
    ok.card * B ≤ Fintype.card (I → Slot (2^(k+1)) × Bool) := by
  apply BalancedWalk.detection _ (flip _) (sign f) a even pos many _ ok forces
  rw [reference k f rel small]
  simpa only [Slot,Fintype.card_prod,Fintype.card_fin,Fintype.card_bool,← pow_succ] using bound

omit [Fintype K] [DecidableEq K] in
/--
id: F2244
from: [I0315, F2241, F2243, F2071]
keywords: [signed label, monomial evaluation, index order, shift]

A label acts by exactly one signed power of the actual generator.
-/
theorem monomial (f : (ZMod prime)[X] →+* K) (i : Fin m) (b c : Bool) :
    label f m ((i,b),c) = (if c then 1 else -1) * f (X^(i.val + if b then m else 0)) := by
  cases c <;> cases b <;>
    simp [label,embed,step,unit,loadPair,encode,side,Pi.single_apply,pow_add,
      mul_comm]

end
end Akita.LatticeReturns
