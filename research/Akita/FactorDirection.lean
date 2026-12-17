import Akita.PrimeKeys
import Akita.EnergyGuard

/-! I0552. The weak product after successive integer divisions. -/
namespace Akita.FactorDirection
open Finset Polynomial WeakCheckpoint PackedDivision
noncomputable section
variable {q n d : ℕ}
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩
local instance : Fact (Nat.Prime 61) := ⟨by decide⟩

/--
id: F3718
from: [I0552, F3198, F3239, E03857, E03862]
keywords: [secondary field, signed coefficient, multiplier, small prime]

A coordinate bound, in addition to a nonzero word, suffices at 61.
-/
theorem small (a : Fin (size d) → ℤ) (ne : a ≠ 0) (cap : ∀ i, |a i| ≤ 4) :
    IsUnit (WeakDivision.image 61 a) := by
  let k := 2^(d+1)
  let b : OrbitProjection.Pair k := fun i => (a (Fin.castAdd k i), a (Fin.natAdd k i))
  have hnz : b ≠ 0 := by
    intro h
    apply ne
    funext i
    refine Fin.addCases (m:=k) (n:=k) (fun j => ?_) (fun j => ?_) i
    · exact congrArg Prod.fst (congrFun h j)
    · exact congrArg Prod.snd (congrFun h j)
  let f := AdjoinRoot.mk (WeakDivision.neg 61 (k+k))
  have rel : f (X^(2^(d+2))+1) = 0 := by
    rw [show 2^(d+2) = k+k by unfold k; rw [pow_succ, Nat.mul_two]]
    exact AdjoinRoot.mk_self
  have hn : ¬61 ∣ 2^(d+3) := fun h =>
    (by decide : ¬61 ∣ 2) ((show Nat.Prime 61 by decide).dvd_of_dvd_pow h)
  have eq : OrbitProjection.side 61 a = OrbitProjection.encode 61 b := by
    change OrbitProjection.side (m:=k+k) 61 a = _
    simp only [OrbitProjection.side, OrbitProjection.encode, Fin.sum_univ_add, Fin.val_castAdd,
      Fin.val_natAdd, pow_add, mul_sum, b]
    congr 1
    apply sum_congr rfl
    intro i _
    ring
  have u := WeakDivision.invert (q:=61) ⟨7,rfl⟩ hn 11 (by decide) f rel b 0 hnz
    (by decide) (fun i => by
      simp only [b,Pi.zero_apply,Prod.fst_zero,Prod.snd_zero,sub_zero]
      exact ⟨cap _,cap _⟩)
  have z : OrbitProjection.encode 61 (0:OrbitProjection.Pair k) = 0 := by
    simp [OrbitProjection.encode,OrbitProjection.side]
  rw [z,map_zero,sub_zero] at u
  rw [WeakDivision.image,eq]
  exact u

/--
id: F3719
from: [I0552, F3199, F3200, F3237, E03874]
keywords: [integer convolution, prime factor, divisibility, recursive cancellation]

The divided coefficient vector comes with its own exact convolution,
including the signs of the wrapped coefficients.
-/
theorem divide [NeZero n] [Fact q.Prime] (a b z : Fin n → ℤ)
    (unit : IsUnit (WeakDivision.image q a))
    (eq : ∀ i, conv a b i = (q:ℤ)*z i) :
    ∃ y : Fin n → ℤ, (∀ i, b i = (q:ℤ)*y i) ∧ conv a y = z := by
  have zer : WeakDivision.image q b = 0 := by
    apply unit.mul_right_inj.mp
    rw [←multiply,mul_zero]
    simp [WeakDivision.image,OrbitProjection.side,eq]
  choose y hy using WeakDivision.decode b zer
  refine ⟨y,hy,?_⟩
  funext i
  apply mul_left_cancel₀ (show (q:ℤ) ≠ 0 by exact_mod_cast (Fact.out : Nat.Prime q).ne_zero)
  rw [←eq,conv,conv,mul_sum]
  refine sum_congr rfl fun j _ => ?_
  unfold rotate PackedDivision.sign
  rw [hy]
  split <;> ring

/--
id: F3720
from: [I0552, F3719, E03874]
keywords: [prime list, repeated factor, exact division, negacyclic convolution]

Each factor needs its own unit premise. They need not be distinct.
-/
theorem chain [NeZero n] (a b z : Fin n → ℤ) (l : List ℕ)
    (good : ∀ q ∈ l, q.Prime ∧ IsUnit (WeakDivision.image q a))
    (eq : ∀ i, conv a b i = (l.prod:ℤ)*z i) :
    ∃ y : Fin n → ℤ, (∀ i, b i = (l.prod:ℤ)*y i) ∧ conv a y = z := by
  induction l generalizing b with
  | nil =>
    exact ⟨b,by simp,funext fun i => by simpa using eq i⟩
  | cons q l ih =>
    haveI : Fact q.Prime := ⟨(good q (by simp)).1⟩
    obtain ⟨x,hx,v⟩ := divide (q:=q) a b (fun i => (l.prod:ℤ)*z i)
      (good q (by simp)).2 (by simpa [mul_assoc] using eq)
    obtain ⟨y,hy,u⟩ := ih x (fun r h => good r (List.mem_cons_of_mem q h)) (congrFun v)
    exact ⟨y,fun i => by rw [hx,hy]; simp [mul_assoc],u⟩

private theorem packScale (v : Fin n → F) (b : Fin n → ℤ) (t : ℕ)
    (h : ∀ i, (b i:F) = (t:F)*v i) :
    (t:WeakDivision.block P n)*pack v = WeakDivision.image P b := by
  unfold pack WeakDivision.image OrbitProjection.side WeakCheckpoint.repr
  simp only [map_sum,map_mul,map_pow,mul_sum,h]
  refine sum_congr rfl fun i _ => ?_
  simp [mul_assoc]

/--
id: F3721
from: [I0552, F3197, F3201, F3236, F3238, F3245, F3720, E03864, E03874]
keywords: [weak product, integer witness, composite denominator, prefix bound]

One lift under the original bound on b gives the field source an
integer quotient and retains its entire short convolution.
-/
theorem source [NeZero n] (a b z : Fin n → ℤ) (v : Fin n → F) (l : List ℕ)
    (good : ∀ q ∈ l, q.Prime ∧ IsUnit (WeakDivision.image q a))
    (nz : (l.prod:F) ≠ 0)
    (K T B : ℤ) (ht : 0 ≤ T) (ha : ∑ i, |a i| ≤ K)
    (hb : ∀ i, |b i| ≤ T) (hz : ∀ i, |z i| ≤ B)
    (room : K*T+(l.prod:ℤ)*B < (P:ℤ))
    (weak : WeakDivision.image P a * pack v = WeakDivision.image P z)
    (scale : ∀ i, (b i:F) = (l.prod:F)*v i) :
    ∃ y : Fin n → ℤ, (∀ i, b i = (l.prod:ℤ)*y i) ∧ conv a y = z ∧
      ∀ i, v i=(y i:F) := by
  have cc := certificate l.prod a b z (pack v) weak (packScale v b l.prod scale)
  have e (i) := WeakDivision.integer l.prod _ _ _ _ (hz i) (cost a b K T ht ha hb i) room (cc i)
  obtain ⟨y,hy,u⟩ := chain a b z l good e
  refine ⟨y,hy,u,fun i => mul_left_cancel₀ nz ?_⟩
  rw [←scale,hy,Int.cast_mul,Int.cast_natCast]

/--
id: F3722
from: [I0552, F3239, F3718, F3721, E03857, E03874]
keywords: [Akita, split direction, prime divisor, short signed difference]

Apply the two unit tests to the very same signed word.
-/
theorem joint [Fact q.Prime] (a : Fin (size d) → ℤ) (K : ℤ)
    (mod8 : ∃ t, q = 5+8*t) (hn : ¬q ∣ 2^(d+3)) (r : ZMod q) (hr : r^2 = -1)
    (ne : a ≠ 0) (ha : ∑ i, |a i| ≤ K) (large : K^2 < (q:ℤ))
    (cap : ∀ i, |a i| ≤ 4) :
    ∀ p ∈ [q,61], p.Prime ∧ IsUnit (WeakDivision.image p a) := by
  intro p h
  simp only [List.mem_cons,List.not_mem_nil,or_false] at h
  rcases h with rfl | rfl
  · exact ⟨Fact.out,PackedDivision.unit d a K mod8 hn r hr ne ha large⟩
  · exact ⟨by decide,small a ne cap⟩

/--
id: F3723
from: [I0552, F3660, F3721, E03857, E03864]
keywords: [adjusted numerator, signed component, bound before division]

This bound uses no integer premise for A, H or the energy.
-/
theorem before (x u t j r : ℤ) (hx : |x| ≤ u) (hj : |j| ≤ 30)
    (hr : 0 ≤ r ∧ r<t) :
    |x+t/2-r-t*j| ≤ u+31*t := by
  have ht : 0 ≤ t := by omega
  have b := mul_le_mul_of_nonneg_left hj ht
  have w : |t*j| ≤ t*30 := by rw [abs_mul,abs_of_nonneg ht]; exact b
  rw [abs_le] at hx w ⊢
  omega

/--
id: F3724
from: [I0552, F3721, F3723, E03864]
keywords: [two nearest quotients, signed ties, energy cap]

Recover both nearest-integer directions, including negative inputs.
-/
theorem after (x u t j r a : ℤ) (hx : |x| ≤ u) (hj : |j| ≤ 30)
    (hr : 0 ≤ r ∧ r<t) (eq : x+t/2-r-t*j = t*61*a) :
    let h := 61*a+j
    h = (x+t/2)/t ∧ a = (h+30)/61 ∧ |h| ≤ (u+t/2)/t := by
  let h := 61*a+j
  have pos : 0<t := by omega
  have rel : x+t/2 = t*h+r := by unfold h; linear_combination eq
  rw [abs_le] at hj
  refine ⟨?_,by omega,?_⟩
  · rw [rel,add_comm (t*h) r,Int.add_mul_ediv_left _ _ pos.ne',Int.ediv_eq_zero_of_lt hr.1 hr.2]
    simp [h]
  · rw [Int.le_ediv_iff_mul_le pos, mul_comm]
    change t*|h| ≤ _
    rw [show t*|h| = |t*h| by rw [abs_mul,abs_of_pos pos]]
    rw [abs_le] at hx ⊢
    omega

/--
id: F3725
from: [I0552, F3323, F3410, F3724, E03864]
keywords: [energy recovery, varying cap, sum of squares, signed direction]

The field energy of a full row lifts under its independent input bounds.
-/
theorem energy (x u j r a : Fin n → ℤ) (t : ℤ) (s : F)
    (hx : ∀ i, |x i| ≤ u i) (hj : ∀ i, |j i| ≤ 30)
    (hr : ∀ i, 0 ≤ r i ∧ r i<t)
    (eq : ∀ i, x i+t/2-r i-t*j i = t*61*a i)
    (room : (∑ i, ((u i+t/2)/t)^2) < (P:ℤ))
    (test : s = ((∑ i, (61*a i+j i)^2 : ℤ) : F)) :
    (s.val:ℤ) = ∑ i, (61*a i+j i)^2 := by
  exact CubicRead.energy (fun i => 61*a i+j i) (fun i => (u i+t/2)/t) s
    (fun i => (after _ _ _ _ _ _ (hx i) (hj i) (hr i) (eq i)).2.2) room test

end
end Akita.FactorDirection
