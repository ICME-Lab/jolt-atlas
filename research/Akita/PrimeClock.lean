import Akita.FactorDirection
import Akita.PairClock

/-! I0554. A prime divisor and integer input scale on the live clock. -/
namespace Akita.PrimeClock
open Finset WeakCheckpoint SharedDivisor
noncomputable section
variable {n q d : ℕ}
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

/--
id: F3734
from: [I0554, F1749, F3605, E03890]
keywords: [independent decisions, two upper bytes, affine stride, exact coverage]

The two biased remainders need no exceptional positions.
-/
theorem cover (x y C T : ℤ) (c : 0<C ∧ C≤65536) (t : 0<T ∧ T≤65536) :
    (IntervalStride.enc 65536 255 C x ∧ IntervalStride.enc 65536 127 T y) ↔
    low (65536+255*C) x ∧ low (65536+127*T) y := by
  rw [IntervalStride.image _ _ _ x (by decide) c,IntervalStride.image _ _ _ y (by decide) t,
    mul_comm C,mul_comm T]

/--
id: F3735
from: [I0554, F3436, F3448, E03890, E03892]
keywords: [effective gate, scaled direction, feedback, rational divisor]

The drive scaling is contractive. The current write is unchanged
when interpreted using the effective drive and feedback amount.
-/
theorem effective (a p D h r M k u : ℝ) (hp : 0<p) (hd : D*a=p)
    (law : r^2*D=2^23) (ok : 512*h^2≤D) :
    (r*h/128)^2 = 512*a*h^2/p ∧ (r*h/128)^2 ≤ 1 ∧
    128*(512*k*u)/M = (r*k/128)*(r*D*u/M) := by
  refine ⟨?_,?_,PairClock.update 128 M 512 k u r D (by norm_num) (by norm_num at law ⊢; exact law)⟩
  · rw [eq_div_iff hp.ne',←hd]
    linear_combination a*h^2/16384*law
  · have v := mul_le_mul_of_nonneg_left ok (sq_nonneg r)
    linarith only [v,law]

/--
id: F3736
from: [I0554, F3438, F3452, F3735, E03892]
keywords: [nearest innovation, scaled amount, half-unit bound, causal feedback]

This is the error in the effective update units.
-/
theorem allowance (D r M u m : ℝ) (law : r^2*D=2^23) (hr : 0<r)
    (hM : 16842752≤M) (hi : D≤2^24) (near : |m-D*u|≤D/2) :
    |r*m/M-r*D*u/M| ≤ 1/2 := by
  have x : (r*D)^2 ≤ (16842752:ℝ)^2 := by
    have e := congrArg (fun v : ℝ => v*D) law
    dsimp at e
    linarith only [hi,e]
  have z : r*D ≤ 16842752 := by nlinarith only [x]
  have pos : 0<M := by linarith
  rw [←sub_div,show r*m-r*D*u=r*(m-D*u) by ring,abs_div,abs_mul,
    abs_of_pos hr,abs_of_pos pos,div_le_iff₀ pos]
  linarith only [z,hM,mul_le_mul_of_nonneg_left near hr.le]

/--
id: F3737
from: [I0554, F3438, F3735, E03892, E03893]
keywords: [raw numerator, interpreted numerator, pre-lift envelope, multiplier]

Large numerator scales also force a larger key multiplier.
-/
theorem before (a : ℤ) (D r m : ℝ) (ha : 1≤a ∧ a≤128)
    (hr : 0<r) (law : r^2*D=2^23) (hd : 0<D) (size' : D*a≤2^24)
    (bound : |r*m| ≤ 6400000*2^25) :
    |(a:ℝ)*m| ≤ 128*6400000*2^25 := by
  have aa : (1:ℝ) ≤ a := by exact_mod_cast ha.1
  have top : (a:ℝ) ≤ 128 := by exact_mod_cast ha.2
  have c : (a:ℝ) ≤ 128*r := by
    by_cases e : a=1
    · subst a
      norm_num at size' ⊢
      have h := mul_le_mul_of_nonneg_left size' (sq_nonneg r)
      nlinarith only [h,law,hr]
    · have l : (2:ℝ) ≤ a := by exact_mod_cast (show 2≤a by omega)
      have high : D ≤ 2^23 := by linarith [mul_le_mul_of_nonneg_left l hd.le]
      have z := mul_le_mul_of_nonneg_left high (sq_nonneg r)
      nlinarith only [z,law,hr,top]
  rw [abs_mul,abs_of_pos hr] at bound
  rw [abs_mul,abs_of_pos (show 0<(a:ℝ) by linarith)]
  linarith only [mul_le_mul_of_nonneg_right c (abs_nonneg m),bound]

/--
id: F3738
from: [I0554, F3438, F3736, E03893]
keywords: [honest quotient, minimum denominator, innovation, post-write query]

A uniform interpreted step of at least 2²⁰ gives a common signed
code limit. The query can use its own divisor as the step.
-/
theorem honest (D r m : ℝ) (u : ℤ) (hr : 0<r) (step : 2^20≤r*D)
    (bound : |r*m| ≤ 6400000*2^25) (near : |m-D*u|≤D/2) :
    |u| ≤ 204800000 := by
  have t : |r*D*u| ≤ 6400000*2^25+r*D/2 := by
    rw [show r*D*u=r*m-r*(m-D*u) by ring]
    apply (abs_sub _ _).trans
    rw [abs_mul r (m-D*u),abs_of_pos hr]
    linarith only [bound,mul_le_mul_of_nonneg_left near hr.le]
  rw [abs_mul,abs_of_pos (show 0<r*D by linarith)] at t
  by_contra! bad
  have e : (204800001:ℝ) ≤ |(u:ℝ)| := by
    exact_mod_cast (show 204800001≤|u| by omega)
  linarith only [step,t,mul_le_mul_of_nonneg_left e (show 0≤r*D by linarith)]

/--
id: F3739
from: [I0554, F3738, E03893]
keywords: [signed source, nonbinary radix, integer digits]

Two balanced short sources reach the entire interval.
-/
theorem digits (u : ℤ) (small : |u|≤204800000) :
    ∃ x y : ℤ, (-3200≤x ∧ x<3200) ∧ (-32768≤y ∧ y<32768) ∧ u=x+6400*y := by
  rw [abs_le] at small
  exact ⟨(u+3200)%6400-3200,(u+3200)/6400,by omega,by omega,by omega⟩

private theorem combine (v w : Fin n → F) :
    pack (fun i => v i+6400*w i) = pack v+6400*pack w := by
  unfold pack WeakDivision.image OrbitProjection.side WeakCheckpoint.repr
  simp only [map_sum,map_mul,map_pow,Int.cast_natCast,ZMod.natCast_zmod_val,
    add_mul,mul_assoc,sum_add_distrib,mul_sum,map_add,map_ofNat]

/--
id: F3740
from: [I0554, F3242, F3257, F3739, E03893]
keywords: [aligned words, weak product, signed digits, noncanonical representation]

Only the recombined code needs to be recovered. The multiplier is
common to the two source digits in this carrier word.
-/
theorem aligned (v w : Fin n → F) (s t : Fin n → ℤ) (a : WeakDivision.block P n)
    (hs : ∀ i, |s i|≤137000000) (ht : ∀ i, |t i|≤137000000)
    (e : a*pack v=WeakDivision.image P s) (f : a*pack w=WeakDivision.image P t) :
    ∃ z : Fin n → ℤ, a*pack (fun i => v i+6400*w i)=WeakDivision.image P z ∧
      ∀ i, |z i|≤6401*137000000 := by
  have h := PackedDivision.compose univ ![1,6400] ![pack v,pack w] ![s,t] a
    137000000 6401 (by decide) (by simp [Fin.sum_univ_two])
    (by intro j _; fin_cases j; exact hs; exact ht)
    (by intro j _; fin_cases j; exact e; exact f)
  refine ⟨_,?_,h.2⟩
  rw [combine]
  simpa [Fin.sum_univ_two] using h.1

/--
id: F3741
from: [I0554, F3239, F3293, F3294, F3721, F3734, F3737, F3740, E03893]
keywords: [prime numerator, quotient guard, nearest division, causal orbit, Akita]

Apply after all prefix values contributing to the mathematical
numerator have been identified. Every site uses the same prime.
-/
theorem recover [Fact q.Prime] (a z N R : Fin (size d) → ℤ) (v : Fin (size d) → F)
    (mod8 : ∃ t, q = 5+8*t) (hn : ¬q ∣ 2^(d+3)) (r : ZMod q) (hr : r^2 = -1)
    (lo : 102^2<q) (hi : q≤2^24) (nz : (q:F) ≠ 0)
    (ne : a ≠ 0) (ha : ∑ i, |a i|≤102) (hz : ∀ i, |z i|≤6401*137000000)
    (hm : ∀ i, |N i|≤128*6400000*2^25) (bound : ∀ i, low q (R i))
    (weak : WeakDivision.image P a*pack v=WeakDivision.image P z)
    (test : ∀ i, ((N i+(q:ℤ)/2-R i:ℤ):F)=(q:F)*v i) :
    ∀ i, v i=(((N i+(q:ℤ)/2)/(q:ℤ):ℤ):F) := by
  have u := PackedDivision.unit d a 102 mod8 hn r hr ne ha (by exact_mod_cast lo)
  have hq : (q:ℤ)≤2^24 := by exact_mod_cast hi
  have room : 102*(128*6400000*2^25+2^24)+(q:ℤ)*(6401*137000000)<(P:ℤ) := by
    unfold P
    omega
  have pos : 0<(q:ℤ) := by omega
  have hb (i) : |N i+(q:ℤ)/2-R i|≤128*6400000*2^25+2^24 := by
    have h := abs_le.mp (hm i)
    obtain ⟨l,k⟩ := bound i
    rw [abs_le]
    omega
  obtain ⟨y,hy,_,fy⟩ := FactorDirection.source a (fun i => N i+(q:ℤ)/2-R i) z v [q]
    (by simpa using And.intro (Fact.out : Nat.Prime q) u) (by simpa using nz)
    102 _ _ (by decide) ha hb hz (by simpa using room) weak (by simpa using test)
  intro i
  have b : N i+(q:ℤ)/2=(q:ℤ)*y i+R i := by
    simpa [sub_eq_iff_eq_add] using hy i
  rw [fy,b,add_comm _ (R i),Int.add_mul_ediv_left _ _ pos.ne',
    Int.ediv_eq_zero_of_lt (bound i).1 (bound i).2,zero_add]

end
end Akita.PrimeClock
