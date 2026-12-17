import Akita.WeightedBand
import Akita.TripleLayout

/-! I0557. Spend an extra stationary bit on a fixed digit ratio. -/
namespace Akita.RaisedClock
open Finset WeakCheckpoint SharedDivisor TripleLayout
noncomputable section
variable {n q d : ℕ}
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

/--
id: F3755
from: [I0557, F3714, E03894]
keywords: [fixed point, stationary bit, multilinear evaluation, linear recomposition]

One fixed point serves every column with this ratio, including
an arbitrary linear combination after projecting the other coordinates.
-/
theorem raised {K I : Type*} [Field K] (s : Finset I) (u v w : I → K)
    (c : K) (h : 1+c ≠ 0) :
    (1+c) * ∑ i ∈ s, u i * face (v i) (w i) (c/(1+c)) =
      ∑ i ∈ s, u i * (v i+c*w i) := by
  rw [mul_sum]
  refine sum_congr rfl fun i _ => ?_
  unfold face
  field_simp
  ring

/--
id: F3756
from: [I0557, F3712, F3755, E03894]
keywords: [bit transpose, common point, two polynomials, stationary bit]

A transposed logical bit can be evaluated outside the two physical columns.
-/
theorem flat {K : Type*} [Field K] (x y z r c t : K) (h : 1+c ≠ 0) :
    (1+c) * face (face x z (c/(1+c))) (face y r (c/(1+c))) t =
      face x y t + c * face z r t := by
  unfold face
  field_simp
  ring

/--
id: F3757
from: [I0557, F1749, F3605, F3734, E03915]
keywords: [wide upper, remainder, independent rounding, 512 slots]

Full coverage by two lows and one pair of upper indices.
-/
theorem cover (x y C T : ℤ) (c : 0<C ∧ C≤65536) (t : 0<T ∧ T≤65536) :
    (IntervalStride.enc 65536 511 C x ∧ IntervalStride.enc 65536 127 T y) ↔
    low (65536+511*C) x ∧ low (65536+127*T) y := by
  rw [IntervalStride.image _ _ _ x (by decide) c,IntervalStride.image _ _ _ y (by decide) t,
    mul_comm C,mul_comm T]

/--
id: F3758
from: [I0557, F3735, F3736, E03909]
keywords: [innovation, wide clock, effective drive, rounding error]

The larger prime still admits a half-unit interpreted perturbation.
-/
theorem allowance (D r M u m : ℝ) (law : r^2*D=2^23) (hr : 0<r)
    (hM : 16842752≤M) (hi : D≤2^25) (near : |m-D*u|≤D/2) :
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
id: F3759
from: [I0557, F3735, E03909, E03917]
keywords: [prime table, step size, scaled innovation, gate]

Uniform lower bounds for the interpretable scale and its product with D.
-/
theorem scale (D r : ℝ) (h : 26213917≤D ∧ D≤33420000) (hr : 0<r)
    (law : r^2*D=2^23) : 1/2 ≤ r ∧ 14800000 ≤ r*D := by
  have v := mul_le_mul_of_nonneg_left h.2 (sq_nonneg r)
  have e := congrArg (fun z : ℝ => z*D) law
  have pos := mul_pos hr (show 0 < D by linarith)
  constructor
  · nlinarith only [hr,v,law]
  · nlinarith only [pos,h.1,e]

/--
id: F3760
from: [I0557, F3738, F3747, F3759, E03915, E03916]
keywords: [signed magnitude, quotient, integer input, gain]

Use X as a live single-channel bound before either read. Both gains
admit the same radix, at distinct source precisions.
-/
theorem sizes (m l D r g X : ℝ) (u y : ℤ) (choice : g=8 ∨ g=16)
    (x : X=64*(4096*g+1/2)) (h : 26213917≤D ∧ D≤33420000)
    (hr : 0<r) (law : r^2*D=2^23) (pre : |r*m| ≤ (X+4096*g)*(511*65536))
    (post : |l| ≤ X*(511*65536)) (hu : |m-D*u| ≤ D/2)
    (hy : |l-8380861*y| ≤ 8380861/2) :
    (|m| ≤ 286000000000000 ∧ |l| ≤ 286000000000000) ∧
    ((g=8 → |u|≤8386559 ∧ |y|≤8386559) ∧ (|u|≤16775167 ∧ |y|≤16775167)) := by
  obtain ⟨low,step⟩ := scale _ _ h hr law
  have um : |r*D*u| ≤ (X+4096*g)*(511*65536)+r*D/2 := by
    rw [show r*D*u=r*m-r*(m-D*u) by ring]
    apply (abs_sub _ _).trans
    rw [abs_mul r (m-D*u),abs_of_pos hr]
    linarith only [pre,mul_le_mul_of_nonneg_left hu hr.le]
  rw [abs_mul, abs_of_pos (show 0<r*D by linarith)] at um
  have ym : |8380861*(y:ℝ)| ≤ X*(511*65536)+8380861/2 := by
    rw [show 8380861*(y:ℝ)=l-(l-8380861*y) by ring]
    exact (abs_sub _ _).trans (add_le_add post hy)
  rw [abs_mul, abs_of_pos (by norm_num : (0:ℝ)<8380861)] at ym
  rw [abs_mul, abs_of_pos hr] at pre
  have upper (A : ℝ) (ok : (X+4096*g)*(511*65536) ≤ (A-1/2)*14800000)
      (pa : 1≤A) : |(u:ℝ)| ≤ A := by
    apply le_of_mul_le_mul_left _ (show 0<r*D by linarith)
    linarith only [um,ok,mul_le_mul_of_nonneg_left step (show 0≤A-1/2 by linarith)]
  have hi : g≤16 := by rcases choice with t|t <;> linarith
  refine ⟨⟨?_,by linarith⟩,⟨?_,?_⟩⟩
  · linarith only [mul_le_mul_of_nonneg_right low (abs_nonneg m),x,pre,hi]
  · intro hg
    have a := upper 8386559 (by linarith) (by norm_num)
    have b : |(y:ℝ)| ≤ 8386559 := by linarith
    exact_mod_cast And.intro a b
  · have a := upper 16775167 (by linarith) (by norm_num)
    have b : |(y:ℝ)| ≤ 16775167 := by linarith
    exact_mod_cast And.intro a b

/--
id: F3761
from: [I0557, F3739, F3760, E03916]
keywords: [signed source, honest coding, radix 4096, high digit]

Use H=2048 or 4096. The bound is symmetric about zero.
-/
theorem digits (v H : ℤ) (cap : |v|≤4096*H-2049) :
    ∃ a b : ℤ, (-2048≤a ∧ a<2048) ∧ (-H≤b ∧ b<H) ∧ v=a+4096*b := by
  rw [abs_le] at cap
  exact ⟨(v+2048)%4096-2048,(v+2048)/4096,by omega,by omega,by omega⟩

private theorem combine (v w : Fin n → F) :
    pack (fun i => v i+4096*w i) = pack v+4096*pack w := by
  unfold pack WeakDivision.image OrbitProjection.side WeakCheckpoint.repr
  simp only [map_sum,map_mul,map_pow,Int.cast_natCast,ZMod.natCast_zmod_val,
    add_mul,mul_assoc,sum_add_distrib,mul_sum,map_add,map_ofNat]

/--
id: F3762
from: [I0557, F3242, F3257, F3740, F3761, E03915]
keywords: [aligned words, weak product, signed digits, noncanonical representation]

Only the recombined code needs to be recovered. The multiplier is
common to the two source digits in this carrier word.
-/
theorem aligned (v w : Fin n → F) (s t : Fin n → ℤ) (a : WeakDivision.block P n)
    (hs : ∀ i, |s i|≤134479359) (ht : ∀ i, |t i|≤134479359)
    (e : a*pack v=WeakDivision.image P s) (f : a*pack w=WeakDivision.image P t) :
    ∃ z : Fin n → ℤ, a*pack (fun i => v i+4096*w i)=WeakDivision.image P z ∧
      ∀ i, |z i|≤4097*134479359 := by
  have h := PackedDivision.compose univ ![1,4096] ![pack v,pack w] ![s,t] a
    134479359 4097 (by decide) (by simp [Fin.sum_univ_two])
    (by intro j _; fin_cases j; exact hs; exact ht)
    (by intro j _; fin_cases j; exact e; exact f)
  refine ⟨_,?_,h.2⟩
  rw [combine]
  simpa [Fin.sum_univ_two] using h.1

/--
id: F3763
from: [I0557, F3239, F3293, F3294, F3721, F3741, F3757, F3760, F3762, E03917]
keywords: [prime numerator, quotient guard, nearest division, causal orbit, Akita]

Apply after all prefix values contributing to the mathematical
numerator have been identified. Every site uses the same prime.
-/
theorem recover [Fact q.Prime] (a z N R : Fin (size d) → ℤ) (v : Fin (size d) → F)
    (mod8 : ∃ t, q = 5+8*t) (hn : ¬q ∣ 2^(d+3)) (r : ZMod q) (hr : r^2 = -1)
    (lo : 102^2<q) (hi : q≤33420000) (nz : (q:F) ≠ 0)
    (ne : a ≠ 0) (ha : ∑ i, |a i|≤102) (hz : ∀ i, |z i|≤4097*134479359)
    (hm : ∀ i, |N i|≤286000000000000) (bound : ∀ i, low q (R i))
    (weak : WeakDivision.image P a*pack v=WeakDivision.image P z)
    (test : ∀ i, ((N i+(q:ℤ)/2-R i:ℤ):F)=(q:F)*v i) :
    ∀ i, v i=(((N i+(q:ℤ)/2)/(q:ℤ):ℤ):F) := by
  have u := PackedDivision.unit d a 102 mod8 hn r hr ne ha (by exact_mod_cast lo)
  have hq : (q:ℤ)≤33420000 := by exact_mod_cast hi
  have room : 102*(286000000000000+33420000)+(q:ℤ)*(4097*134479359)<(P:ℤ) := by
    unfold P
    omega
  have pos : 0<(q:ℤ) := by omega
  have hb (i) : |N i+(q:ℤ)/2-R i|≤286000000000000+33420000 := by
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
end Akita.RaisedClock
