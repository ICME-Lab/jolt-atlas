import Akita.JointRemainder

/-! I0612. Additional query precision on a fixed prefix. -/
namespace Akita.QueryRadius
open Finset SquaredRadius WideDirection
open RegisteredRow (Point grid)
open RadiusLadder (valueAt initial before)
open DirectQuery (Head A eps)
open JointRemainder (rectangle pair)
open SharedDivisor (low)

abbrev budget : ℤ := 274341036032
abbrev upper : ℤ := 128*(budget*4097)^2
def radius (s c g : ℤ) := min 32767 (1024^2*511/(s*c*g))
def top : Point :=
  ⟨23,8388608,65536,before 8388608 65536,by decide,by decide,
    Or.inr ⟨by decide,by decide,by decide,rfl⟩,by decide⟩

/--
id: F4152
from: [I0612]
keywords: [clock scale, radius, query budget, signed word]

The mantissa need not divide the radius numerator. The clipped
radius preserves the budget and is at least eight times 128.
-/
theorem allocated (s c g : ℤ) (clock : 257 ≤ s ∧ s ≤ 511)
    (length : 1 ≤ c ∧ c ≤ 64) (gain : 1 ≤ g ∧ g ≤ 16) :
    1024 ≤ radius s c g ∧ radius s c g ≤ 32767 ∧
    65536*257 ≤ 512*s*radius s c g ∧ 512*s*radius s c g*c*g ≤ budget := by
  have sc := mul_le_mul clock.2 length.2 (by omega) (by decide)
  have hs : 0 < s*c*g := mul_pos (mul_pos (by omega) (by omega)) (by omega)
  have up : s*c*g ≤ 511*64*16 := mul_le_mul sc gain.2 (by omega) (by decide)
  have lo : 1024 ≤ radius s c g := le_min (by decide)
    ((Int.le_ediv_iff_mul_le hs).mpr (by omega))
  have hi := (Int.le_ediv_iff_mul_le hs).mp
    (show radius s c g ≤ 1024^2*511/(s*c*g) from min_le_right _ _)
  refine ⟨lo,min_le_left _ _,?_,?_⟩
  · have h := mul_le_mul clock.1 lo (by decide) (by omega)
    linarith only [h]
  · unfold budget
    linarith only [hi]

/--
id: F4153
from: [I0612, F3745]
keywords: [innovation, state budget, prefix length, contractive read]

Accept the live state budget at the actual gain and prefix.
Only M*c*g is needed to bound all 128 columns.
-/
theorem columns {I : Type*} [Fintype I] (x : Head) (M c g T : ℤ)
    (q : I → ℝ) (state : Fin 128 → I → ℝ) (key : DeltaEnergy.sq q ≤ 1)
    (cap : ∀ i, DeltaEnergy.sq (state i) ≤ T*(4096*(g:ℝ)+1/2)^2)
    (size : T ≤ c^2) (hm : 0 ≤ M) (hc : 1 ≤ c) (hg : 1 ≤ g)
    (allowance : M*c*g ≤ budget)
    (read : ∀ i, (x i : ℝ) = M*Readback.dot q (state i)) : energy x ≤ upper := by
  have h := LiveMoment.query (M:ℝ) q state (fun _ => T*(4096*(g:ℝ)+1/2)^2) key cap
  have eq : ((energy x:ℤ):ℝ) = ∑ i, ((M:ℝ)*Readback.dot q (state i))^2 := by
    unfold energy
    push_cast
    simp_rw [read]
  have am : 0 ≤ (M:ℝ) := by exact_mod_cast hm
  have ag : 1 ≤ (g:ℝ) := by exact_mod_cast hg
  have ac : 1 ≤ (c:ℝ) := by exact_mod_cast hc
  have lim : (M:ℝ)*c*g ≤ budget := by exact_mod_cast allowance
  have ct : (T:ℝ) ≤ (c:ℝ)^2 := by exact_mod_cast size
  have bound : (M:ℝ)^2 * (T*(4096*(g:ℝ)+1/2)^2) ≤ ((budget:ℝ)*4097)^2 := by
    calc
      _ ≤ (M:ℝ)^2 * ((c:ℝ)^2*(4096*(g:ℝ)+1/2)^2) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right ct (sq_nonneg _)) (sq_nonneg _)
      _ = ((M:ℝ)*c*(4096*g+1/2))^2 := by ring
      _ ≤ _ := by
        apply pow_le_pow_left₀ (by positivity)
        calc
          _ ≤ (M:ℝ)*c*(4097*g) := mul_le_mul_of_nonneg_left (by linarith only [ag]) (by positivity)
          _ = (M:ℝ)*c*g*4097 := by ring
          _ ≤ _ := mul_le_mul_of_nonneg_right lim (by norm_num)
  have u : ((energy x:ℤ):ℝ) ≤ (upper:ℝ) := by
    rw [eq]
    apply h.trans
    rw [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul]
    unfold upper
    push_cast
    linarith only [bound]
  exact_mod_cast u

/--
id: F4154
from: [I0612, F4087]
keywords: [stabilizer, energy, lower scale, terminal bracket, radius]

All admitted read energies, including zero, have an internal crossing
with exponent at most 23. The upper bound includes rounding of epsilon.
-/
theorem bracket (x : Head) (M c g : ℤ) (hm : 65536*257 ≤ M) (hc : 1 ≤ c)
    (hg : 1 ≤ g) (allowance : M*c*g ≤ budget) (cap : energy x ≤ upper) :
    (∀ i, |x i| < 2^54) ∧ 0 < eps M g ∧
    0 < level x (eps M g) A 65536 ∧ level x (eps M g) A top.d ≤ 0 := by
  have small : M ≤ M*g := by nlinarith
  have big : M*g ≤ M*c*g := mul_le_mul_of_nonneg_right (by nlinarith) (by omega)
  have l := pow_le_pow_left₀ (by decide)
    (show 128*1024*(65536*257) ≤ 128*1024*g*M by linarith only [hm,small]) 2
  have b := pow_le_pow_left₀ (show 0 ≤ 128*1024*g*M by linarith only [hm,small])
    (show 128*1024*g*M ≤ 128*1024*budget by linarith only [big,allowance]) 2
  have low : 65536^2*(4*A+128) < 4*eps M g := by unfold eps A; omega
  have hi : upper+eps M g < (2^39)^2*A := by
    unfold budget at b
    unfold eps upper A budget
    omega
  have non : 0 ≤ energy x := sum_nonneg fun _ _ => sq_nonneg _
  refine ⟨?_,by unfold A at low; omega,?_,?_⟩
  · intro i
    have e : (x i)^2 ≤ energy x :=
      single_le_sum (f:=fun j => (x j)^2) (fun j _ => sq_nonneg _) (mem_univ i)
    by_contra! bad
    have k := pow_le_pow_left₀ (by decide) bad 2
    rw [sq_abs] at k
    unfold upper budget at cap
    omega
  · have d := loss x 65536 (by decide)
    norm_num only [Nat.cast_ofNat] at d
    unfold level score
    linarith only [non,d,low]
  · rw [show top.d = 2^39 by decide]
    have p : 0 ≤ energy (err x (SquaredRadius.round x (2^39)) (2^39)) :=
      sum_nonneg fun _ _ => sq_nonneg _
    unfold level score
    linarith only [hi,cap,p]

/--
id: F4155
from: [I0612, F3509, F3511, F4016]
keywords: [twenty-three-bit digit, denominator, dyadic slot, trim]

Conversely any grid point in the bracket is internal with an
upper digit of at most twenty-three bits.
-/
theorem pieces (p : Point) (lo : 65536 < p.d) (hi : p.d ≤ 2^39) :
    0 < p.k ∧ p.k ≤ 23 ∧ 1 ≤ p.c ∧ p.c ≤ 65536 ∧ 2 ≤ p.m ∧ p.m ≤ 8388608 := by
  have g := grid p
  rcases p.band with ⟨e,_,_⟩|⟨u,v,w,_⟩
  · omega
  have a := (RadiusLadder.start _ u).1
  have b := RadiusLadder.gap _ _ u ⟨v,w⟩
  dsimp only at b
  have d : p.d = valueAt p.m p.c := rfl
  have pos : 0 < p.k := by
    by_contra! bad
    have e := p.exp
    rw [show p.k = 0 by omega,pow_zero] at e
    omega
  have up : p.k ≤ 23 := by
    by_contra! bad
    have z : (2:ℤ)^24 ≤ p.m := by
      rw [p.exp]
      exact pow_le_pow_right₀ (by decide) bad
    omega
  have m : p.m ≤ (2:ℤ)^23 := by rw [p.exp];exact pow_le_pow_right₀ (by decide) up
  omega

/--
id: F4156
from: [I0612, F4016, F4095, F4104, F4105, F4110, F4154, F4155]
keywords: [direct query, completeness, soundness, no overflow, normalized head]

An admitted query has a certificate. Every certificate bound to that
query, squared radius and stabilizer forces its unique point and
direction. The output has no signed-word exceptions.
-/
theorem direct (x : Head) (M c g : ℤ) (hm : 65536*257 ≤ M) (hc : 1 ≤ c)
    (hg : 1 ≤ g) (allowance : M*c*g ≤ budget) (cap : energy x ≤ upper) :
    ∃ a : Certificate 128, a.x = x ∧ a.E = eps M g ∧ a.A = A ∧
      ∀ r : Certificate 128, r.x = x → r.E = eps M g → r.A = A →
        r.p.d = a.p.d ∧ r.h = a.h ∧ 65536 < r.p.d ∧ r.p.d ≤ 2^39 ∧
        0 < r.p.k ∧ r.p.k ≤ 23 ∧ (SparseDirection.support r.h).card = 0 := by
  obtain ⟨mag,e,b,t⟩ := bracket x M c g hm hc hg allowance cap
  obtain ⟨a,ax,ae,aa,bd⟩ := DirectionExists.complete x _ _ (by decide)
    (fun i => (mag i).le.trans (by decide)) e (by decide : 0 < A) (by decide) top t
  refine ⟨a,ax,ae,aa,?_⟩
  intro r hx he ha
  obtain ⟨eq,same⟩ := WideDirection.unique r a (hx.trans ax.symm)
    (ha.trans aa.symm) (he.trans ae.symm)
  have g := grid r.p
  have u := exactDirection r
  have pass := u.2.2.2.2.1
  have gt : 65536 < r.p.d := by
    by_contra! small
    rw [hx,he,ha,show r.p.d = 65536 by omega] at pass
    exact (not_lt_of_ge pass) b
  have mx : r.p.d ≤ 2^39 := by rw [eq]; exact bd.trans_eq (by decide : top.d = 2^39)
  have piece := pieces r.p gt mx
  have ok : score r.x r.h r.E r.A r.p.d ≤ 0 := by rw [← u.1];exact pass
  exact ⟨eq,same,gt,mx,piece.1,piece.2.1,
    (SparseDirection.ceilings _ _ _ _ _ r.stabilizer (by omega) u.1 ok).2.2
      (by rw [ha];decide)⟩

/--
id: F4157
from: [I0612, F4155]
keywords: [word width, recurrent direction, high index, break point]

Every admitted direct-query point has the required two factors.
K is one whenever the upper word already fits.
-/
theorem factors (p : Point) (lo : 65536 < p.d) (hi : p.d ≤ 2^39) :
    ∃ B K : ℤ, 0 < B ∧ B ≤ 65536 ∧ 0 < K ∧ K ≤ 128 ∧ p.m = B*K ∧
      (p.k ≤ 16 → K = 1) := by
  obtain ⟨_,lim,_,_,lowM,_⟩ := pieces p lo hi
  by_cases short : p.k ≤ 16
  · have sm : p.m ≤ (2:ℤ)^16 := by rw [p.exp];exact pow_le_pow_right₀ (by decide) short
    exact ⟨p.m,1,by omega,by omega,by decide,by decide,(mul_one _).symm,fun _ => rfl⟩
  have top : (2:ℤ)^(p.k-16) ≤ 2^7 := pow_le_pow_right₀ (by decide) (by omega)
  refine ⟨65536,2^(p.k-16),by decide,by decide,by positivity,by omega,?_,by omega⟩
  rw [p.exp,show (65536:ℤ) = 2^16 by decide,← pow_add,Nat.add_sub_of_le (by omega)]

/--
id: F4158
from: [I0612, F4116, F4155, F4157]
keywords: [virtual query, prime innovation, joint index, exact remainder coverage]

One table of size 65536 suffices across all read points if the two
local digit bounds are also checked. This is integer coverage, with
separate obligations to authenticate the digits and derive both lows.
-/
theorem cover (p : Point) (lo : 65536 < p.d) (hi : p.d ≤ 2^39)
    (C : ℤ) (hc : 0 < C ∧ C ≤ 65536) :
    ∃ B K : ℤ, 0 < B ∧ B ≤ 65536 ∧ 0 < 512*K ∧ 512*K ≤ 65536 ∧
      ∀ r s, pair B K C p.c r s ↔ low (65536+C*511) r ∧ low p.d s := by
  obtain ⟨B,K,pos,size,hk,lim,eq,_⟩ := factors p lo hi
  have h := pieces p lo hi
  refine ⟨B,K,pos,size,by omega,by omega,fun r s => ?_⟩
  rw [rectangle _ _ _ _ _ _ pos hk hc ⟨by omega,by omega⟩,
    ← eq,Point.d,RadiusLadder.valueAt,mul_comm p.c]

end Akita.QueryRadius
