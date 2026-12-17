import Akita.WindowEnvelope
import Akita.RaisedClock
import Akita.QueryRadius

/-! I0623. Use a shorter lifetime to raise the direction radius.
The state comparison does not need contraction over whole bands. -/
namespace Akita.KeyWindow
open Finset Readback WindowEnvelope
noncomputable section
variable {I : Type*} [Fintype I]

/--
id: F4253
from: [I0623, E04450]
keywords: [key radius, finite visibility, exponent shift, divisibility]

The live coefficient remains integral after every supported exponent shift.
Scaling both directions by S offsets exactly the new update weight.
-/
theorem clock (S W d : ℕ) (choice : S=1 ∧ W=9 ∨ S=2 ∧ W=7 ∨ S=4 ∧ W=5)
    (live : d ≤ W) : 5 ≤ W ∧ 2^d * 2^(W-d) = (2:ℕ)^W ∧ S^2 * 2^W = 512 := by
  rw [← pow_add,Nat.add_sub_of_le live]
  rcases choice with (⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩) <;> decide

/--
id: F4254
from: [I0623, F4253, F3735]
keywords: [bank scaling, rational innovation, raw read, effective key]

One bank entry contributes the same state update, input feedback and
post-write read at the new scale. M is the clock in units of 65536.
-/
theorem scalar (S C D r M R K Q P U : ℝ) (hS : 0 < S) (hM : 0 < M)
    (hR : 0 < R) (weight : S^2*C=512) (law : r^2*D=2^23) :
    let key := r*K/(128*S)
    let live := 128*S*P/M
    key*live = r*(K*P)/M ∧ 128*S*(P+C*K*U)/M = live+key*(r*D*U/M) ∧
    (M*R/128)*(Q/(S*R))*live = Q*P := by
  dsimp
  refine ⟨by field_simp,?_,by field_simp⟩
  field_simp
  linear_combination 16384 * K * U * weight - K * U * law

/--
id: F4255
from: [I0623, F2863, F3735, F4254]
keywords: [scaled key, Euclidean norm, gate bound, direction]

A key inside the enlarged ball remains contractive in interpreted units.
-/
theorem direction (K : I → ℝ) (S h D r : ℝ) (hs : 0<S)
    (gate : 512*h^2 ≤ D) (law : r^2*D=2^23)
    (cap : DeltaEnergy.sq K ≤ (S*h)^2) :
    DeltaEnergy.sq (fun i => r*K i/(128*S)) ≤ 1 ∧ (r*h/128)^2 ≤ 1 := by
  have b := mul_le_mul_of_nonneg_left gate (sq_nonneg r)
  have t : (r*h/128)^2 ≤ 1 := by linarith only [b,law]
  refine ⟨?_,t⟩
  rw [show (fun i => r*K i/(128*S)) = DeltaEnergy.scale (r/(128*S)) K by
    funext i; simp only [DeltaEnergy.scale]; ring, scaled]
  apply (mul_le_mul_of_nonneg_left cap (sq_nonneg _)).trans
  rw [← mul_pow, show r/(128*S)*(S*h) = r*h/128 by field_simp]
  exact t

/--
id: F4256
from: [I0623, F2863, F2864, F2694, F2867]
keywords: [unexpired comparison, deleted prefix, pre-write bound, live state]

The same argument applies to a pre-write or post-write comparison.
It uses only the realized unit-drive energy and the discrepancy.
-/
theorem live (x y : I → ℝ) (g A t : ℝ) (hg : 1 ≤ g ∧ g ≤ 16) (ht : t ≤ 4096)
    (room : 0 ≤ A ∧ A ≤ 150000) (paid : DeltaEnergy.sq y ≤ (4097*g)^2*t)
    (dev : DeltaEnergy.sq (x-y) ≤ (3*A)^2) :
    DeltaEnergy.sq x ≤ 4646000^2 := by
  have hi := pow_le_pow_left₀ (show 0 ≤ 4097*g by linarith [hg.1])
    (show 4097*g ≤ 4097*16 by linarith [hg.2]) 2
  have price : DeltaEnergy.sq y ≤ 4195328^2 := by
    linarith only [paid,hi,mul_le_mul_of_nonneg_left ht (sq_nonneg (4097*g))]
  have rev : DeltaEnergy.sq (y-x) ≤ (3*A)^2 := by
    rwa [show y-x=-(x-y) by abel,show DeltaEnergy.sq (-(x-y))=
        DeltaEnergy.sq (x-y) by simp only [DeltaEnergy.sq,Pi.neg_apply,neg_sq]]
  have total := DeltaForgetting.triangle _ _ _ _ (by norm_num) (by linarith [room.1]) price rev
  rw [sub_sub_cancel] at total
  exact total.trans (pow_le_pow_left₀ (by linarith [room.1]) (by linarith [room.2]) 2)

/--
id: F4257
from: [I0623, F2863, F2864, F4256]
keywords: [pre-write bound, causal comparison, deletion, gain, prior innovation]

The state estimate is available before checking the current quotient.
-/
theorem prior (x r t : I → ℝ) (g T A B a : ℝ) (hg : 1 ≤ g ∧ g ≤ 16)
    (ht : T ≤ 4095) (ha : 0 ≤ a ∧ a ≤ 1) (old : good x r g A T)
    (hA : 0 ≤ A) (room : 0 ≤ B ∧ B ≤ 150000)
    (hr : DeltaEnergy.sq r ≤ A^2) (hb : DeltaEnergy.sq t ≤ B^2)
    (jump : (t=DeltaEnergy.scale a r ∧ a*A ≤ B) ∨ 2*a*A ≤ B) :
    DeltaEnergy.sq (DeltaEnergy.scale a x-t) ≤ 4646000^2 := by
  obtain ⟨y,paid,dev⟩ := old
  have h := pre x r y t a A B ha.1 hA room.1 dev hr hb jump
  apply live _ _ g B T hg (by linarith) room _ h
  rw [scaled]
  exact (mul_le_of_le_one_left (sum_nonneg fun _ _ => sq_nonneg _)
    (show a^2 ≤ 1 by nlinarith [ha.1,ha.2])).trans paid

/--
id: F4258
from: [I0623, F2865, F3759, F4257]
keywords: [innovation numerator, prime ceiling, causal bound, scalar read]

The pre-write state suffices to bound the unscaled integer numerator.
The quotient is still unknown at this step.
-/
theorem numerator (x k : I → ℝ) (D r M v m : ℝ)
    (hd : 26213917≤D ∧ D≤33420000) (hr : 0<r) (law : r^2*D=2^23)
    (state : DeltaEnergy.sq x ≤ 4646000^2) (hk : DeltaEnergy.sq k ≤ 1)
    (hv : |v| ≤ 65536) (clock : 16842752 ≤ M ∧ M ≤ 33488896)
    (eq : r*m = M*(v-dot k x)) :
    |m| ≤ 316000000000000 := by
  have rad := (RaisedClock.scale D r hd hr law).1
  have z := (WindowEnvelope.direction k x hk).trans state
  have lim : |dot k x| ≤ 4646000 := by rw [abs_le]; constructor <;> nlinarith
  have bound : |v-dot k x| ≤ 65536+4646000 := (abs_sub ..).trans (add_le_add hv lim)
  have f := congrArg abs eq
  rw [abs_mul,abs_mul,abs_of_pos hr,abs_of_pos (show 0<M by linarith [clock.1])] at f
  linarith only [f,mul_le_mul clock.2 bound (abs_nonneg _) (by norm_num),
    mul_le_mul_of_nonneg_right rad (abs_nonneg m)]

/--
id: F4259
from: [I0623, F3758, F4258]
keywords: [innovation rounding, interpreted drive, gain, signed digits]

After recovery, both the true code magnitude and the realized forcing
fit the established budgets at gains eight and sixteen.
-/
theorem forcing (D r M v m u b g : ℝ)
    (hd : 26213917≤D ∧ D≤33420000) (hr : 0<r) (law : r^2*D=2^23)
    (clock : 16842752 ≤ M) (eq : r*m = M*(v-b)) (near : |m-D*u| ≤ D/2)
    (hg : g=8 ∨ g=16) (hv : |v| ≤ 4096*g) (mass : |m| ≤ 316000000000000) :
    |b+r*D*u/M| ≤ 4097*g ∧ |u| ≤ 16775167 := by
  have dev := RaisedClock.allowance D r M u m law hr clock (by linarith [hd.2]) near
  have hM : 0<M := by linarith
  have dif : b+r*D*u/M = v-(r*m/M-r*D*u/M) := by
    rw [eq,mul_div_cancel_left₀ _ hM.ne'];ring
  constructor
  · rw [dif]
    apply (abs_sub ..).trans
    rcases hg with rfl|rfl <;> linarith
  · have h : D*|u| ≤ 316000000000000+33420000/2 := by
      rw [← abs_of_pos (show 0<D by linarith [hd.1]),← abs_mul]
      rw [show D*u=m-(m-D*u) by ring]
      exact (abs_sub ..).trans (add_le_add mass (near.trans (by linarith [hd.2])))
    linarith only [h,mul_le_mul_of_nonneg_right hd.1 (abs_nonneg u)]

/--
id: F4260
from: [I0623, F2674, F2695, F2863, F2864, F2867, F4256, F4259]
keywords: [post-write, realized forcing, common comparison, induction]

Use the realized interpretation f in both live and unexpired writes.
No gate weight is paid twice. At most one new time unit is charged.
-/
theorem afterWrite (x r t k : I → ℝ) (g T A B a f : ℝ) (hg : 1 ≤ g ∧ g ≤ 16)
    (ht : T ≤ 4095) (ha : 0 ≤ a ∧ a ≤ 1) (old : good x r g A T)
    (hA : 0 ≤ A) (room : 0 ≤ B ∧ B ≤ 150000)
    (hr : DeltaEnergy.sq r ≤ A^2) (hb : DeltaEnergy.sq t ≤ B^2)
    (jump : (t=DeltaEnergy.scale a r ∧ a*A ≤ B) ∨ 2*a*A ≤ B)
    (hk : DeltaEnergy.sq k ≤ 1) (hf : |f|≤4097*g) :
    let z := DeltaEnergy.write (DeltaEnergy.scale a x-t) k 1 f
    good (z+t) t g B (T+1) ∧ DeltaEnergy.sq (z+t) ≤ 4800000^2 ∧
      DeltaEnergy.sq z ≤ 4646000^2 := by
  obtain ⟨y,paid,dev⟩ := old
  let u := DeltaEnergy.write (DeltaEnergy.scale a y) k 1 f
  let v := DeltaEnergy.write (DeltaEnergy.scale a x-t) k 1 f
  have diff : DeltaEnergy.sq (v-u) ≤ (3*B)^2 :=
    (DeltaForgetting.common _ _ _ _ f (by norm_num : (0:ℝ) ≤ 1)
      (by simpa using hk)).trans (pre _ _ _ _ _ _ _ ha.1 hA room.1 dev hr hb jump)
  have price : DeltaEnergy.sq u ≤ (4097*g)^2*(T+1) := by
    have fee := pow_le_pow_left₀ (abs_nonneg f) hf 2
    rw [sq_abs] at fee
    have energy := DeltaEnergy.budget (DeltaEnergy.scale a y) k 1 f ((4097*g)^2)
      (by norm_num) (by simpa using hk) (sq_nonneg _) (by simpa using fee)
    have low : DeltaEnergy.sq (DeltaEnergy.scale a y) ≤ (4097*g)^2*T := by
      rw [scaled]
      exact (mul_le_of_le_one_left (sum_nonneg fun _ _ => sq_nonneg _)
        (show a^2 ≤ 1 by nlinarith [ha.1,ha.2])).trans paid
    unfold u
    linarith only [low,energy]
  have inv : good (v+t) t g B (T+1) := ⟨u,price,by simpa using diff⟩
  have cost : g^2*(T+1) ≤ 1048576 := by
    have gg : g^2 ≤ 256 := by nlinarith [hg.1,hg.2]
    linarith only [gg,mul_le_mul_of_nonneg_left ht (sq_nonneg g)]
  exact ⟨inv,(close _ _ _ _ _ inv cost room hb).1,live v u g B (T+1) hg (by linarith) room price diff⟩

/--
id: F4261
from: [I0623, F2865, F4152, F4156, F4260]
keywords: [query radius, read budget, stabilizer, post-write direction]

A single unscaled radius of 896 keeps the original normalization
budget valid at all three window lengths.
-/
theorem readBudget (x : DirectQuery.Head) (s g : ℤ) (q : I → ℝ)
    (state : Fin 128 → I → ℝ) (hs : 257≤s ∧ s≤511) (hg : 1≤g ∧ g≤16)
    (query : DeltaEnergy.sq q ≤ 1) (bound : ∀ i, DeltaEnergy.sq (state i) ≤ 4646000^2)
    (read : ∀ i, (x i : ℝ) = (512*(s:ℝ)*896)*dot q (state i)) :
    65536*257 ≤ 512*s*896 ∧ 512*s*896*64*g ≤ QueryRadius.budget ∧
      SquaredRadius.energy x ≤ QueryRadius.upper := by
  have h : s* g ≤ 511*16 := mul_le_mul hs.2 hg.2 (by omega) (by omega)
  refine ⟨by omega,by unfold QueryRadius.budget; linarith only [h],?_⟩
  have sc : 0 ≤ (s:ℝ) ∧ (s:ℝ) ≤ 511 := by exact_mod_cast
    (show 0 ≤ s ∧ s ≤ 511 by omega)
  have step (i : Fin 128) : (x i)^2 ≤ (QueryRadius.budget*4097)^2 := by
    have d := (WindowEnvelope.direction q (state i) query).trans (bound i)
    have h1 := mul_le_mul
      (pow_le_pow_left₀ (by linarith [sc.1] : (0:ℝ) ≤ 512*(s:ℝ)*896)
        (show 512*(s:ℝ)*896 ≤ 512*511*896 by linarith [sc.2]) 2) d (sq_nonneg _) (sq_nonneg _)
    have e : ((x i):ℝ)^2 ≤ ((QueryRadius.budget:ℝ)*4097)^2 := by
      rw [read,mul_pow]
      apply h1.trans
      norm_num [QueryRadius.budget]
    exact_mod_cast e
  have total := sum_le_sum (s:=univ) (fun i _ => step i)
  simpa [SquaredRadius.energy,QueryRadius.upper] using total

open WeakCheckpoint SharedDivisor TripleLayout
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩
variable {q d : ℕ}

/--
id: F4262
from: [I0623, F0049, F3239, F3721, F3763, F4258]
keywords: [causal recovery, prime division, larger numerator, weak product]

The same pointwise weak-product cap covers the enlarged numerator.
All the earlier hypotheses about the multiplier and prime are retained.
-/
theorem recover [Fact q.Prime] (a z N R : Fin (size d) → ℤ) (v : Fin (size d) → F)
    (mod8 : ∃ t, q = 5+8*t) (hn : ¬q ∣ 2^(d+3)) (r : ZMod q) (hr : r^2 = -1)
    (lo : 102^2<q) (hi : q≤33420000) (nz : (q:F) ≠ 0)
    (ne : a ≠ 0) (ha : ∑ i, |a i|≤102) (hz : ∀ i, |z i|≤4097*134479359)
    (hm : ∀ i, |N i|≤316000000000000) (bound : ∀ i, low q (R i))
    (weak : WeakDivision.image P a*pack v=WeakDivision.image P z)
    (test : ∀ i, ((N i+(q:ℤ)/2-R i:ℤ):F)=(q:F)*v i) :
    ∀ i, v i=(((N i+(q:ℤ)/2)/(q:ℤ):ℤ):F) := by
  have u := PackedDivision.unit d a 102 mod8 hn r hr ne ha (by exact_mod_cast lo)
  have hq : (q:ℤ)≤33420000 := by exact_mod_cast hi
  have room : 102*(316000000000000+33420000)+(q:ℤ)*(4097*134479359)<(P:ℤ) := by
    unfold P
    omega
  have pos : 0<(q:ℤ) := by omega
  have hb (i) : |N i+(q:ℤ)/2-R i|≤316000000000000+33420000 := by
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
end Akita.KeyWindow
