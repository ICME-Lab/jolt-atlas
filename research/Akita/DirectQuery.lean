import Akita.DirectionExists
import Akita.LiveMoment

/-! I0609. Normalize an exact post-write query under the live
per-column state budget. The state itself need not be public. -/
namespace Akita.DirectQuery
open Finset SquaredRadius WideDirection
open RegisteredRow (Point grid)
open RadiusLadder (valueAt initial before)
abbrev Head := Vec 128
abbrev A : ℤ := 128*2048^2
def eps (M g : ℤ) : ℤ := ((128*1024*g*M)^2+500000)/1000000
def limit (M : ℤ) : ℤ := 128*(M*4194336)^2
def top : Point :=
  ⟨20,1048576,65536,before 1048576 65536,by decide,by decide,
    Or.inr ⟨by decide,by decide,by decide,rfl⟩,by decide⟩

/--
id: F4111
from: [I0609, F3745]
keywords: [post-write energy, normalized query, live state, Gated DeltaNet]

Apply the same contractive query to 128 state columns. The bound
before normalization involves no assumed output or quotient.
-/
theorem fromState {I : Type*} [Fintype I] (x : Head) (M : ℤ)
    (q : I → ℝ) (state : Fin 128 → I → ℝ)
    (key : DeltaEnergy.sq q ≤ 1)
    (cap : ∀ i, DeltaEnergy.sq (state i) ≤ 4096*(65536+1/2)^2)
    (read : ∀ i, (x i : ℝ) = M*Readback.dot q (state i)) : energy x ≤ limit M := by
  have h := LiveMoment.query (M:ℝ) q state (fun _ => 4096*(65536+1/2)^2) key cap
  have eq : ((energy x:ℤ):ℝ) = ∑ i, ((M:ℝ)*Readback.dot q (state i))^2 := by
    unfold energy
    push_cast
    simp_rw [read]
  have u : ((energy x:ℤ):ℝ) ≤ ((limit M:ℤ):ℝ) := by
    rw [eq]
    apply h.trans
    unfold limit
    rw [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul]
    push_cast
    exact le_of_eq (by ring)
  exact_mod_cast u

/--
id: F4112
from: [I0609]
keywords: [integer stabilizer, variance epsilon, query scale, Q11, zero input]

The prescribed stabilizer alone forces the bottom test to fail.
Even after adding the full query allowance the top is sufficient.
-/
theorem margins (M g : ℤ) (clock : 257*65536 ≤ M ∧ M ≤ 511*65536)
    (gain : 1 ≤ g ∧ g ≤ 16) :
    65536^2*(4*A+128) < 4*eps M g ∧
    limit M+eps M g < (2^36)^2*A ∧ limit M < (2^51)^2 := by
  have pm : 0 ≤ M := by omega
  have low : 128*1024*1*(257*65536) ≤ 128*1024*g*M :=
    mul_le_mul (mul_le_mul_of_nonneg_left gain.1 (by decide)) clock.1 (by decide) (by omega)
  have high : 128*1024*g*M ≤ 128*1024*16*(511*65536) :=
    mul_le_mul (mul_le_mul_of_nonneg_left gain.2 (by decide)) clock.2 pm (by decide)
  have a := pow_le_pow_left₀ (by decide) low 2
  have b := pow_le_pow_left₀ (show 0 ≤ 128*1024*g*M by omega) high 2
  have c := pow_le_pow_left₀ (show 0 ≤ M*4194336 by omega)
    (show M*4194336 ≤ 511*65536*4194336 by omega) 2
  unfold limit eps A
  omega

/--
id: F4113
from: [I0609, F4087, F4112]
keywords: [zero query, stabilizer, passing scale, endpoint, virtual numerator]

A common grid covers even an exactly zero query without a separate
zero flag or an opening of the raw squared length.
-/
theorem bracket (x : Head) (M g : ℤ) (clock : 257*65536 ≤ M ∧ M ≤ 511*65536)
    (gain : 1 ≤ g ∧ g ≤ 16) (cap : energy x ≤ limit M) :
    (∀ i, |x i| < 2^51) ∧ 0 < eps M g ∧
    0 < level x (eps M g) A 65536 ∧ level x (eps M g) A top.d ≤ 0 := by
  obtain ⟨low,hi,small⟩ := margins M g clock gain
  have non : 0 ≤ energy x := sum_nonneg fun _ _ => sq_nonneg _
  refine ⟨?_,by unfold A at low; omega,?_,?_⟩
  · intro i
    have e : (x i)^2 ≤ energy x :=
      single_le_sum (f:=fun j => (x j)^2) (fun j _ => sq_nonneg _) (mem_univ i)
    by_contra! bad
    have k := pow_le_pow_left₀ (by decide) bad 2
    rw [sq_abs] at k
    omega
  · have d := loss x 65536 (by decide)
    norm_num only [Nat.cast_ofNat] at d
    unfold level score
    linarith only [non,d,low]
  · have u : top.d = 2^36 := by decide
    rw [u]
    have p : 0 ≤ energy (err x (SquaredRadius.round x (2^36)) (2^36)) :=
      sum_nonneg fun _ _ => sq_nonneg _
    unfold level score
    linarith only [hi,cap,p]

/--
id: F4114
from: [I0609, F3509, F3511, F4016]
keywords: [twenty-bit digit, denominator, dyadic slot, trim]

Conversely any grid point in the bracket is internal with an
upper digit of at most twenty bits.
-/
theorem pieces (p : Point) (lo : 65536 < p.d) (hi : p.d ≤ 2^36) :
    0 < p.k ∧ p.k ≤ 20 ∧ 1 ≤ p.c ∧ p.c ≤ 65536 ∧ 2 ≤ p.m ∧ p.m ≤ 1048576 := by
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
  have up : p.k ≤ 20 := by
    by_contra! bad
    have z : (2:ℤ)^21 ≤ p.m := by
      rw [p.exp]
      exact pow_le_pow_right₀ (by decide) bad
    omega
  have m : p.m ≤ (2:ℤ)^20 := by rw [p.exp];exact pow_le_pow_right₀ (by decide) up
  omega

/--
id: F4115
from: [I0609, F4016, F4095, F4104, F4105, F4110, F4113, F4114]
keywords: [direct query, completeness, soundness, no overflow, normalized head]

An admitted query has a certificate. Every certificate bound to that
query, squared radius and stabilizer forces its unique point and
direction. The output has no signed-word exceptions.
-/
theorem direct (x : Head) (M g : ℤ) (clock : 257*65536 ≤ M ∧ M ≤ 511*65536)
    (gain : 1 ≤ g ∧ g ≤ 16) (cap : energy x ≤ limit M) :
    ∃ a : Certificate 128, a.x = x ∧ a.E = eps M g ∧ a.A = A ∧
      ∀ r : Certificate 128, r.x = x → r.E = eps M g → r.A = A →
        r.p.d = a.p.d ∧ r.h = a.h ∧ 65536 < r.p.d ∧ r.p.d ≤ 2^36 ∧
        0 < r.p.k ∧ r.p.k ≤ 20 ∧ (SparseDirection.support r.h).card = 0 := by
  obtain ⟨mag,e,b,t⟩ := bracket x M g clock gain cap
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
  have mx : r.p.d ≤ 2^36 := by rw [eq]; exact bd.trans_eq (by decide : top.d = 2^36)
  have piece := pieces r.p gt mx
  have ok : score r.x r.h r.E r.A r.p.d ≤ 0 := by rw [← u.1];exact pass
  exact ⟨eq,same,gt,mx,piece.1,piece.2.1,
    (SparseDirection.ceilings _ _ _ _ _ r.stabilizer (by omega) u.1 ok).2.2
      (by rw [ha];decide)⟩

end Akita.DirectQuery
