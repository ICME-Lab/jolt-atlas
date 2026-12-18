import Akita.WideDirection
import Akita.ScoreBounds

/-! I0644. Static FFN bounds and an exact link from a large integer
update to the bounded state decoded locally by the direction reader. -/
namespace Akita.FinePrefix
open Finset SquaredRadius WideDirection
variable {n : ℕ} {J : Type}

/--
id: F4421
from: [I0644, F4016, F4099, E04620]
keywords: [bounded candidate, direction, signed coordinates, virtual source]

The local candidate has a small source even before any identification
with an updated state. This supplies the source premise for its own
direction certificate, independently of the update's magnitude.
-/
theorem candidate (p : RegisteredRow.Point) (h u l : ℤ)
    (hh : |h| ≤ 98304) (hu : 0 ≤ u ∧ u < p.m) (hl : 0 ≤ l ∧ l < 65536) :
    let x := p.d*h+p.c*u+l-p.d/2
    |x| < 2^57 ∧ |x| ≤ 2^62 ∧ RadiusCrossing.rn x p.d=h := by
  obtain ⟨pd,top,_,_,_,_,cp,_⟩ := RegisteredRow.grid p
  have pos := mul_nonneg cp hu.1
  have hi := mul_le_mul_of_nonneg_left (show u ≤ p.m-1 by omega) cp
  have d : p.d=65536+p.c*(p.m-1) := by
    rw [RegisteredRow.Point.d,RadiusLadder.valueAt,mul_comm p.c]
  have prod : |p.d*h| ≤ p.d*98304 := by
    rw [abs_mul,abs_of_nonneg (show 0 ≤ p.d by omega)]
    exact mul_le_mul_of_nonneg_left hh (by omega)
  dsimp only
  rw [abs_le] at prod
  have cap : |p.d*h+p.c*u+l-p.d/2| < 2^57 := by rw [abs_lt]; omega
  exact ⟨cap,by omega,(coordinate p _ h u l (by omega) hh hu hl rfl).1⟩

/--
id: F4422
from: [I0644, F3197, F4421]
keywords: [modular lift, adjacent prefix, signed difference, no wrap]

The update budget can approach a full period. Both neighboring
decoded coordinates are independently bounded, with no norm assumption
on their difference. The budget itself must come from the true update.
-/
theorem bridge (x y z C : ℤ) (hx : |x| < 2^57) (hy : |y| < 2^57) (hz : |z| ≤ C)
    (room : C+2^58 < (RoundTie.P : ℤ)) (eq : (x:Z)=((y+z:ℤ):Z)) :
    x=y+z := by
  have cap : |y+z| ≤ 2^57+C := (abs_add_le ..).trans (add_le_add hy.le hz)
  have e := WeakDivision.integer (P:=RoundTie.P) 1 (y+z) x _ _ hx.le cap
    (by norm_num [RoundTie.P] at room ⊢; omega) (by simpa using eq.symm)
  simpa using e.symm

/--
id: F4423
from: [I0644, F4099, F4104, F4422]
keywords: [linked states, integer direction, first passing divisor, normalized residual]

The local certificate therefore checks the first passing divisor and
direction on the true updated vector even when the independent update
bound exceeds the source premise of that certificate.
-/
theorem step (r : Certificate n) (y z : Vec n) (C : ℤ)
    (hy : ∀ i, |y i| < 2^57) (hz : ∀ i, |z i| ≤ C)
    (room : C+2^58 < (RoundTie.P : ℤ))
    (eq : ∀ i, (r.x i:Z)=((y i+z i:ℤ):Z)) :
    let X := fun i => y i+z i
    r.x=X ∧ (∀ i, |X i| < 2^57) ∧ SquaredRadius.round X r.p.d=r.h ∧
    level X r.E r.A r.p.d ≤ 0 ∧
      ∀ t : RegisteredRow.Point, t.d < r.p.d → 0 < level X r.E r.A t.d := by
  have small (i) : |r.x i| < 2^57 :=
    (coordinate r.p _ _ _ _ (r.source i) (r.signed i) (r.upper i) (r.lower i) (r.state i)).2.2
  have same : r.x = fun i => y i+z i :=
    funext fun i => bridge _ _ _ C (small i) (hy i) (hz i) room (eq i)
  obtain ⟨near,_,_,_,ok,first⟩ := exactDirection r
  dsimp only
  refine ⟨same,fun i => ?_,by rw [← same]; exact near,by rw [← same]; exact ok,by rw [← same]; exact first⟩
  rw [← congrFun same i]
  exact small i

/--
id: F4424
from: [I0644, F4090, F4091, F4104]
keywords: [squared radius, integer energy, Q8, arbitrary width]

The channel budget uses the strict tangent at the passing code.
It needs only the integer width and the normalization scale.
-/
theorem energyBound (r : Certificate n) (k : ℤ) (hk : 0 < k)
    (rad : r.A=n*k^2) :
    energy r.h ≤ ((n:ℤ)*(2*k^2+2*k+1)-1)/2 := by
  obtain ⟨near,_,_,_,ok,_⟩ := exactDirection r
  have pd := (RegisteredRow.grid r.p).1
  have pass : score r.x r.h r.E r.A r.p.d ≤ 0 := by
    unfold level at ok
    rwa [near] at ok
  have h := budget _ _ _ _ _ r.stabilizer (by omega) near pass
  rw [rad] at h
  have t := (tangent r.h k hk h).2
  omega

/--
id: F4425
from: [I0644, F1114, F4424]
keywords: [integer envelope, projection, exact floor, Cauchy–Schwarz]

A strict upper square permits a downward-rounded independent ceiling.
-/
theorem projection (x w : Vec n) (cap b : ℤ) (e : energy x ≤ cap)
    (h : cap*energy w < (b+1)^2) (nb : 0 ≤ b) : |dot x w| ≤ b := by
  have le : (dot x w)^2 ≤ cap*energy w := by
    apply (sum_mul_sq_le_sq_mul_sq univ x w).trans
    exact mul_le_mul_of_nonneg_right e (sum_nonneg fun _ _ => sq_nonneg _)
  have lt := le.trans_lt h
  rw [← sq_abs (dot x w)] at lt
  by_contra! bad
  exact (not_le.mpr lt) (pow_le_pow_left₀ (by omega) (by omega) 2)

/--
id: F4426
from: [I0644, F3126, F4425]
keywords: [SwiGLU, partial dot product, virtual FFN, absolute channel]

This envelope holds for any subset of hidden channels, hence each
partial sum. The table inequality applies to both affine exteriors.
-/
theorem down (s : Finset J) (g u d f a b : J → ℤ)
    (hg : ∀ j ∈ s, |g j| ≤ a j) (hu : ∀ j ∈ s, |u j| ≤ b j)
    (hf : ∀ j ∈ s, |f j| ≤ (|g j|+512)/1024) :
    |∑ j ∈ s, d j * (u j * f j)| ≤
      ∑ j ∈ s, |d j| * (b j*((a j+512)/1024)) := by
  apply (abs_sum_le_sum_abs ..).trans
  apply sum_le_sum
  intro j hj
  have ga := hg j hj
  have ub := hu j hj
  have ft := hf j hj
  rw [abs_mul,abs_mul]
  exact mul_le_mul_of_nonneg_left (mul_le_mul ub (by omega) (abs_nonneg _) ((abs_nonneg _).trans ub)) (abs_nonneg _)

/--
id: F4427
from: [I0644, F4387]
keywords: [signed word, public correction, static matrix, carry]

A single fixed signed carry per exceptional coefficient suffices
over this full range. No correction changes a registered value.
-/
theorem short (x : ℤ) (lim : -65536 ≤ x ∧ x < 65536) :
    let c := (x + 32768) / 65536
    let a := (x + 32768) % 65536 - 32768
    (-1 ≤ c ∧ c ≤ 1 ∧ -32768 ≤ a ∧ a < 32768 ∧ a + 65536*c = x ∧
      (c = 0 ↔ -32768 ≤ x ∧ x < 32768)) := by
  dsimp only
  omega

/--
id: F4428
from: [I0644, F4422, E04619]
keywords: [signed machine, addition, Q40, modular lift, 4B]

A bound of this magnitude leaves room both in the signed accumulator
and in the modular comparison. The model-specific premise is external.
-/
theorem limits (a b : ℤ) (old : |a| < 2^57) (inc : |b| ≤ 8932348962852928754) :
    |a+b| < 2^63 ∧ (8932348962852928754:ℤ)+2^58 < RoundTie.P := by
  rw [abs_lt] at old ⊢
  rw [abs_le] at inc
  norm_num [RoundTie.P]
  omega

/--
id: F4429
from: [I0644, I0610, O0313]
keywords: [Qwen3-4B-Instruct-2507, physical tile, static slots, model geometry]

A 512 square divides both FFN dimensions exactly. This count covers
only the listed matrices. Each bounded capacity holds 4096 tiles.
-/
theorem geometry :
    let one : ℕ := 5*297+36*(5*(8+2+2+8)+3*5*19)
    let two := one+36*2*5*19
    5*512=2560 ∧ 19*512=9728 ∧ 297*512=151936+128 ∧
    one=15345 ∧ two=22185 ∧ 3*4096<one ∧ one≤4*4096 ∧
    5*4096<two ∧ two≤6*4096 ∧ (two-one)*512^2=1793064960 := by decide

end Akita.FinePrefix
