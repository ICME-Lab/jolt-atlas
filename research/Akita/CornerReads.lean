import Akita.AxisGrid
import Akita.QuotientCorrection

/-! I0669. Only the rounded output is compared. All divisions
of signed integers have the Euclidean convention. -/
namespace Akita.CornerReads
open AxisGrid Finset

/--
id: F4577
from: [I0669, F4523, F4527, E04735]
keywords: [integer response, bias interval, prescribed tolerance, signed rounding]

The exact bias interval is half open. The upper endpoint excludes
a carry to the next disallowed integer.
-/
theorem bias (n b D y t : ℤ) (hd : 0 < D) :
    |(n+b)/D-y| ≤ t ↔ D*y-n-t*D ≤ b ∧ b < D*y-n+(t+1)*D := by
  have eq : |(n+b)/D-y| ≤ t ↔
      y-t ≤ (n+b)/D ∧ (n+b)/D < y+t+1 := by rw [abs_le]; omega
  rw [eq,Int.le_ediv_iff_mul_le hd,Int.ediv_lt_iff_lt_mul hd]
  constructor <;> rintro ⟨p,q⟩ <;> constructor <;> linarith

/--
id: F4578
from: [I0669, F4577, E04735, E04742]
keywords: [weight error, rounding remainder, exact discrepancy, quantization]

A fine numerator equals H times the candidate plus error E.
The error is tested together with the actual candidate remainder.
-/
theorem discrepancy (n H D E t : ℤ) (hh : 0 < H) (hd : 0 < D) :
    |(H*n+E)/(H*D)-n/D| ≤ t ↔
      -(t*(H*D)) ≤ H*(n%D)+E ∧ H*(n%D)+E < (t+1)*(H*D) := by
  rw [bias _ _ _ _ _ (mul_pos hh hd)]
  have eq := congrArg (H * ·) (Int.emod_add_mul_ediv n D)
  constructor <;> rintro ⟨p,q⟩ <;> constructor <;> linarith

/--
id: F4579
from: [I0669, F4568, F4577, E04735]
keywords: [bias synthesis, minimax output error, diameter, exact response matching]

Every pair of examples must allow mutually consistent biases.
An extremal integer offset attains the bound, even for infinite
nonempty input sets.
-/
theorem adjustable {X : Type*} [Nonempty X] (n y : X → ℤ) (D t : ℤ) (hd : 0 < D) :
    (∃ b : ℤ, ∀ x, |(n x+b)/D-y x| ≤ t) ↔
      ∀ x z, (D*y x-n x)-(D*y z-n z) < (2*t+1)*D := by
  simp only [bias _ _ _ _ _ hd]
  constructor
  · rintro ⟨b,h⟩ x z
    linarith only [(h x).1,(h z).2]
  · intro pair
    let S := Set.range (fun x => D*y x-n x)
    obtain ⟨a⟩ := ‹Nonempty X›
    have nonempty : S.Nonempty := ⟨_,a,rfl⟩
    have cap : BddAbove S := by
      refine ⟨D*y a-n a+(2*t+1)*D,?_⟩
      rintro _ ⟨x,rfl⟩
      linarith only [pair x a]
    obtain ⟨k,hk⟩ := Int.csSup_mem nonempty cap
    refine ⟨D*y k-n k-t*D,fun x => ⟨?_,?_⟩⟩
    · have le := le_csSup cap (show D*y x-n x ∈ S from ⟨x,rfl⟩)
      change D*y k-n k = sSup S at hk
      omega
    · linarith only [pair k x]

variable {I : Type*} [Fintype I]

def mass (M : ℤ) (x : I → ℤ) := (∀ i, 0 ≤ x i) ∧ ∑ i, x i = M
def corner (M : ℤ) (w : I → ℤ) (b D : ℤ) (i : I) := (M*w i+b)/D
def tail (M : ℤ) (w : I → ℤ) (b D : ℤ) (i : I) := (M*w i+b)%D

/--
id: F4580
from: [I0669, F2959, F4559, E04743]
keywords: [mass conservation, corner quotient, affine read, row remainder]

Lift the row to the weighted sum of its single-coordinate
numerators. The corner bias is counted with exactly the right mass.
-/
theorem identity (x w : I → ℤ) (M b D : ℤ) (sum : ∑ i, x i = M) :
    dot x (tail M w b D)+D*dot x (corner M w b D) = M*(dot x w+b) := by
  calc
    _ = ∑ i, x i*(M*w i+b) := by
      simp only [dot,mul_sum,← sum_add_distrib]
      refine sum_congr rfl fun i _ => ?_
      unfold tail corner
      linear_combination x i * Int.emod_add_mul_ediv (M*w i+b) D
    _ = _ := by
      simp only [dot,mul_add,sum_add_distrib,← sum_mul,sum,mul_left_comm (x _) M,← mul_sum]

/--
id: F4581
from: [I0669, F4527, F4580, E04743]
keywords: [row phase, weighted remainder, floor division, integer simplex]

One phase between zero and M−1 suffices. The raw input may have
much higher precision than the corner answers.
-/
theorem phase (x w : I → ℤ) (M b D : ℤ) (hm : 0 < M) (hd : 0 < D) (row : mass M x) :
    let r := dot x (tail M w b D)/D
    0 ≤ r ∧ r < M ∧ (dot x w+b)/D = (r+dot x (corner M w b D))/M := by
  have lo : 0 ≤ dot x (tail M w b D) :=
    sum_nonneg fun i _ => mul_nonneg (row.1 i) (Int.emod_nonneg _ hd.ne')
  have hi : dot x (tail M w b D) ≤ M*(D-1) := by
    rw [show M*(D-1) = ∑ i, x i*(D-1) by rw [← sum_mul,row.2]]
    apply sum_le_sum
    intro i _
    apply mul_le_mul_of_nonneg_left _ (row.1 i)
    unfold tail
    have e := Int.emod_lt_of_pos (M*w i+b) hd
    omega
  refine ⟨Int.ediv_nonneg lo hd.le,(Int.ediv_lt_iff_lt_mul hd).mpr (by linarith),?_⟩
  rw [← ReadingClasses.coarse _ _ _ _ hd,identity _ _ _ _ _ row.2,mul_comm M (dot x w+b),
    Int.mul_ediv_mul_of_pos_left _ _ hm]

/--
id: F4582
from: [I0669, F4529, F4530, F4580, F4581, E04743]
keywords: [single carry, exact quantization, rounded corners, threshold comparison]

The only correction to the corner average is a bit. If the corner
sum is a multiple of M the bit is zero.
-/
theorem carry (x w : I → ℤ) (M b D : ℤ) (hm : 0 < M) (hd : 0 < D) (row : mass M x) :
    let h := dot x (corner M w b D)
    let E := dot x (tail M w b D)
    (dot x w+b)/D = h/M + if (M-h%M)*D ≤ E then 1 else 0 := by
  intro h E
  have bound : 0 ≤ E/D ∧ E/D < M := by
    obtain ⟨l,u,_⟩ := phase x w M b D hm hd row
    exact ⟨l,u⟩
  have eq := QuotientCorrection.threshold E h D M 0 (M-1) hd hm (by omega) (by omega)
  rw [zero_add,zero_add,show E+D*h = M*(dot x w+b) from identity _ _ _ _ _ row.2,
    mul_comm M (dot x w+b),Int.mul_ediv_mul_of_pos_left _ _ hm] at eq
  rw [eq]
  have le := (Int.ediv_lt_iff_lt_mul hd).mp bound.2
  have be : (M-h%M)*D ≤ E → M-(M-1) ≤ h%M := by
    intro hit
    have n := Int.emod_nonneg h hm.ne'
    by_contra bad
    rw [show h%M=0 by omega,sub_zero] at hit
    omega
  split_ifs <;> omega

/--
id: F4583
from: [I0669, F4581, F4582, E04743]
keywords: [one-unit discrepancy, arbitrary phase, signed corner average, local guarantee]

Any single phase in the allowed range deviates by at most one
integer output unit from the rounded reference.
-/
theorem one (x w : I → ℤ) (M b D r : ℤ) (hm : 0 < M) (hd : 0 < D) (row : mass M x)
    (hr : 0 ≤ r ∧ r < M) :
    |(r+dot x (corner M w b D))/M - (dot x w+b)/D| ≤ 1 := by
  obtain ⟨lo,hi,eq⟩ := phase x w M b D hm hd row
  rw [eq,abs_le]
  have bound (a c h : ℤ) (e : a < c+M) : (a+h)/M ≤ (c+h)/M+1 := by
    have bnd := Int.ediv_le_ediv hm (show a+h ≤ c+h+M*1 by omega)
    rw [Int.add_mul_ediv_left _ _ hm.ne'] at bnd
    exact bnd
  exact ⟨by linarith [bound _ _ (dot x (corner M w b D)) (show dot x (tail M w b D)/D < r+M by omega)],
    by linarith [bound r _ (dot x (corner M w b D)) (show r < dot x (tail M w b D)/D+M by omega)]⟩

end Akita.CornerReads
