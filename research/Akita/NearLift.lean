import Akita.NearProjection
import Akita.NearTable
import Akita.CoarseMoment

/-! I0696. The public totals and a local signed test over a
64-bit modulus. No assumption of honest rounding in either lift. -/
namespace Akita.NearLift
open Finset RatioDirection
open HeadCover (dot)

abbrev Row := Fin 1024 → ℤ
abbrev m : ℕ := 2^64-59
abbrev A : ℤ := 2^26
abbrev W : ℤ := 262656
abbrev J : ℤ := 2^44
abbrev M : ℤ := 16385
abbrev C : ℤ := 2^36
abbrev L : ℤ := 4783503189396986571

def totals (x h : Row) (S P : ℤ) :=
  |S-A| ≤ W ∧ 0 < P ∧ P ≤ J*W ∧
  (RatioDirection.norm h : ZMod m)=(S : ZMod m) ∧
  (dot x h : ZMod m)=(P : ZMod m)

/--
id: F4912
from: [I0659, I0684, I0696, F4507, F4509, F4830, E04911, E04915, E04916]
keywords: [dot product, box source, exact integer cutoff, lifted squared norm]

After lifting only the squared norm, recover a bound on the
true dot product independent of the cells.
-/
theorem dotBound (x h : Row) (src : ∀ i, |x i| ≤ J)
    (cap : RatioDirection.norm h ≤ A+W) : |dot x h| ≤ J*W := by
  have t := CenteredLift.project univ (fun _ : Fin 1024 => (1:ℤ)) (fun i => |h i|)
    (RatioAngle.mass h) 1 0 1024 (A+W) (by simp [RatioAngle.mass]) (by simp)
    (by simp only [sq_abs]; exact cap)
  rw [sub_zero] at t
  have ma := CenteredLift.cutoff _ _ _ W (by decide) (by decide) t (by decide)
  exact (CoarseMoment.mixed h x J src).trans
    (mul_le_mul_of_nonneg_left ((le_abs_self _).trans ma) (by decide))

/--
id: F4913
from: [I0659, I0684, I0696, F4510, F4911, F4912, E04911, E04915]
keywords: [norm lift, dot lift, undoubled numerator, independent source]

The congruences force both public integers using only the
input and direction boxes and the two public intervals.
-/
theorem recover (x h : Row) (S P : ℤ) (src : ∀ i, |x i| ≤ J)
    (cap : RatioBox.bounded h 8192) (ok : totals x h S P) :
    RatioDirection.norm h=S ∧ dot x h=P := by
  obtain ⟨bd,pp,pw,sm,pm⟩ := ok
  have lo : 0 ≤ RatioDirection.norm h := sum_nonneg fun _ _ => sq_nonneg _
  have hi := NearProjection.box h 8192 cap
  rw [Fintype.card_fin] at hi
  have st : RatioDirection.norm h=S := by
    apply CenteredLift.distance _ _ 1 0 (by decide) sm
    rw [abs_le] at bd
    norm_num [m,A,W,abs_of_nonneg lo] at bd hi ⊢
    rw [abs_of_pos (show 0 < S by omega)]
    omega
  have top := dotBound x h src (by rw [st]; linarith only [(abs_le.mp bd).2])
  refine ⟨st,CenteredLift.distance _ _ 1 0 (by decide) pm ?_⟩
  norm_num [m,J,W,abs_of_pos pp] at pw top ⊢
  omega

/--
id: F4914
from: [I0659, I0684, I0696, F4768, F4769, F4899, F4912, E04911, E04915]
keywords: [honest totals, ratio normalization, squared norm shell, positive dot product]

The honest totals fit even at the closed upper shell.
-/
theorem supply (x h : Row) (p q : ℤ) (src : ∀ i, |x i| ≤ J)
    (ok : cert x h 8192 p q) : totals x h (RatioDirection.norm h) (dot x h) := by
  have mb := RatioAngle.ceiling _ _ _ _ _ W ok
    (by rw [Fintype.card_fin]; decide) (by rw [Fintype.card_fin]; decide)
  have st : |RatioDirection.norm h-A| ≤ W :=
    (RatioAngle.budget _ _ _ _ _ ok).1.trans mb
  have pos : 0 < 2 * dot x h := (NearRatio.full _ _ _ _ _ (by decide) ok).1
  have pb := dotBound x h src (by linarith only [(abs_le.mp st).2])
  exact ⟨st,by omega,(le_abs_self _).trans pb,rfl,rfl⟩

/--
id: F4915
from: [I0454, I0660, I0684, I0696, F4910, F4911, E04914, E04915]
keywords: [reflected projection, independent direction, source box, magnitude bound]

A bound on the pre-lift residual at every coordinate. Direct
addition of the two separate envelopes would lose the high bit.
-/
theorem raw (x h : Row) (b a E : ℤ) (i : Fin 1024)
    (src : ∀ j, |x j| ≤ J) (cap : |h i| ≤ 8192)
    (sh : |RatioDirection.norm h-A| ≤ W)
    (hb : 0 < b) (top : b ≤ M) (eq : E=b*num x h-a*den 8192 h)
    (bound : M*|E| < den 8192 h) :
    |b*x i-a*h i| ≤ L := by
  have en : RatioDirection.norm x ≤ (32*J)^2 := by
    apply (NearProjection.box x J src).trans
    rw [Fintype.card_fin]
    decide
  have ed : den 8192 h = A+RatioDirection.norm h := rfl
  have err : |E| ≤ 8207 := by
    have sw := (abs_le.mp sh).2
    have diff := bound.trans_eq ed
    norm_num [A,W,M] at sw diff
    omega
  have lim := NearProjection.limit x h 8192 a b E J (32*J) 8192 8207 i hb
    (by decide) eq en (src i) cap err
  have st : RatioDirection.norm h ≤ A+W := by linarith only [(abs_le.mp sh).2]
  have first := mul_le_mul_of_nonneg_left st hb.le
  have last := mul_le_mul_of_nonneg_right top (show 0 ≤ A+W by decide)
  have low : 2*A-W ≤ den 8192 h := by rw [ed]; linarith only [(abs_le.mp sh).1]
  have bd := (mul_le_mul_of_nonneg_right low (abs_nonneg _)).trans lim
  norm_num [A,W,M,L,J] at bd first last top ⊢
  omega

/--
id: F4916
from: [I0659, I0696, F4510, F4904, F4907, F4915, E04910, E04911, E04915]
keywords: [doubled equality, signed residual, implicit parity, exact lift]

One residue comparison works for both the ordinary and doubled
key. Parity of a doubled answer is a consequence.
-/
theorem localLift (y k v : ℤ) (small : |y| ≤ L) (mul : |k| ≤ 2)
    (key : |v| ≤ M*C+1) (eq : ((k*y:ℤ):ZMod m)=(v:ZMod m)) :
    k*y=v := by
  apply CenteredLift.distance _ _ 1 0 (by decide) eq
  have bd := mul_le_mul mul small (abs_nonneg _) (by decide)
  rw [← abs_mul] at bd
  norm_num [M,C,m,L] at bd key ⊢
  omega

end Akita.NearLift
