import Akita.EdgeAddress

/-! I0715. Lift both scores without a separately supplied energy. -/
namespace Akita.EdgeEnergy
open Finset RatioDirection RatioBracket CeilingEnergy EdgeAddress
open RoundTie (P)
open SharedDivisor (low)

def edge (x h k : Row) (d : ℤ) := ∀ j,
  |k j-h j|≤1 ∧ -131072≤(k j-h j)*(2*(x j-d*h j)-d*(k j-h j)) ∧
  (k j-h j)*(2*(x j-d*h j)-d*(k j-h j))≤0

/--
id: F5346
from: [I0706, I0715, F5162, F5343, E05116, E05121]
keywords: [energy from difference, arbitrary jumps, correction budget, guard elimination]

The error in using the difference of scores as the denominator of
the predecessor lies between zero and 1024 times the edge cost.
-/
theorem sandwich (x h k : Row) (d : ℤ) (j : edge x h k d) :
    den 8192 k-134217728 ≤ score x k 8192 (d-1)-score x h 8192 d ∧
    score x k 8192 (d-1)-score x h 8192 d ≤ den 8192 k := by
  have e := CeilingWitness.change x h k 8192 d
  have l := sum_le_sum (s:=univ) fun i _ => (j i).2.1
  have r := sum_nonpos (s:=univ) fun i _ => (j i).2.2
  norm_num at l
  omega

/--
id: F5347
from: [I0714, I0715, F5332, F5343, E05116, E05121]
keywords: [quadratic envelope, loose direction, predecessor charge, coordinate jump]

Loose current bounds suffice to stop the predecessor energy from
wrapping. A sharper bound for the predecessor transfers back.
-/
theorem envelope (h k : Row) (cap : ∀ i, |h i|≤134217726) (j : ∀ i, |k i-h i|≤1) :
    RatioDirection.norm k≤1024*134217727^2 ∧
    RatioDirection.norm h≤2*RatioDirection.norm k+2048 := by
  have b (i : Fin 1024) : |k i|≤134217727 := by
    have p := abs_le.mp (cap i)
    have q := abs_le.mp (j i)
    rw [abs_le]
    omega
  have le (i : Fin 1024) : h i^2≤2*k i^2+2 := by
    have u := pow_le_pow_left₀ (abs_nonneg _) (j i) 2
    rw [sq_abs] at u
    linarith only [sq_nonneg (2*k i-h i),u]
  constructor
  · have z := sum_le_sum (s:=univ) fun i _ =>
      pow_le_pow_left₀ (abs_nonneg _) (b i) 2
    norm_num [sq_abs] at z
    unfold RatioDirection.norm
    norm_num
    exact z
  · have z := sum_le_sum (s:=univ) fun i _ => le i
    rw [sum_add_distrib,← mul_sum] at z
    norm_num at z
    exact z

/--
id: F5348
from: [I0659, I0706, I0714, I0715, F4510, F5330, F5346, F5347, E05116, E05121]
keywords: [two modular slacks, no energy word, score lift, telescoping, edge error]

The modular difference yields a small integer predecessor energy.
This is sufficient for the current comparison. Neither an exact
coordinate range nor a pooled energy claim is needed.
-/
theorem close (x h k : Row) (d e g : ℤ) (hd : admissible 0 d)
    (rounds : code x d 1=h) (cap : ∀ i, |h i|≤134217726)
    (j : edge x h k d) (he : low W e) (hg : low W g)
    (up : ((-score x h 8192 d : ℤ) : ZMod P)=(e : ZMod P))
    (prior : ((score x k 8192 (d-1)-1 : ℤ) : ZMod P)=(g : ZMod P)) :
    -score x h 8192 d=e ∧ score x k 8192 (d-1)-1=g ∧
    test x h k 8192 (d-1) d := by
  obtain ⟨lo,hi⟩ := sandwich x h k d j
  obtain ⟨coarse,fine⟩ := envelope h k cap fun i => (j i).1
  have nn : 0≤RatioDirection.norm k := sum_nonneg fun _ _ => sq_nonneg _
  norm_num [den] at lo hi
  have eq : ((score x k 8192 (d-1)-score x h 8192 d : ℤ) : ZMod P)=
      ((e+g+1 : ℤ) : ZMod P) := by
    rw [Int.cast_add, Int.cast_add, ← up, ← prior]
    push_cast
    ring
  have gain : score x k 8192 (d-1)-score x h 8192 d=e+g+1 := by
    apply CenteredLift.distance _ _ 1 0 (by decide) eq
    unfold low W at he hg
    norm_num [P]
    rw [abs_eq_max_neg,abs_eq_max_neg]
    omega
  have small : charge 0 h<U := by
    unfold low W at he hg
    norm_num [charge,allowance,U]
    omega
  have r := LooseGuard.lift x h d 0 e hd rounds he up small
  have := he.1
  have := hg.1
  exact ⟨r,by omega,rounds,by omega,by omega⟩

end Akita.EdgeEnergy
