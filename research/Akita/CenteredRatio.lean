import Akita.CoarseLift
import Akita.CoarseStride

/-! I0693. A second modular relation determines a rational without
lifting either of the two uncentered products in it. -/
namespace Akita.CenteredRatio
open Finset RatioDirection CoarseMoment CoarseCells
variable {I : Type} [Fintype I] {m : ℕ}
variable {A c B K H U V W T b g : ℤ}

/--
id: F4853
from: [I0659, I0693, F4510, E04885]
keywords: [rational equation, modular equality, independent denominator, centered cross multiplication]

Bound the difference after centering both numerators at the same
integer. Neither cross product is required to fit by itself.
-/
theorem ratio (n d p q c g M : ℤ) (hd : 0 < d) (hq : 0 < q) (hg : 0 ≤ g)
    (cap : d ≤ M) (off : |n-c*d| ≤ g*d)
    (eq : ((q*n : ℤ) : ZMod m)=((p*d : ℤ) : ZMod m))
    (space : (q*g+|p-c*q|)*M < m) : q*n=p*d := by
  have a : |q*(n-c*d)| ≤ q*g*d := by
    rw [abs_mul,abs_of_pos hq,mul_assoc]
    exact mul_le_mul_of_nonneg_left off hq.le
  have dlt : |q*n-p*d| < m := by
    rw [show q*n-p*d=q*(n-c*d)-(p-c*q)*d by ring]
    apply (abs_sub _ _).trans_lt
    rw [abs_mul (p-c*q),abs_of_pos hd]
    have f := mul_le_mul_of_nonneg_left cap
      (show 0 ≤ q*g+|p-c*q| by positivity)
    linarith only [a,f,space]
  apply CenteredLift.distance _ _ 1 (p*d) (by decide) eq
  simpa using dlt

/--
id: F4854
from: [I0691, I0693, F4838, F4842, F4853, E04885]
keywords: [lift order, exact scale, mixed projection, no norm claim, modular soundness]

After recovering the two small integers, the coarse energy bound
and the scale offset make the second modular test exact.
-/
theorem certify (x h u l : I → ℤ) (J t p q : ℤ)
    (w : Window (Fintype.card I) A c B K H U V W T b g)
    (src : ∀ i, |x i| ≤ J) (cap : ∀ i, |h i| ≤ H)
    (hi : ∀ i, |u i| ≤ U) (lo : ∀ i, |l i| ≤ V) (short : |t| ≤ T)
    (rep : ∀ i, (x i : ZMod m)=((c*h i+B*u i+l i : ℤ) : ZMod m))
    (sum : (moment h u K A : ZMod m)=(t : ZMod m))
    (input : J+c*H+B*U+V < m)
    (room : K*(Fintype.card I*H^2+A)+U*(Fintype.card I*H)+T < m)
    (hq : 0 < q) (eq : ((q*num x h : ℤ) : ZMod m)=((p*D h A : ℤ) : ZMod m))
    (space : (q*g+|p-c*q|)*(2*A+W) < m) :
    cells x h u l c B ∧ q*num x h=p*D h A := by
  obtain ⟨rep',mt⟩ := CoarseLift.checked x h u l J t w src cap hi lo short rep sum input room
  obtain ⟨energy,off⟩ := guard x h u l w rep' hi lo mt
  have hd : 0 < D h A := add_pos_of_pos_of_nonneg w.target
    (sum_nonneg fun i _ => sq_nonneg _)
  have dmax : D h A ≤ 2*A+W := by unfold D; linarith only [(abs_le.mp energy).2]
  exact ⟨rep',ratio _ _ _ _ _ _ _ hd hq w.delta dmax off eq space⟩

/--
id: F4855
from: [I0693, F4853, E04885, E04886]
keywords: [public envelope, denominator ceiling, uniform comparison, half step]

A single parameter test suffices for all near-center claims with
denominator no larger than the worst admissible denominator.
-/
theorem uniform (p q c g M : ℤ) (hq : 0 < q) (hg : 0 ≤ g)
    (center : |2*(p-c*q)| ≤ q) (limit : q ≤ M)
    (price : (2*g+1)*M^2 < 2*(m:ℤ)) :
    (q*g+|p-c*q|)*M < m := by
  rw [abs_mul,abs_of_pos (by decide : (0:ℤ)<2)] at center
  have bd : 2*(q*g+|p-c*q|) ≤ (2*g+1)*M := by
    linarith only [center,limit,mul_le_mul_of_nonneg_right limit hg]
  linarith only [price,mul_le_mul_of_nonneg_right bd (hq.le.trans limit)]

/--
id: F4856
from: [I0684, I0691, I0693, F4758, F4838, E04885]
keywords: [honest fraction, denominator bound, rational rescaling, exact representation]

Given any admitted fraction and a short witness, the full
integer ratio represents the same code and has bounded denominator.
-/
theorem represent (x h u l : I → ℤ) (p q : ℤ) (ok : valid x h A p q)
    (w : Window (Fintype.card I) A c B K H U V W T b g)
    (good : CoarseAuthor.witness x h u l A c B K U V T) (center : |2*(p-c*q)| ≤ q) :
    valid x h A (num x h) (D h A) ∧ D h A ≤ 2*A+W ∧
      |2*(num x h-c*D h A)| ≤ D h A := by
  obtain ⟨rep,hi,lo,mt⟩ := good
  have energy := (guard x h u l w rep hi lo mt).1
  have hd : 0 < D h A := add_pos_of_pos_of_nonneg w.target
    (sum_nonneg fun i _ => sq_nonneg _)
  have pos := pos_of_mul_pos_right (ok.2.2.1.symm ▸ mul_pos ok.1 hd) ok.2.1.le
  refine ⟨⟨pos,hd,mul_comm _ _,?_⟩,?_,?_⟩
  · exact (invariant x _ _ _ _ pos ok.1 (by linarith only [ok.2.2.1])).trans ok.2.2.2
  · unfold D
    linarith only [(abs_le.mp energy).2]
  · apply le_of_mul_le_mul_left _ ok.2.1
    have id : q*(2*(num x h-c*D h A))=2*(p-c*q)*D h A := by
      linear_combination 2*ok.2.2.1
    rw [← abs_of_pos ok.2.1,← abs_mul,id,abs_mul,abs_of_pos hd,abs_of_pos ok.2.1]
    exact mul_le_mul_of_nonneg_right center hd.le

end Akita.CenteredRatio
