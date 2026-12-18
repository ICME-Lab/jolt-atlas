import Akita.CoarseMoment

/-! I0691. The strict interior can be certified before the true
numerator or denominator is known to the reader. -/
namespace Akita.CoarseCells
open Finset RatioDirection CoarseMoment
variable {I : Type} [Fintype I]

def valid (x h : I → ℤ) (A p q : ℤ) :=
  0 < p ∧ 0 < q ∧ q*num x h=p*D h A ∧ code x p q=h

structure Window (n : ℕ) (A c B K H U V W T b g : ℤ) : Prop where
  target : 0 < A
  center : 0 < c
  stride : 0 < B
  factor : 0 < K
  direction : 0 ≤ H
  high : 0 ≤ U
  low : 0 ≤ V
  delta : 0 ≤ g
  cap : U ≤ K
  short : T < K
  price : 0 < b
  limit : A+n*b*(b+1) < 2*b*(W+1)
  space : 2*B*T+(|c-2*B*K|+2*V)*W ≤ g*(2*A-W)

/--
id: F4835
from: [I0684, I0686, I0691, F4791]
keywords: [unit grid, integer energy target, canonical output, rational ratio]

For an integer energy target the unit-step relation reduces to
the ordinary code and the denominator A plus its squared norm.
-/
theorem unit (x h : I → ℤ) (A p q : ℤ) :
    valid x h A p q ↔ RatioGrid.admissible (fun _ => 1) x h A 1 p q := by
  have out : RatioGrid.out (fun _ => 1) h=h := by funext i; exact one_mul _
  have codeEq : RatioGrid.gridCode (fun _ => 1) x p q=code x p q := by
    funext i; simp [RatioGrid.gridCode,code]
  simp only [valid,RatioGrid.admissible,out,codeEq,D,mul_one,one_mul]

/--
id: F4836
from: [I0691, E04878]
keywords: [redundant digits, centered residual, signed triangle inequality]

The two signed digits give a scale-independent residual cap.
-/
theorem residual (x h u l c B U V : ℤ) (hb : 0 < B)
    (rep : x=c*h+B*u+l) (hi : |u| ≤ U) (lo : |l| ≤ V) :
    |x-c*h| ≤ B*U+V := by
  rw [show x-c*h=B*u+l by linarith only [rep]]
  apply (abs_add_le _ _).trans
  rw [abs_mul,abs_of_pos hb]
  exact add_le_add (mul_le_mul_of_nonneg_left hi hb.le) lo

/--
id: F4837
from: [I0446, I0691, F3039, E04832, E04878]
keywords: [nearest integer, rational uncertainty, strict cell, signed scale]

A sufficiently interior coordinate has the same nearest answer
for every rational in the specified closed interval.
-/
theorem interior (x h p q c J H g : ℤ) (hq : 0 < q) (hg : 0 ≤ g)
    (off : |p-c*q| ≤ g*q) (cap : |h| ≤ H) (res : |x-c*h| ≤ J)
    (space : 2*J+g*(2*H+1) < c) :
    |2*(q*x-p*h)| < p := by
  have a : |q*x-p*h| ≤ q*J+g*q*H := by
    rw [show q*x-p*h=q*(x-c*h)-(p-c*q)*h by ring]
    apply (abs_sub _ _).trans
    rw [abs_mul,abs_mul (p-c*q),abs_of_pos hq]
    exact add_le_add (mul_le_mul_of_nonneg_left res hq.le)
      (mul_le_mul off cap (abs_nonneg _) (mul_nonneg hg hq.le))
  rw [abs_mul,abs_of_pos (by decide : (0:ℤ)<2)]
  linarith only [a,(abs_le.mp off).1,mul_lt_mul_of_pos_right space hq]

variable {A c B K H U V W T b g : ℤ}

/--
id: F4838
from: [I0691, F4831, F4832, F4834, E04883]
keywords: [coarse scale, moment range, exact numerator, implicit energy]

Before checking any rounding cell the short moment already
bounds both the energy error and the centered numerator.
-/
theorem guard (x h u l : I → ℤ) (w : Window (Fintype.card I) A c B K H U V W T b g)
    (rep : cells x h u l c B) (hi : ∀ i, |u i| ≤ U) (lo : ∀ i, |l i| ≤ V)
    (mt : |moment h u K A| ≤ T) :
    |RatioDirection.norm h-A| ≤ W ∧ |num x h-c*D h A| ≤ g*D h A := by
  have bd := budget h u A K U T w.factor w.cap w.short hi mt
  have cost := massBound h A b W w.price w.limit bd
  exact ⟨bd.trans cost,offset x h u l A c B K V W T g w.stride w.low w.delta
    rep lo mt bd cost w.space⟩

/--
id: F4839
from: [I0684, I0691, F3039, F4836, F4837, F4838, E04878, E04883]
keywords: [normalization proof, interior rule, implicit numerator, no predecessor]

One signed moment, a linear representation and the public margin
suffice for every exact half-open cell simultaneously.
-/
theorem sound (x h u l : I → ℤ) (w : Window (Fintype.card I) A c B K H U V W T b g)
    (space : 2*(B*U+V)+g*(2*H+1) < c) (rep : cells x h u l c B)
    (cap : ∀ i, |h i| ≤ H) (hi : ∀ i, |u i| ≤ U) (lo : ∀ i, |l i| ≤ V)
    (mt : |moment h u K A| ≤ T) :
    valid x h A (num x h) (D h A) := by
  have off := (guard x h u l w rep hi lo mt).2
  have hq : 0 < D h A := add_pos_of_pos_of_nonneg w.target
    (sum_nonneg fun i _ => sq_nonneg _)
  have margin : g < c := by
    linarith only [space,mul_nonneg w.stride.le w.high,w.low,mul_nonneg w.delta w.direction]
  have hp : 0 < num x h := by
    linarith only [(abs_le.mp off).1,mul_lt_mul_of_pos_right margin hq]
  refine ⟨hp,hq,mul_comm _ _,?_⟩
  funext i
  have test := abs_lt.mp (interior _ _ _ _ _ _ _ _ hq w.delta off (cap i)
    (residual _ _ _ _ _ _ _ _ w.stride (rep i) (hi i) (lo i)) space)
  exact (RadiusCrossing.nearest _ _ _ hp).mpr ⟨test.1.le,test.2⟩

end Akita.CoarseCells
