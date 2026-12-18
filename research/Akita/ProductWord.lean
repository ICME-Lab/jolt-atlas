import Akita.ChannelScale
import Mathlib.Analysis.Complex.Exponential

/-! I0649 and I0651. The actual range constraint is on the drive product.
A translated 16-bit word need not carry a second, column-specific scale. -/
namespace Akita.ProductWord
open Finset SquaredRadius DirectQuery WideDirection
variable {I : Type*} [Fintype I]

/--
id: F4458
from: [I0649, F4266, F4267]
keywords: [channel budget, exact capacity, query radius, head allocation]

At R=512 the two sufficient scalar tests permit exactly the stated
upper limits on scale and sum of squares.
-/
theorem capacity (G L : ℤ) :
    (512*511*512*G ≤ QueryRadius.budget ∧
      (512*511*512*4646000)^2*L ≤ QueryRadius.upper) ↔ G ≤ 2048 ∧ L ≤ 417 := by
  unfold QueryRadius.upper QueryRadius.budget
  omega

/--
id: F4459
from: [I0649, F4458]
keywords: [positive factors, integral allocation, head energy]

Every other column costs at least one unit. A sum of 417 rules out
a scale factor of 18 even in one place.
-/
theorem factor (a : Head) (pos : ∀ i, 1 ≤ a i)
    (cap : energy a ≤ 417) (j : Fin 128) : a j ≤ 17 := by
  have b : (∑ _i ∈ univ.erase j, (1:ℤ)) ≤ ∑ i ∈ univ.erase j, (a i)^2 := by
    exact sum_le_sum fun i _ => by simpa using pow_le_pow_left₀ (by decide) (pos i) 2
  rw [sum_const,nsmul_eq_mul,card_erase_of_mem (mem_univ j)] at b
  rw [show ((univ : Finset (Fin 128)).card - 1 : ℕ)=127 by norm_num] at b
  have e : 127 ≤ ∑ i ∈ univ.erase j, (a i)^2 := by exact b
  unfold energy at cap
  rw [← sum_erase_add _ _ (mem_univ j)] at cap
  by_contra! bad
  have m : 18^2 ≤ (a j)^2 := pow_le_pow_left₀ (by decide) (by omega) 2
  omega

/--
id: F4460
from: [I0649, E04636]
keywords: [calibration, separable minimum, divisibility, peak threshold]

For any local admissibility class the least legal factor in each
column gives a necessary and sufficient test at a fixed G.
-/
theorem optimal (localFit : Fin 128 → ℤ → Prop) (a : Head)
    (ok : ∀ i, localFit i (a i)) (pos : ∀ i, 1 ≤ a i)
    (least : ∀ i v, localFit i v → a i ≤ v) (L : ℤ) :
    (∃ b : Head, (∀ i, localFit i (b i)) ∧ energy b ≤ L) ↔ energy a ≤ L := by
  constructor
  · rintro ⟨b,h,k⟩
    exact (show energy a ≤ energy b from
      sum_le_sum fun i _ => pow_le_pow_left₀ (by have := pos i; omega) (least i _ (h i)) 2).trans k
  · exact fun h => ⟨a,ok,h⟩

def one (G : ℤ) := ∃ a : ℤ, 1 ≤ a ∧ 2*a ≥ G ∧ a ∣ 64*G ∧ 127+a^2 ≤ 417

/--
id: F4461
from: [I0649, E04636]
keywords: [divisor gap, scale selection, nonmonotone feasibility]

One peak of 25.6 at the 80 percent guard forces 2a≥G. With all
other columns at cost one, feasibility has a gap at 33.
-/
theorem hole : one 32 ∧ ¬one 33 ∧ one 34 := by
  refine ⟨⟨16,by decide⟩,?_,⟨17,by decide⟩⟩
  rintro ⟨a,_,h,d,c⟩
  have e : a=17 := by nlinarith
  subst a
  exact (by decide : ¬(17:ℤ) ∣ 64*33) d

noncomputable def silu (x : ℝ) := x/(1+Real.exp (-x))

/--
id: F4462
from: [I0651, E04642]
keywords: [SiLU, exponential lower bound, negative tail, shifted origin]

The quadratic partial sum at a nonnegative argument certifies the
common lower endpoint without a calibration window.
-/
theorem floorSilu (x : ℝ) : -(1:ℝ)/3 ≤ silu x := by
  unfold silu
  rw [le_div_iff₀ (by positivity : 0 < 1+Real.exp (-x))]
  rcases le_total x 0 with h|h
  · have s := Real.sum_le_exp_of_nonneg (neg_nonneg.mpr h) 3
    norm_num [sum_range_succ,Nat.factorial] at s
    nlinarith only [s,sq_nonneg (x+2)]
  · linarith [Real.exp_pos (-x)]

/--
id: F4463
from: [I0651, F4462]
keywords: [asymmetric quantizer, half-up tie, clipping, SiLU]

At scale 3072 the translated word never clips at the bottom.
The strict upper endpoint distinguishes the positive half tie.
-/
theorem clip (x : ℝ) (n : ℤ)
    (near : (n:ℝ) ≤ 3072*silu x+1/2 ∧ 3072*silu x+1/2 < (n:ℝ)+1) :
    -1024 ≤ n ∧ (n ≤ 64511 ↔ silu x < 21-1/6144) := by
  have p : (-1025:ℝ) < n := by linarith [floorSilu x]
  have i : (-1025:ℤ) < n := by exact_mod_cast p
  refine ⟨by omega,?_⟩
  constructor
  · intro a
    have b : (n:ℝ) ≤ 64511 := by exact_mod_cast a
    linarith
  · intro b
    have a : (n:ℝ) < 64512 := by linarith
    have c : n < 64512 := by exact_mod_cast a
    omega

/--
id: F4464
from: [I0651, F4259]
keywords: [shifted word, feedback bound, innovation code, gain]

Use 16 only as a bound parameter in the forcing lemma.
The value in the innovation equation may be any translated word.
-/
theorem forcing (D r M q m u b : ℝ)
    (hd : 26213917≤D ∧ D≤33420000) (hr : 0<r) (law : r^2*D=2^23)
    (clock : 16842752 ≤ M) (eq : r*m = M*((q-1024)-b)) (near : |m-D*u| ≤ D/2)
    (word : 0 ≤ q ∧ q ≤ 65535) (mass : |m| ≤ 316000000000000) :
    |b+r*D*u/M| ≤ 4097*16 ∧ |u| ≤ 16775167 := by
  exact KeyWindow.forcing D r M (q-1024) m u b 16 hd hr law clock eq near
    (Or.inr rfl) (by rw [abs_le]; constructor <;> linarith) mass

/--
id: F4465
from: [I0651, F4263]
keywords: [value scale, direction read, product normalization, gain]

All three gains with their corresponding quantizers use the same
effective stabilizer. The physical parameter is three.
-/
theorem units (M g t l : ℝ) (ht : g*t=3072) :
    l/(M*g*t)=l/(M*1024*3) := by
  rw [mul_assoc M g,ht, mul_assoc M (1024:ℝ)]
  norm_num

/--
id: F4466
from: [I0651, F4265, F4266]
keywords: [Gated DeltaNet, signed direction, scalar scale, unweighted head, physical stabilizer]

A single physical scale G=3 and unweighted read work at every
integer radius from 128 to 896 without a per-column stabilizer.
-/
theorem direct (R s : ℤ) (l : Head) (q : I → ℝ) (state : Fin 128 → I → ℝ)
    (range : 257 ≤ s ∧ s ≤ 511) (radius : 128 ≤ R ∧ R ≤ 896)
    (unit : DeltaEnergy.sq q ≤ 1)
    (bound : ∀ i, DeltaEnergy.sq (state i) ≤ 4646000^2)
    (read : ∀ i, (l i : ℝ) = ((512*s*R:ℤ):ℝ)*Readback.dot q (state i)) :
    ∃ c : Certificate 128, c.x=l ∧ c.E=eps (512*s*R) 3 ∧ c.A=A ∧
      ∀ r : Certificate 128, r.x=l → r.E=eps (512*s*R) 3 → r.A=A →
        r.p.d=c.p.d ∧ r.h=c.h ∧ 65536 < r.p.d ∧ r.p.d ≤ 2^39 ∧
        0 < r.p.k ∧ r.p.k ≤ 23 ∧ (SparseDirection.support r.h).card=0 := by
  have a : energy (fun _ : Fin 128 => (1:ℤ))=128 := by norm_num [energy]
  have b : 512*511*R*4646000 ≤ 512*511*896*4646000 := by omega
  have cap : (512*511*R*4646000)^2*(128:ℤ) ≤ QueryRadius.upper :=
    (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by omega) b 2) (by decide)).trans (by decide)
  obtain ⟨hm,allow,price⟩ := ChannelScale.plan R 3 s (fun _ => 1) range radius.1
    (by decide) (by unfold QueryRadius.budget; omega) (by rw [a]; exact cap)
  simpa only [one_mul] using ChannelScale.direct (fun _ => 1) l _ 3 q state hm
    (by decide) allow unit bound read price

end Akita.ProductWord
