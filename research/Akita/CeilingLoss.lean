import Akita.SeparatedLoss
import Akita.CeilingPacket

/-! I0707. The same relative guarantee for the rational optimum,
its ceiling and every sufficiently fine upward grid. -/
namespace Akita.CeilingLoss
open RatioDirection RatioScale
variable {I : Type} [Fintype I]

/--
id: F5174
from: [I0685, I0707, F4778, F5170, F5173, E05028]
keywords: [step criterion, distortion transfer, radius, relative error]

An integer spacing check dominates the loss from overshoot.
-/
theorem compare (b d u A B : ℝ) (hb : 1≤b) (hd : 0<d)
    (hB : 0≤B) (gap : u*(4*b^2+1)≤b*d)
    (lossBound : (d-u)^2*A≤(d+u)^2*B) :
    (4*b^2-2*b+1)*A≤(4*b^2+2*b+1)*B := by
  have pos : 0<b := by linarith only [hb]
  have l : 0<4*b^2-2*b+1 := by nlinarith [sq_nonneg (4*b-1)]
  have lt : u<d := by
    apply lt_of_mul_lt_mul_right _ (show 0≤4*b^2+1 by positivity)
    exact gap.trans_lt (by
      rw [mul_comm b d]
      exact mul_lt_mul_of_pos_left (by nlinarith only [hb]) hd)
  have co : (4*b^2-2*b+1)*(d+u)^2≤(4*b^2+2*b+1)*(d-u)^2 := by
    linarith only [mul_le_mul_of_nonneg_left gap hd.le,mul_nonneg pos.le (sq_nonneg u)]
  apply le_of_mul_le_mul_left _ (pow_pos (sub_pos.mpr lt) 2)
  linear_combination (4*b^2-2*b+1)*lossBound + B*co

/--
id: F5175
from: [I0685, I0705, I0707, F4774, F4778, F5169, F5173, F5174, E05028, E05029]
keywords: [relative guarantee, ceiling, coarse grid, integer trial, full comparator]

The grid may approach the true scale or overshoot it. Under the
stated spacing condition neither case costs any extra factor.
-/
theorem relative (x h y z : I → ℤ) (R p q b d Δ : ℤ) (a : ℝ)
    (hr : 0<R) (hb : 0<b) (ha : 0<a)
    (base : R^2=Fintype.card I*b^2) (rad : a^2*R^2=(RatioDirection.norm x:ℝ))
    (c : cert x y R p q) (hd : 0<d) (up : p≤d*q) (near : code x d 1=h)
    (step : 0≤Δ) (start : (d-Δ)*q≤p) (room : 2*R*Δ*(4*b^2+1)≤b*d) :
    (4*(b:ℝ)^2-2*b+1)*loss x h a≤(4*(b:ℝ)^2+2*b+1)*loss x z a := by
  rcases le_total (d:ℝ) a with le|ge
  · exact RayApproach.approach _ _ _ _ _ _ _ _ _ _ hr hb ha base rad c hd up near le
  have tiny : 2*R*Δ≤d := by
    apply le_of_mul_le_mul_right _ hb
    exact (mul_le_mul_of_nonneg_left (show b≤4*b^2+1 by nlinarith only [hb])
      (show 0≤2*R*Δ by positivity)).trans (by rw [mul_comm d b]; exact room)
  have gap : |(d:ℝ)-a|≤Δ := by
    rw [abs_of_nonneg (sub_nonneg.mpr ge)]
    have pos : (0:ℝ)<q := by exact_mod_cast c.2.1
    have z0 : ((d:ℝ)-Δ)*q≤p := by exact_mod_cast start
    have f := (offset _ _ _ _ _ _ hr ha rad c).1
    apply le_of_mul_le_mul_right _ pos
    linarith only [z0,f]
  have k := SeparatedLoss.perturb x h z R d Δ a hr hd ha rad near step tiny gap
  exact compare (b:ℝ) d (2*R*Δ) _ _ (by exact_mod_cast (show 1≤b by omega))
    (by positivity) (by unfold loss; positivity) (by exact_mod_cast room) k

/--
id: F5176
from: [I0685, I0695, I0705, I0706, I0707, F5166, F5175, E05028]
keywords: [concrete scale band, relative squared error, full field packet, normalized direction]

Every accepted output above this smaller threshold satisfies the
old sharp comparison against every integer vector at the real scale.
-/
theorem packet {J : Type*} [Fintype J]
    (x y s u : J → CeilingEnergy.Row) (d t c r p q v w : J → ℤ)
    (cfg : CeilingPacket.setup x d t c r)
    (valid : CeilingPacket.field x s u d t c r v w)
    (opt : ∀ i, cert (x i) (y i) 8192 (p i) (q i))
    (i : J) (lo : 16777280≤d i) (z : CeilingEnergy.Row) (a : ℝ)
    (ha : 0<a) (rad : a^2*8192^2=(RatioDirection.norm (x i):ℝ)) :
    261633*loss (x i) (TernaryRow.current (s i)) a≤262657*loss (x i) z a := by
  have out := (CeilingPacket.output x (fun j => TernaryRow.current (s j)) y d t c r p q
    cfg opt).mp ⟨s,u,v,w,valid,fun _ => rfl⟩ i
  have e := relative (x i) (TernaryRow.current (s i)) (y i) z 8192 (p i) (q i) 256 (d i) 1 a (by decide : (0:ℤ)<8192)
    (by decide) ha (by norm_num) (by norm_num at rad ⊢; exact rad) (opt i)
    (by omega) out.1.2 out.2 (by decide) out.1.1.le (by omega)
  norm_num at e
  exact e

end Akita.CeilingLoss
