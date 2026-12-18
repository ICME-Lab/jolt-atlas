import Akita.TraceGrid
import Akita.ShortRebuild
import Akita.Fold59

/-! I0763. A full low block shares the pole. The inherited selector
chooses the transmitted endpoint even when it is zero. -/
namespace Akita.WeightedGrid
open Finset LowProjection TraceLayout TraceGrid ShortRebuild
variable {I F : Type*} [Field F]

def leaf (z : F) (a : F × F) := (z-a.1,z-a.2)

/--
id: F5671
from: [I0763, F5574, E05393]
keywords: [weighted curvature, marked pole, differences, selected endpoint]

Both first curvatures and the three statistics for the second
curvature are independent of a common shift.
-/
theorem curves (r z : F) (a b c d : F × F) :
    curv (leaf z a) (leaf z b) = curv a b ∧
    curv (leaf z c) (leaf z d) = curv c d ∧
    curv (line r (leaf z a) (leaf z b)) (line r (leaf z c) (leaf z d)) =
      interp r (curv a c) (curv b d) (p (d-c-b+a)) := by
  simp only [curv,leaf,line,p,mix,interp,Prod.fst_sub,Prod.snd_sub,Prod.fst_add,Prod.snd_add]
  refine ⟨?_,?_,?_⟩ <;> ring

def corner (s : Finset I) (w : I → F) (z : F) (a : I → F × F) :=
  z*z - z*(∑ i ∈ s, w i * ((a i).1 + (a i).2)) + ∑ i ∈ s, w i * p (a i)
def edge (s : Finset I) (w : I → F) (a b : I → F × F) :=
  ∑ i ∈ s, w i * curv (a i) (b i)

/--
id: F5672
from: [I0763, F0410, F1509, F5671]
keywords: [pole restoration, weighted sum, short product, sum to one]

Two short sums per selected corner and a shared curvature
suffice. The constant uses the entire normalized low block.
-/
theorem endpoint (s : Finset I) (w : I → F) (one : ∑ i ∈ s, w i = 1)
    (r z : F) (a b : I → F × F) :
    (∑ i ∈ s, w i * p (line r (leaf z (a i)) (leaf z (b i)))) =
      interp r (corner s w z a) (corner s w z b) (edge s w a b) := by
  have eq (x : I → F × F) :
      corner s w z x = ∑ i ∈ s, w i * p (leaf z (x i)) := by
    have top : z*z = ∑ i ∈ s, w i * (z*z) := by rw [← sum_mul,one,one_mul]
    unfold corner
    rw [top,mul_sum,← sum_sub_distrib,← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    simp only [p,leaf]
    ring
  rw [eq,eq]
  simp only [edge,interp,sum_mul,← sum_sub_distrib,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [line,leaf,mix,p,curv,Prod.fst_sub,Prod.snd_sub]
  ring

/--
id: F5673
from: [I0763, F1301, F5575, F5671, F5672]
keywords: [nine statistics, two ordered rounds, endpoint choice, zero selector]

Nine weighted short statistics recover the first message,
the selected endpoint and the next curvature for every inherited
second coordinate. Only the latter two results depend on r.
-/
theorem messages [DecidableEq F] (s : Finset I) (w : I → F)
    (one : ∑ i ∈ s, w i = 1) (y r z : F) (a b c d : I → F × F) :
    (∑ i ∈ s, w i * mix y (curv (leaf z (a i)) (leaf z (b i)))
                              (curv (leaf z (c i)) (leaf z (d i)))) =
      mix y (edge s w a b) (edge s w c d) ∧
    (∑ i ∈ s, w i * (if y=0 then p (line r (leaf z (c i)) (leaf z (d i)))
                      else p (line r (leaf z (a i)) (leaf z (b i))))) =
      (if y=0 then interp r (corner s w z c) (corner s w z d) (edge s w c d)
       else interp r (corner s w z a) (corner s w z b) (edge s w a b)) ∧
    (∑ i ∈ s, w i * curv (line r (leaf z (a i)) (leaf z (b i)))
        (line r (leaf z (c i)) (leaf z (d i)))) =
      interp r (edge s w a c) (edge s w b d)
        (∑ i ∈ s, w i * p (d i-c i-b i+a i)) := by
  refine ⟨?_,?_,?_⟩
  · simp only [edge,mix,mul_sum,← sum_add_distrib,← sum_sub_distrib]
    refine sum_congr rfl fun i _ => ?_
    rw [(curves r z (a i) (b i) (c i) (d i)).1,
      (curves r z (a i) (b i) (c i) (d i)).2.1]
    ring
  · by_cases h : y=0
    · simp only [if_pos h]; exact endpoint s w one r z c d
    simp only [if_neg h]; exact endpoint s w one r z a b
  simp only [interp,edge,sum_mul,← sum_sub_distrib,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [(curves r z (a i) (b i) (c i) (d i)).2.2]
  unfold interp
  ring

/--
id: F5674
from: [I0763, F5576]
keywords: [unsigned restoration, equality weights, two coins, shifted leaf]

The restored value is one shifted four-term unsigned dot,
with no assumptions on either draw.
-/
theorem restore (z r s a b c d : F) :
    mix s (mix r (z-a) (z-b)) (mix r (z-c) (z-d)) =
    z - ((1-r)*(1-s)*a+r*(1-s)*b+(1-r)*s*c+r*s*d) := by
  unfold mix
  ring

/--
id: F5675
from: [I0763, F1292, F1296, F1297, F1298, F5674]
keywords: [unsigned dot, four terms, 20-bit word, limb carry]

Four unsigned range words may have twenty bits. Both radix
sums stay below 2^54 and the one final addition is canonical.
-/
theorem small (s : Finset I) (w a : I → ℕ) (size : s.card ≤ 4)
    (hw : ∀ i ∈ s, w i < 2^64) (ha : ∀ i ∈ s, a i < 2^20) :
    let l := coord s (low ∘ w) a
    let h := coord s (high ∘ w) a
    l < 2^54 ∧ h < 2^54 ∧ plus (lower l h) (upper h) = coord s w a % RoundTie.P := by
  have bound (x : I → ℕ) (ok : ∀ i ∈ s, x i < base) : coord s x a < 2^54 := by
    calc
      _ ≤ ∑ _i ∈ s, (base-1)*(2^20-1) :=
        sum_le_sum fun i hi => Nat.mul_le_mul (Nat.le_sub_one_of_lt (ok i hi))
          (Nat.le_sub_one_of_lt (ha i hi))
      _ < _ := by rw [sum_const,smul_eq_mul]; unfold base; omega
  have l := bound (low ∘ w) (fun _ _ => Nat.mod_lt _ (by decide))
  have h := bound (high ∘ w) (fun i hi => by
    have := hw i hi
    simp only [Function.comp_apply,high,base]
    omega)
  refine ⟨l,h,?_⟩
  dsimp only
  rw [correction,ShortRebuild.split s w a,replaceHigh,Nat.add_mul_mod_self_left]
  · unfold high base at h
    unfold lower high base RoundTie.P
    omega
  unfold upper low base RoundTie.P
  omega

/--
id: F5676
from: [I0763, E05395]
keywords: [biased accumulator, signed difference, partition of unity, delayed reduction]

Add a shared bias to every statistic before the local dot.
Subtract it once per full normalized block.
-/
theorem unbiased (s : Finset I) (w v : I → F) (one : ∑ i ∈ s, w i = 1) (bias : F) :
    (∑ i ∈ s, w i * (v i+bias)) - bias = ∑ i ∈ s, w i * v i := by
  simp only [mul_add,sum_add_distrib,← sum_mul,one,one_mul,add_sub_cancel_right]

/--
id: F5677
from: [I0763, E05395]
keywords: [twenty-bit operands, mixed difference, shift, unsigned statistic]

A product of two mixed differences fits the common bias window.
Each factor may use four unrelated unsigned words.
-/
theorem statistic (a b c d e f g h : ℤ)
    (ha : 0 ≤ a ∧ a < 2^20) (hb : 0 ≤ b ∧ b < 2^20)
    (hc : 0 ≤ c ∧ c < 2^20) (hd : 0 ≤ d ∧ d < 2^20)
    (he : 0 ≤ e ∧ e < 2^20) (hf : 0 ≤ f ∧ f < 2^20)
    (hg : 0 ≤ g ∧ g < 2^20) (hh : 0 ≤ h ∧ h < 2^20) :
    let t := (a-b-c+d)*(e-f-g+h)
    0 ≤ t+2^42 ∧ t+2^42 < 2^43 := by
  have H : |(a-b-c+d)*(e-f-g+h)| ≤ (2^21-1)*(2^21-1) := by
    rw [abs_mul]
    exact mul_le_mul (abs_le.mpr (by omega)) (abs_le.mpr (by omega))
      (abs_nonneg _) (by decide)
  have := abs_le.mp H
  dsimp only
  omega

/--
id: F5678
from: [I0763, F5677, E05395]
keywords: [unsigned dot, 128-bit carry, full suffix, extension coordinate]

Even a full low suffix fits an unreduced 128-bit accumulator.
-/
theorem wide (s : Finset I) (w v : I → ℕ) (n : s.card ≤ 4096)
    (hw : ∀ i ∈ s, w i < 2^64) (hv : ∀ i ∈ s, v i < 2^43) :
    (∑ i ∈ s, w i * v i) < 2^119 := by
  calc
    _ ≤ ∑ _i ∈ s, (2^64-1)*(2^43-1) :=
      sum_le_sum fun i hi => Nat.mul_le_mul (Nat.le_sub_one_of_lt (hw _ hi))
        (Nat.le_sub_one_of_lt (hv _ hi))
    _ < _ := by rw [sum_const,smul_eq_mul]; omega

end Akita.WeightedGrid
