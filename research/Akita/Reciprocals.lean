import Akita.NormRows
import Akita.ChannelSlots

/-! I0170. Use the residual energy directly in a virtual row.
The second encoding of the scale is read only as a field value. -/
namespace Akita.Reciprocals
open Finset NormRows

def left (s h : ℤ) := 4*s+4295-h^2
def right (s h : ℤ) := 2*h-left s h

/--
id: F0934
from: [I0170, F0846]
keywords: [residual energy, integer lift, norm distances]

The residual radicand lies between the two extreme Q/K radicands even when the energy is not divisible by eight.
-/
theorem bounds (s h q : ℤ) (hs : 0 ≤ s ∧ s ≤ 2^56)
    (hh : 0 ≤ h ∧ h < 2^31) (hq : 0 ≤ q ∧ q < 2^25) :
    |left s h| ≤ 2^62 ∧ |right s h| ≤ 2^62 ∧ |C h q| ≤ 2^62 ∧ |D h q| ≤ 2^62 := by
  obtain ⟨a,b,c,d⟩ := safe 0 h q (by decide) hh hq
  obtain ⟨e,f,_⟩ := safe (2^53) h q (by decide) hh hq
  refine ⟨?_,?_,c,d⟩ <;> simp only [left,right,B,A,abs_le] at * <;> omega

/--
id: F0935
from: [I0170, F0845, F0934]
keywords: [integer square root, nearest reciprocal, Q10 normalization, uniqueness]

Accepted distances imply the exact floor root and rounded reciprocal at the residual scale.
-/
theorem uniqueScale (s h q : ℤ) (hs : 0 ≤ s ∧ s ≤ 2^56)
    (hh : 0 ≤ h ∧ h < 2^31) (hq : 0 ≤ q ∧ q < 2^25)
    (a : checked (left s h)) (b : checked (right s h)) (c : checked (C h q)) (d : checked (D h q)) :
    0 < h ∧ (h^2 ≤ 4*s+4295 ∧ 4*s+4295 < (h+1)^2) ∧ q = (2^31+h)/(2*h) := by
  obtain ⟨e,f,g,k⟩ := bounds s h q hs hh hq
  have l := (decode _ e a).1
  have r := (decode _ f b).1
  have u := (decode _ g c).1
  have v := (decode _ k d).1
  unfold right left at r
  unfold left at l
  unfold D C at v
  unfold C at u
  have hp : 0 < 2*h := by omega
  refine ⟨by omega, ⟨by omega, by nlinarith⟩, ?_⟩
  apply le_antisymm ((Int.le_ediv_iff_mul_le hp).mpr (by linarith))
  have : (2^31+h)/(2*h) < q+1 := (Int.ediv_lt_iff_lt_mul hp).mpr (by linarith)
  omega

/--
id: F0936
from: [I0170, F0672, F0674, F0935]
keywords: [hidden state, bounded coordinate, virtual byte, RMSNorm]

A full bounded hidden row needs no supplied energy to establish the coordinate bound used by the virtual byte.
-/
theorem hidden (x : Fin 1024 → ℤ) (cap : ∀ i, |x i| ≤ 2^23) (h q : ℤ)
    (hh : 0 ≤ h ∧ h < 2^31) (hq : 0 ≤ q ∧ q < 2^25)
    (a : checked (left (Residue.energy x) h)) (b : checked (right (Residue.energy x) h))
    (c : checked (C h q)) (d : checked (D h q)) (i : Fin 1024) :
    2*|x i| ≤ h ∧ |x i*q| ≤ 2^30 := by
  obtain ⟨lo,hi⟩ := Residue.energyBound x cap i
  obtain ⟨hp, rt, div⟩ := uniqueScale _ _ _ ⟨(sq_nonneg _).trans lo,hi⟩ hh hq a b c d
  exact Residue.selfBound _ _ _ _ lo hi hp rt div

/--
id: F0937
from: [I0170, F0844, F0848]
keywords: [completeness, integer rounding, residual energy, radix 255]

Three centered radix-255 slots suffice even at zero energy, as do the original eight short limbs and four virtual distances.
-/
theorem completeScale (s h : ℤ) (hs : 0 ≤ s ∧ s ≤ 2^56) (hn : 0 ≤ h)
    (root : h^2 ≤ 4*s+4295 ∧ 4*s+4295 < (h+1)^2) :
    let q := (2^31+h)/(2*h)
    h ≤ 2^29 ∧ (0 ≤ q ∧ q < 255^3) ∧ checked (left s h) ∧ checked (right s h) ∧
      checked (C h q) ∧ checked (D h q) := by
  have lo : 65 ≤ h := by
    by_contra! bad
    have := pow_le_pow_left₀ (show 0 ≤ h+1 by omega) (show h+1 ≤ 65 by omega) 2
    linarith [root.2]
  have hi : h ≤ 2^29 := by
    by_contra! bad
    have := pow_le_pow_left₀ (show (0:ℤ) ≤ 2^29+1 by decide) (show 2^29+1 ≤ h by omega) 2
    linarith [root.1]
  have hp : 0 < 2*h := by omega
  generalize hq : (2^31+h)/(2*h) = q
  have u : q*(2*h) ≤ 2^31+h := (Int.le_ediv_iff_mul_le hp).mp hq.ge
  have v : 2^31+h < (q+1)*(2*h) := (Int.ediv_lt_iff_lt_mul hp).mp (by omega)
  have nn : 0 ≤ q := by rw [← hq]; exact Int.ediv_nonneg (by omega) hp.le
  have cap : q < 255^3 := by
    rw [← hq]
    exact (Int.ediv_lt_iff_lt_mul hp).mpr (by linarith)
  refine ⟨hi, ⟨nn,cap⟩, encode _ ?_, encode _ ?_, encode _ ?_, encode _ ?_⟩
  all_goals simp only [left, right, C, D]
  all_goals constructor <;> nlinarith [root.1, root.2]

/--
id: F0938
from: [I0170, F0843, F0937]
keywords: [centered digit, radix 255, signed slot, decomposition]

The two honest encodings give exactly the same integer, with absolute value at most 127 in each auxiliary slot.
-/
theorem digits (h q : ℤ) (hh : 0 ≤ h ∧ h ≤ 2^29) (hq : 0 ≤ q ∧ q < 255^3) :
    let a := q%255 - 127
    let b := (q/255)%255 - 127
    let c := q/65025 - 127
    word (q%256) ∧ word (q/256) ∧ q = q%256+2^8*(q/256) ∧
      |a| ≤ 127 ∧ |b| ≤ 127 ∧ |c| ≤ 127 ∧ q = 8290687 + a + 255*b + 65025*c := by
  obtain ⟨_,_,l,u,_,e⟩ := pack h q hh (by omega)
  refine ⟨l,u,e,?_⟩
  simp only [abs_le]
  omega

/--
id: F0939
from: [I0170]
keywords: [early division, floor root, counterexample]

The constant in the radicand does not let one round S/8 in advance.
-/
theorem notDivisible :
    67^2 ≤ (4:ℤ)*49+4295 ∧ 4*(49:ℤ)+4295 < 68^2 ∧
    66^2 ≤ 32*((49:ℤ)/8)+4295 ∧ 32*((49:ℤ)/8)+4295 < 67^2 := by decide

variable {F I J : Type*} [Field F]

/--
id: F0940
from: [I0170, F0852]
keywords: [mixed terminal, sum of squares, virtual slacks]

In the low-distance row the residual square receives four times the difference of the two first weights.
-/
theorem squares (s : Finset I) (x : I → F) (h q a b c d v : F) :
    let u := 4*(∑ i ∈ s, x i^2)+4295-h^2
    v*(a*u+b*(2*h-u)+c*(2^31+h-2*q*h)+d*(2*h-1-(2^31+h-2*q*h))) =
      v*((a-b)*(4295-h^2) + 2*b*h + (c-d)*(2^31+h-2*q*h) + d*(2*h-1)) +
        ∑ i ∈ s, (4*v*(a-b)) * x i^2 := by
  rw [← mul_sum]
  ring

/--
id: F0941
from: [I0170, F0912]
keywords: [copy constraint, digit offset, rank-one projection]

The known digit offset and one signed projection enter a mixed target without any added scalar.
-/
theorem copyTarget (s : Finset I) (t : Finset J) (u : I → F) (v : J → F)
    (q a : I → J → F) (bias actual expected : F) :
    (actual + (∑ i ∈ s, ∑ j ∈ t, u i*v j*q i j) -
      (expected + (∑ i ∈ s, ∑ j ∈ t, u i*v j*a i j) +
        bias*(∑ i ∈ s, u i)*(∑ j ∈ t, v j))) =
    (actual-expected) + ∑ i ∈ s, ∑ j ∈ t, u i*(v j*(q i j - (bias + a i j))) := by
  simp only [mul_sum, sum_mul, mul_sub, mul_add, sum_sub_distrib, sum_add_distrib]
  simp_rw [show ∀ i j, u i * (v j * bias) = bias * u i * v j by intros; ring,
           show ∀ i j, u i * (v j * q i j) = u i * v j * q i j by intros; ring,
           show ∀ i j, u i * (v j * a i j) = u i * v j * a i j by intros; ring]
  rw [show (∑ j ∈ t, ∑ i ∈ s, bias * u i * v j) =
        ∑ i ∈ s, ∑ j ∈ t, bias * u i * v j from sum_comm]
  ring

/--
id: F0942
from: [I0170, F0853, F0941]
keywords: [adaptive linear query, residual deficit, shift]

After the ordinary state check the exact deficit specifies an adaptive read of signed slots with a known shift.
-/
theorem delayed (s : Finset I) (t : Finset J) (w x : I → F) (a q : I → J → F)
    (b : J → F) (v r bias : F)
    (h : v = r + ∑ i ∈ s, w i*x i*(∑ j ∈ t, b j*(a i j*(bias+q i j)))) :
    v-r-(∑ i ∈ s, ∑ j ∈ t, (w i*x i*a i j*b j)*bias) =
      ∑ i ∈ s, ∑ j ∈ t, (w i*x i*a i j*b j)*q i j := by
  rw [carry s t w x a (fun i j => bias + q i j) b v r h]
  simp_rw [mul_add, sum_add_distrib]
  ring

/--
id: F0943
from: [I0170, F0854]
keywords: [factored coefficient, Boolean product, row terminal]

Two weighted reads over the same stage and time vectors have a factored coefficient at the row terminal.
-/
theorem terminal (s : Finset I) (t : Finset J) (u a c : I → F) (v b r : J → F) :
    (∑ i ∈ s, ∑ j ∈ t, c i*r j*(u i*v j + a i*b j)) =
      (∑ i ∈ s, c i*u i)*(∑ j ∈ t, r j*v j) +
      (∑ i ∈ s, c i*a i)*(∑ j ∈ t, r j*b j) := by
  simp_rw [mul_add, sum_add_distrib]
  rw [factors, factors]

/--
id: F0944
from: [I0170, F0853]
keywords: [weighted read, product extension, counterexample]

Knowing the scale at the ordinary time point cannot in general determine its weighted read.
-/
theorem missing :
    let atHalf := fun x y : ℚ => (x+y)/2
    atHalf 1 3 = atHalf 2 2 ∧ atHalf (1*1) (0*3) ≠ atHalf (1*2) (0*2) := by
  norm_num

/--
id: F0945
from: [I0170, F0314, F0317, F0536]
keywords: [finite field, affine residual, conditional soundness]

A scalar affine test at an arbitrary number of independent uniform coordinates costs at most one field unit.
-/
theorem affine [Fintype I] [DecidableEq I] [Fintype F] (c : F) (d : I → F)
    (i : I) (nz : d i ≠ 0) (accepted : Finset (I → F))
    (ok : ∀ x ∈ accepted, c + AffineBatch.form d x = 0) :
    Suffix.bound (Suffix.Q F) 1 accepted := by
  unfold Suffix.bound Suffix.Q
  rw [one_mul]
  by_contra! many
  have ne : accepted.Nonempty := by
    by_contra bad
    rw [not_nonempty_iff_eq_empty.mp bad, card_empty, zero_mul] at many
    omega
  obtain ⟨a, ha⟩ := ne
  obtain ⟨b, _, inside, top, _⟩ := AffineBatch.choose accepted a many
  obtain ⟨eq, _⟩ := AffineBatch.recover c d a b top (ok a ha) (fun u hu => ok _ (inside u hu))
  exact nz (congrFun eq i)

/--
id: F0946
from: [I0170, F0534, F0945]
keywords: [Freivalds, rank-one test, fixed discrepancy, conditional soundness]

Independent stage and time vectors hide a fixed nonzero discrepancy matrix, even with a fixed offset, on at most two field units of the full challenge space.
-/
theorem rankOne [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J]
    [Fintype F] [DecidableEq F] (c : F) (d : I → J → F)
    (i : I) (j : J) (nz : d i j ≠ 0) (accepted : Finset ((J → F) × (I → F)))
    (ok : ∀ x ∈ accepted, c + (∑ a, x.2 a * (∑ b, x.1 b*d a b)) = 0) :
    Suffix.bound (Suffix.Q F) 2 accepted := by
  let bad := univ.filter (fun y : J → F => AffineBatch.form (d i) y = 0)
  refine Suffix.join accepted bad _ 1 1 ?_ ?_
  · exact affine 0 (d i) j nz bad (fun _ hv => by rw [zero_add]; exact (mem_filter.mp hv).2)
  intro y hy
  let e := fun a => AffineBatch.form (d a) y
  have ne : e i ≠ 0 := fun h => hy (mem_filter.mpr ⟨mem_univ _, h⟩)
  exact affine c e i ne _ (fun x hx => ok (y,x) (mem_filter.mp hx).2)

/--
id: F0947
from: [I0170, F0946]
keywords: [antisymmetric matrix, challenge reuse, counterexample]

Reusing the same test vector on both axes would miss a fixed antisymmetric discrepancy.
-/
theorem transpose (x y : F) : x*(0*x+1*y)+y*((-1)*x+0*y) = 0 := by ring

/--
id: F0948
from: [I0170, O0033]
keywords: [slot reservation, wire bytes, Qwen3-0.6B, normalization]

Exact reserved positions and signed capacity for the three catalogs, including the removed byte count at full height.
-/
theorem capacity :
    28*24+57 ≤ 1024 ∧ 3*57 = 171 ∧
    8*1024-171 = 8021 ∧ 12*1024-171 = 12117 ∧ 20*1024-171 = 20309 ∧
    57*8*1024 = 466944 := by decide

end Akita.Reciprocals
