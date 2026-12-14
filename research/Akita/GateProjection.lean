import Akita.Transcript
import Akita.SlotWindows
import Akita.Reciprocals

/-! I0191. Reduce the gate at a separate piece point. Return from
the new check to the six existing physical digit coordinates.
All risk bounds are conditional on fixed tables and correct openings. -/
namespace Akita.GateProjection
open Finset Suffix Transcript Polynomial
variable {F : Type*} [Field F] {n : ℕ}

/--
id: F1181
from: [I0191]
keywords: [physical addresses, panel packing, signed digits]

Three blocks of 21 consecutive lanes admit a unique block and lane below the spare address.
-/
theorem layout (i j : ℕ) (hi : i < 3) (hj : j < 21) :
    21*i+j < 63 ∧ (21*i+j)/21 = i ∧ (21*i+j)%21 = j := by
  omega

/--
id: F1182
from: [I0191]
keywords: [power of two, physical addresses, counterexample]

The stride 21 is not a power of two and changes the low four bits between blocks.
-/
theorem obstruction :
    (21:ℕ)%16 = 5 ∧ (21:ℕ)/16 = 1 ∧ (2*21:ℕ)%16 = 10 ∧
    ¬∃ k : ℕ, 2^k = 21 := by
  refine ⟨by decide,by decide,by decide,?_⟩
  rintro ⟨k,h⟩
  by_cases e : k = 0
  · simp [e] at h
  obtain ⟨k,rfl⟩ := Nat.exists_eq_succ_of_ne_zero e
  rw [pow_succ] at h
  omega

/--
id: F1183
from: [I0191]
keywords: [gate coefficients, range test, linearity]

Multiplying every tag by the gate weight at the Boolean pieces preserves the sum with a constant outer weight.
-/
theorem normalize {I : Type*} (s : Finset I) (w : F) (tag term : I → F) :
    w * (∑ i ∈ s, tag i * term i) =
      1 * ∑ i ∈ s, (w * tag i) * term i := by
  simp [mul_sum, mul_assoc]

/--
id: F1184
from: [I0191]
keywords: [counterexample, multilinear extension, interpolation]

Interpolating a product of public weights can differ from multiplying their separate interpolants.
-/
theorem notSeparate :
    let r : ℚ := 1/2
    LowProjection.mix r 0 1 * LowProjection.mix r 1 0 ≠ LowProjection.mix r (0*1) (1*0) := by
  norm_num [LowProjection.mix]

/--
id: F1185
from: [I0191]
keywords: [degree nine, range test, sumcheck]

A single linear effective weight on a degree-eight check preserves the degree-nine bound when accumulated.
-/
theorem degreeOne (x y z : F[X]) (hx : x.natDegree ≤ 1)
    (hy : y.natDegree ≤ 8) (hz : z.natDegree ≤ 9) :
    (z + x*y).natDegree ≤ 9 := by
  exact (natDegree_add_le _ _).trans <| max_le hz <|
    natDegree_mul_le.trans (Nat.add_le_add hx hy)

/--
id: F1186
from: [I0191, F1185]
keywords: [sumcheck, degree nine, linear projection]

A projected product of two affine factors can use the existing degree-nine sample grid.
-/
theorem degreeTwo (x y z : F[X]) (hx : x.natDegree ≤ 1)
    (hy : y.natDegree ≤ 1) (hz : z.natDegree ≤ 9) :
    (z + x*y).natDegree ≤ 9 :=
  degreeOne x y z hx (hy.trans (by decide)) hz

/--
id: F1187
from: [I0191]
keywords: [signed digits, multilinear extension, padding]

Subtracting four times the mass of the real pieces exactly recovers the projected signed linear form.
-/
theorem rebias {I J : Type*} (s : Finset I) (d : Finset J) (a : I → F)
    (h : I → J → F) (v r : J → F)
    (correct : ∀ j ∈ d, v j = ∑ i ∈ s, a i * (h i j + 4)) :
    (∑ j ∈ d, (v j - 4 * ∑ i ∈ s, a i) * r j) =
      ∑ i ∈ s, ∑ j ∈ d, h i j * (a i * r j) := by
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun j hj => ?_
  rw [correct j hj,mul_sum,← sum_sub_distrib,sum_mul]
  exact sum_congr rfl fun i _ => by ring

/--
id: F1188
from: [I0191, F1167]
keywords: [signed digits, zero coefficient, panel packing]

An arbitrary final plane has no effect on a linear read with weight zero at address 63.
-/
theorem spare (h a : ℕ → F) (zero : a 63 = 0) :
    (∑ i ∈ range 64, h i * a i) =
      ∑ b ∈ range 3, ∑ j ∈ range 21, h (b*21+j) * a (b*21+j) := by
  change (∑ i ∈ range (63+1), h i * a i) = _
  rw [sum_range_succ,zero,mul_zero,add_zero]
  exact SlotAxes.blocks 3 21 (fun i => h i * a i)

noncomputable section

/--
id: F1189
from: [I0191]
keywords: [affine error, signed digits, projection]

The common correction for the shifted digits cancels from the difference between a reported projection and its true value.
-/
theorem dotError (a v r : Fin n → F) (m : F) :
    (∑ j, (v j - 4*m)*r j) - (∑ j, (a j - 4*m)*r j) =
    AffineBatch.form (v-a) r := by
  rw [← sum_sub_distrib]
  change _ = ∑ i, r i * (v i - a i)
  exact sum_congr rfl fun j _ => by ring

/--
id: F1190
from: [I0191]
keywords: [challenge order, adaptive cancellation, counterexample]

Choosing two projection errors after seeing any nonzero pair of lane weights allows an undetected nonzero error.
-/
theorem order (a b : F) :
    (a ≠ 0 ∨ b ≠ 0) → ∃ x y : F, (x ≠ 0 ∨ y ≠ 0) ∧ x*a + y*b = 0 := by
  intro h
  exact ⟨b, -a, h.elim (fun v => Or.inr (neg_ne_zero.mpr v)) Or.inl, by ring⟩

variable [Fintype F] [DecidableEq F]

/--
id: F1191
from: [I0191, F0945]
keywords: [lane projection, conditional soundness, affine error]

If the constant or the vector is nonzero, a fresh linear batch with any number of lanes costs at most one field unit.
-/
theorem affineLane (c : F) (d : V F n) (nonzero : d ≠ 0 ∨ c ≠ 0) :
    bound (Q F) 1 (univ.filter (fun u => c + AffineBatch.form d u = 0)) := by
  by_cases z : d = 0
  · have ne := nonzero.resolve_left (not_not.mpr z)
    simp [z, AffineBatch.form,ne,bound]
  obtain ⟨i,h⟩ := Function.ne_iff.mp z
  exact Reciprocals.affine c d i h _ (fun x hx => (mem_filter.mp hx).2)

/--
id: F1192
from: [I0191, F0535, F0609]
keywords: [adaptive sumcheck, degree nine, conditional soundness]

An adaptive sequence of n degree-nine discrepancy rounds can erase a fixed nonzero initial error on at most 9n field units.
-/
theorem erase (h : Good F 8) (t : Messages F 8 n) (z : F) (hz : z ≠ 0)
    (s : Finset (V F n)) (gone : ∀ r ∈ s, run t z r = 0) :
    bound (Q F) (n * 9) s := by
  have sub : s ⊆ roots (play h t z) :=
    fun r hr => mem_filter.mpr ⟨mem_univ _, lost h t z r hz (gone r hr)⟩
  exact (Nat.mul_le_mul_right _ (card_le_card sub)).trans (sums _)

abbrev Tail (F : Type*) (n : ℕ) := V F n × V F 21 × V F 6

structure Gate (F : Type*) [Field F] (n : ℕ) where
  delta : F
  inner : Messages F 8 n
  error : V F n → V F 21
  last : V F n → V F 21 → Messages F 8 6

def correct (g : Gate F n) (z : F) (t : Tail F n) :=
  let (x,v,r) := t
  (g.error x = 0 → run g.inner g.delta x = 0) ∧
  run (g.last x v) (z - g.delta + AffineBatch.form (g.error x) v) r = 0

/--
id: F1193
from: [I0191, F0534, F0535, F0609, F1191, F1192]
keywords: [nested sumcheck, projection, shared challenges, conditional soundness]

Given the endpoint and final consistency guards, the n-round projection, fresh lane batch and six remaining model rounds cost at most 9n+55 field units.
-/
theorem transfer (h : Good F 8) (g : Gate F n) (z : F) (hz : z ≠ 0)
    (s : Finset (Tail F n)) (ok : ∀ t ∈ s, correct g z t) :
    bound (Q F) (n*9 + (1+6*9)) s := by
  refine Suffix.join s (roots (play h g.inner g.delta)) (Q F) _ _ (sums _) ?_
  intro x hx
  have ne : g.error x ≠ 0 ∨ z-g.delta ≠ 0 ∨ (sectionAt s x) = ∅ := by
    by_cases diff : g.error x = 0
    · by_cases zero : z-g.delta = 0
      · right
        right
        refine eq_empty_iff_forall_notMem.mpr ?_
        rintro ⟨v,r⟩ hin
        have a := ok (x,v,r) (mem_filter.mp hin).2
        exact hx (mem_filter.mpr ⟨mem_univ _,lost h _ _ x
          (by rwa [← sub_eq_zero.mp zero]) (a.1 diff)⟩)
      · exact .inr (.inl zero)
    · exact .inl diff
  by_cases none : sectionAt s x = ∅
  · rw [none]
    simp [bound]
  have live : g.error x ≠ 0 ∨ z-g.delta ≠ 0 :=
    ne.imp_right fun y => y.resolve_right none
  refine Suffix.join _ _ _ _ _ (affineLane _ _ live) ?_
  intro v hv
  refine erase h (g.last x v) _ (fun e => hv (mem_filter.mpr ⟨mem_univ _,e⟩)) _ ?_
  exact fun r hr => (ok (x,v,r) (mem_filter.mp (mem_filter.mp hr).2).2).2

abbrev Draws (F : Type*) (n : ℕ) := V F 10 × V F 84 × V F 8 × Tail F n

set_option synthInstance.maxSize 2048 in
/--
id: F1194
from: [I0191, F0534, F0535, F0536, F0609, F0610, F1193]
keywords: [adaptive sumcheck, down projection, gate planes, conditional soundness]

The two original phases through round eighteen followed by the projected gate check cost at most 218+9n field units under the discrepancy model.
-/
theorem wholeBody (h : Good F 8) (d : Diagram F)
    (g : V F 10 → V F 84 → V F 8 → Gate F n) (z : F) (hz : z ≠ 0)
    (s : Finset (Draws F n))
    (accept : ∀ x v y t, (x,v,y,t) ∈ s →
      correct (g x v y) (run (d.second x v) (startEight d z x v) y) t) :
    bound (Q F) (10*9 + (1 + (8*9 + (n*9 + (1+6*9))))) s := by
  refine Suffix.join s (roots (play h d.first z)) _ _ _ (sums _) ?_
  intro x hx
  have nz : run d.first z x ≠ 0 := fun e =>
    hx (mem_filter.mpr ⟨mem_univ _,lost h _ _ _ hz e⟩)
  refine Suffix.join _ _ _ _ _ (Suffix.affine _ _ (downNonzero d z x nz)) ?_
  intro v hv
  refine Suffix.join _ _ _ _ _ (sums (play h (d.second x v) (startEight d z x v))) ?_
  intro y hy
  have middle : run (d.second x v) (startEight d z x v) y ≠ 0 := fun e =>
    hy (mem_filter.mpr ⟨mem_univ _,lost h _ _ _ (fun k => hv (mem_filter.mpr ⟨mem_univ _,k⟩)) e⟩)
  refine transfer h (g x v y) _ middle _ ?_
  intro t ht
  exact accept x v y t (by simpa only [sectionAt,mem_filter,mem_univ,true_and] using ht)

/--
id: F1195
from: [I0191]
keywords: [Qwen3-0.6B, gate planes, communication, conditional soundness]

At 38 panels the reduction saves 111,440 bytes. Adding a separate 32-unit initial allowance gives 331 units, between the 119-bit and 120-bit thresholds for this conditional estimate.
-/
theorem accounting :
    38 * 9 * 21 = 7182 ∧ 1+9*9+21+114 = 217 ∧
    (7182-217)*16 = 111440 ∧ 124960-111440 = 13520 ∧
    32 + (10*9 + (1 + (8*9 + (9*9 + (1+6*9))))) = 331 ∧
    331*2^119 < (2^64-59:ℕ)^2 ∧ (2^64-59:ℕ)^2 < 331*2^120 := by decide

end
end Akita.GateProjection
