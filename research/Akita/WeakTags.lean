import Akita.WeakCheckpoint
import Akita.AnchoredTags

/-! I0524. Secure integer type tags for a mixture of early and implicit
range leaves. A single word must satisfy all coefficient hypotheses. -/
namespace Akita.WeakTags
open Finset WeakCheckpoint PackedDivision
noncomputable section
variable {n d : ℕ}
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

/--
id: F3524
from: [I0524, F3245, E03689]
keywords: [Akita, field equality, coefficient packing, signed representative]

A pointwise match supplies a packing equality without lifting the field source.
-/
theorem repack (v : Fin n → F) (b : Fin n → ℤ)
    (h : ∀ i, v i = (b i:F)) : pack v = WeakDivision.image P b := by
  have e (i) : (repr v i : F) = (b i : F) := by
    simpa [WeakCheckpoint.repr] using h i
  simp only [pack,WeakDivision.image,OrbitProjection.side,e]

/--
id: F3525
from: [I0524, F3237, E03689]
keywords: [negacyclic convolution, coefficient packing, type shift, affine map]

The same signed wrap applies to the value and the type displacement.
-/
theorem affine (a r t : Fin n → ℤ) (k : ℤ) (i : Fin n) :
    conv a (fun j => r j + k*t j) i = conv a r i + k*conv a t i := by
  rw [conv,conv,conv,mul_sum,←sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  simp only [rotate,sign]
  split <;> ring

/--
id: F3526
from: [I0524, F0049, F3197, F3236, F3238, F3524, F3525, E03690]
keywords: [weak opening, convolution, deterministic tag, no wrap, product certificate]

The tag displacement vanishes after the short challenge multiplication
even though the original field word has no known small representative.
-/
theorem multiplied [NeZero n] (v : Fin n → F) (a r t z : Fin n → ℤ)
    (ha : ∑ i, |a i| ≤ 255) (hz : ∀ i, |z i| ≤ 1108343775)
    (hr : ∀ i, |r i| ≤ 32768) (ht : ∀ i, |t i| ≤ 16777216)
    (root : WeakDivision.image P a * pack v = WeakDivision.image P z)
    (eqn : ∀ i, v i = (r i:F) + 4294967296*(t i:F)) :
    ∀ i, conv a t i = 0 := by
  let b := fun i => r i + 4294967296*t i
  have h : (1:ℕ) • pack v = WeakDivision.image P b := by
    rw [one_smul]
    apply repack
    intro i
    simp [b, eqn]
  have hb (i) : |b i| ≤ 32768+4294967296*16777216 := by
    unfold b
    have rt := abs_le.mp (ht i)
    have rr := abs_le.mp (hr i)
    rw [abs_le]
    omega
  intro i
  have hh := certificate (P:=P) 1 a b z (pack v) root (by simpa using h) i
  have he := WeakDivision.integer 1 _ _ _ _ (hz i)
    (cost a b _ _ (by decide : (0:ℤ) ≤ 32768+4294967296*16777216) ha hb i)
    (P:=P) (by decide) hh
  have cr := abs_le.mp (cost a r _ _ (by decide : (0:ℤ) ≤ 32768) ha hr i)
  have cz := abs_le.mp (hz i)
  unfold b at he
  rw [affine] at he
  omega

/--
id: F3527
from: [I0524, F0049, F3199, F3237, F3239, F3526, E03689, E03690]
keywords: [Akita, weak product, type separation, base prime, lookup]

On a complete power-of-two word a nonzero multiplier of the stated mass
suffices. No inverse of the multiplier needs an integer bound.
-/
theorem secure (v : Fin (size d) → F) (a r t z : Fin (size d) → ℤ)
    (ne : a ≠ 0) (ha : ∑ i, |a i| ≤ 255) (hz : ∀ i, |z i| ≤ 1108343775)
    (hr : ∀ i, |r i| ≤ 32768) (ht : ∀ i, |t i| ≤ 16777216)
    (root : WeakDivision.image P a * pack v = WeakDivision.image P z)
    (eqn : ∀ i, v i = (r i:F) + 4294967296*(t i:F)) :
    ∀ i, t i = 0 ∧ v i = (r i:F) := by
  have zero := multiplied v a r t z ha hz hr ht root eqn
  have hn : ¬P ∣ (2:ℕ)^(d+3) := fun h =>
    (by decide : ¬P ∣ (2:ℕ)) (Carrier.prime64.dvd_of_dvd_pow h)
  have u := PackedDivision.unit (q:=P) d a 255 ⟨2305843009213693944,by decide⟩ hn
    2296021864060584341 (by decide) ne ha (by decide)
  have killed : WeakDivision.image P t = 0 := by
    apply u.mul_right_inj.mp
    rw [mul_zero,←multiply]
    simp [WeakDivision.image,OrbitProjection.side,zero]
  intro i
  have e := WeakDivision.decode _ killed i
  have h : t i = 0 := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs e (by
    have a' := abs_le.mp (ht i)
    unfold P
    omega)
  exact ⟨h,by simp [eqn,h]⟩

/--
id: F3528
from: [I0524, F0049, F2278, F3473, E03689, E03690]
keywords: [centered filter, weak representative, deterministic tag, interval lookup]

A prior loose signed representative suffices at the same spacing.
-/
theorem filtered (v r t : ℤ) (hv : |v| < 134217728) (hr : |r| ≤ 32768)
    (ht : |t| ≤ 16777216) (e : (v:F) = (r:F) + 4294967296*(t:F)) :
    t=0 ∧ v=r := by
  have h := AnchoredTags.spaced (p:=P) (M:=8388608) (B:=134250496) F 4294967296
    (by decide) (by decide) (by decide)
  have z := h t (r-v) ht (by rw [abs_le]; rw [abs_lt] at hv; rw [abs_le] at hr; omega)
    (by push_cast; rw [e]; ring)
  exact ⟨z.1,(sub_eq_zero.mp z.2).symm⟩

/--
id: F3529
from: [I0524, F2281, F3527, F3528, E03690]
keywords: [variable width, implicit residual, type counts, histogram]

Once every nonzero requested type is correct, a single upper count
prevents all untyped leaves from consuming typed keys.
-/
theorem saturate {J : Type*} (s : Finset J) (t u : J → ℤ)
    (checked : ∀ i ∈ s, t i ≠ 0 → u i = t i)
    (count : #{i ∈ s | u i ≠ 0} ≤ #{i ∈ s | t i ≠ 0}) :
    ∀ i ∈ s, u i = t i := by
  have sub : {i ∈ s | t i ≠ 0} ⊆ {i ∈ s | u i ≠ 0} := by
    intro i hi
    obtain ⟨ih,ht⟩ := mem_filter.mp hi
    exact mem_filter.mpr ⟨ih,by rwa [checked i ih ht]⟩
  have e := eq_of_subset_of_card_le sub count
  intro i hi
  by_cases hit : t i = 0
  · rw [hit]
    by_contra h
    have mem : i ∈ {i ∈ s | u i ≠ 0} := mem_filter.mpr ⟨hi,h⟩
    rw [←e] at mem
    exact (mem_filter.mp mem).2 hit
  · exact checked i hi hit

end
end Akita.WeakTags
