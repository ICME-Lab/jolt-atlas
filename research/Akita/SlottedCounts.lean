import Akita.LocalSlopes
import Akita.RootResiduals

/-! I0747. Replace independent offset coefficients by one equality vector
times a fresh scalar. Treat the four reserved positions explicitly. -/
namespace Akita.SlottedCounts
open Finset RowCheck Suffix Polynomial LocalSlopes LateResidues
variable {F I : Type*} [Field F] {k n : ℕ}
noncomputable section

def mask (e : Row k ≃ Fin n) (x : V F (k+1)) (j : Fin n) :=
  x 0 * eqWeight (fun i => x i.succ) (e.symm j)

variable [DecidableEq F] [Fintype F]

/--
id: F5561
from: [I0747, F0118, F0114]
keywords: [factored offsets, fresh scalar, equality vector, affine test]

An arbitrary permutation of the Boolean rows preserves the row test.
The additional scalar keeps the aggregate and the offsets distinct.
-/
theorem selector (e : Row k ≃ Fin n) (b : F) (h : V F n) (bad : h ≠ 0 ∨ b ≠ 0) :
    bound (Q F) (k+1)
      (univ.filter (fun x : V F (k+1) => b + AffineBatch.form h (mask e x) = 0)) := by
  have ne : b ≠ 0 ∨ ∃ i : Row k, h (e i) ≠ 0 := by
    by_contra! no
    refine bad.elim (fun nz => nz ?_) (fun nz => nz no.1)
    funext j
    simpa using no.2 (e.symm j)
  have a := RowCheck.risk b (fun i => h (e i)) ne univ
  simp only [Fintype.piFinset_univ,card_univ] at a
  have c := (div_le_div_iff₀ (by positivity) (by positivity)).mp a
  have eq (x : V F (k+1)) : AffineBatch.form h (mask e x) =
      x 0 * ∑ i, h (e i) * eqWeight (fun j => x j.succ) i := by
    change (∑ j, mask e x j * h j) = _
    rw [← Equiv.sum_comp e (fun j => mask e x j * h j),mul_sum]
    apply sum_congr rfl
    intro i _
    rw [mask,e.symm_apply_apply]
    ring
  simp only [eq]
  unfold bound Q V
  rw [Fintype.card_fun,Fintype.card_fin]
  exact_mod_cast c

/--
id: F5562
from: [I0747, F1438, F5561, F0534, F0663, F0664, F0665, F1027]
keywords: [conditional row, local residues, denominator, aggregate]

A single nonzero rational coefficient forces the factored test
except at its own poles, its cleared roots or an unlucky row point.
-/
theorem selected (e : Row k ≃ Fin n) (d : Finset F) (v : F → F) (a : F) (ha : a ∈ d) (hv : v a ≠ 0)
    (b : F → F) (h : F → V F n)
    (witness : ∀ z, (∑ t ∈ d, v t/(z-t)) ≠ 0 → h z ≠ 0 ∨ b z ≠ 0)
    (accept : Finset (F × V F (k+1))) (ok : ∀ x ∈ accept, x.1 ∉ d)
    (pass : ∀ x ∈ accept, b x.1 + AffineBatch.form (h x.1) (mask e x.2) = 0) :
    bound (Q F) (d.card+k) accept := by
  have nz := Poles.pole d v a ha hv
  have pos : 0 < d.card := card_pos.mpr ⟨a,ha⟩
  rw [show d.card+k=d.card-1+(k+1) from by omega]
  refine Suffix.join accept (Poles.clear d v).roots.toFinset _ _ _ ?_ ?_
  · exact Nat.mul_le_mul_right _ ((Multiset.toFinset_card_le _).trans
      ((card_roots' _).trans (Poles.degree d v)))
  intro z hz
  by_cases atPole : z ∈ d
  · exact ComparisonRisk.none _ _ _ fun u hu => ok (z,u) (mem_filter.mp hu).2 atPole
  have notRoot : (∑ t ∈ d, v t/(z-t)) ≠ 0 := by
    intro eq
    apply hz
    apply Multiset.mem_toFinset.mpr
    apply (mem_roots nz).mpr
    change (Poles.clear d v).eval z = 0
    rw [Poles.denominator d v z atPole, eq, zero_mul]
  have cap := selector e (b z) (h z) (witness z notRoot)
  refine (Nat.mul_le_mul_right _ (card_le_card ?_)).trans cap
  exact fun u hu => mem_filter.mpr ⟨mem_univ _, pass (z,u) (mem_filter.mp hu).2⟩

/--
id: F5563
from: [I0747, F1439, F1433, F1434, F1435, F1436, F1437, F5562, F0956, F1026]
keywords: [weighted table, local counts, actual support, ideal challenge]

For any wrong membership or weighted read, pay the local degree
and the number of slab index bits, irrespective of the total length.
-/
theorem risk (perm : Row k ≃ Fin n) {p : ℕ} [CharP F p] (s : Fin n → Finset I) (u w : I → F)
    (d : Finset F) (c : F → F) (m : Fin n → F → F) (e : F → F)
    (bmax : ℕ) (sizes : ∀ j, (s j).card ≤ bmax) (small : bmax < p)
    (wrong : (∃ j, ∃ i ∈ s j, u i ∉ d) ∨
      (∑ j, ∑ i ∈ s j, w i * e (u i)) ≠ ∑ a ∈ d, c a * e a)
    (accept : Finset (F × V F (k+1)))
    (pole : ∀ x ∈ accept, x.1 ∉ d)
    (keys : ∀ x ∈ accept, ∀ j, x.1 ∉ (s j).image u)
    (pass : ∀ x ∈ accept, check s u w d c m x.1 (mask perm x.2)) :
    bound (Q F) (bmax + d.card + k) accept := by
  let b := base s u w d c
  let h : F → V F n := fun z j => slope (s j) u d (m j) z
  have valid : ∀ x ∈ accept, b x.1 + AffineBatch.form (h x.1) (mask perm x.2) = 0 :=
    fun x hx => (affine s u w d c m _ _).mp (pass x hx)
  by_cases good : ∀ j, ∀ i ∈ s j, u i ∈ d
  · have ne := wrong.resolve_left (fun ⟨j,i,hi,miss⟩ => miss (good j i hi))
    obtain ⟨a,ha,bad⟩ := wrongRead s u w d c good e ne
    refine ComparisonRisk.grow _ (selected perm d (fun a => (∑ j, bins (s j) u w a) - c a) a ha bad b h ?_ accept pole valid) (by omega)
    intro z hz
    right
    have ev := supported s u w d c good (fun a => (z-a)⁻¹)
    unfold b base
    simp only [div_eq_mul_inv] at hz ⊢
    rw [ev]
    exact hz
  push Not at good
  obtain ⟨j,i,hi,miss⟩ := good
  have bad := missing (s j) u d (m j) i hi miss (lt_of_le_of_lt (sizes j) small)
  refine ComparisonRisk.grow _ (selected perm (poles (s j) u d) (fun a => mass (s j) u a - pad d (m j) a) (u i)
    (mem_union_left _ (mem_image_of_mem u hi)) bad b h ?_ accept ?_ valid)
    (by have cap := (cardinality (s j) u d).trans (Nat.add_le_add_right (sizes j) _); omega)
  · intro z hz
    left
    intro eq
    apply hz
    rw [← localSupport]
    exact congrFun eq j
  · intro x hx
    exact fun hu => (mem_union.mp hu).elim (keys x hx j) (pole x hx)

omit [DecidableEq F] [Fintype F] in
/--
id: F5564
from: [I0747, F0114]
keywords: [equality vector, point correction, reserved rows, interpolation]

The high endpoint with arbitrary replacements can be computed using
one product over the bits and one equality value per reserved row.
-/
theorem sparse (t y : V F k) (a : F) (b : Row k → F) (p : Finset (Row k)) :
    (∑ i, eqWeight y i * (if i ∈ p then b i else a * eqWeight t i)) =
      a * (∏ j, ((1-y j)*(1-t j)+y j*t j)) +
      ∑ i ∈ p, eqWeight y i * (b i-a*eqWeight t i) := by
  have main : (∑ i : Row k, eqWeight y i * eqWeight t i) =
      ∏ j, ((1-y j)*(1-t j)+y j*t j) := by
    let f (j : Fin k) (u : Bool) := if u then y j * t j else (1-y j)*(1-t j)
    calc
      _ = ∑ i : Row k, ∏ j, f j (i j) := by
        refine sum_congr rfl fun i _ => ?_
        rw [eqWeight,eqWeight,← prod_mul_distrib]
        refine prod_congr rfl fun j _ => ?_
        cases i j <;> simp [f]
      _ = _ := by
        rw [← Fintype.prod_sum (κ := fun _ => Bool) f]
        simp [f,add_comm]
  have ext : p = univ.filter (fun i => i ∈ p) := by ext; simp
  rw [← main,mul_sum]
  conv => rhs; rhs; rw [ext,sum_filter]
  rw [← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  by_cases hi : i ∈ p <;> simp [hi] <;> ring

open ShiftWork

omit [DecidableEq F] in
/--
id: F5565
from: [I0747, F5563, F1333]
keywords: [factored offset, guard, late table, local cost]

A 21-bit predicate suffices for this comparison when the pole,
scalar and all the selector bits use independent uniform outputs
of the same guarded ideal query.
-/
theorem guarded (size : Q F = order) (s : Finset (F × V F (k+1)))
    (small : bound (Q F) (2^28+2^17+k) s) (hk : k ≤ 40) :
    bound (2^120) 1 (allowed s 21) := by
  refine protect s small (Fintype.card_pos (α := F)) ?_
  rw [size]
  unfold priced order
  omega

/--
id: F5566
from: [I0747, F5564, E05316]
keywords: [layout, 8192 positions, limb count, 26 coordinates]

The rectangle, diagonal and aggregate fit with padding. Counts
even at the slab capacity fit two 16-bit words.
-/
theorem capacity :
    8*(8192*8192/2) = 2^28 ∧
    144*2^28+1152*4096 = 1152*8192*(8192+1)/2 ∧
    144+1+4 ≤ 2^8 ∧ 2^28 < (2^16)^2 ∧
    2*2^8*2^17 = (2^26 : ℕ) ∧
    2*2^26 = 128*(2^20 : ℕ) ∧ 2*(8*2^8*2^17) = 512*(2^20 : ℕ) := by decide

end
end Akita.SlottedCounts
