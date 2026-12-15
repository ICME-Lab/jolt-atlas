import Akita.GateProjection
import Akita.WindowRoots
import Akita.LateResidues

/-! I0209. Only the counts need local columns. The weights may have been
selected from earlier measurements, but the global intercept and every
slope must be fixed before sampling this pair of challenges. -/
namespace Akita.LocalSlopes
open Finset Polynomial Suffix LateResidues
variable {F I : Type*} [Field F] [DecidableEq F] {k : ℕ}
noncomputable section

def slope (s : Finset I) (u : I → F) (d : Finset F) (m : F → F) (z : F) :=
  (∑ i ∈ s, (1 : F)/(z-u i)) - ∑ a ∈ d, m a/(z-a)

def base (s : Fin k → Finset I) (u w : I → F) (d : Finset F) (c : F → F) (z : F) :=
  (∑ j, ∑ i ∈ s j, w i/(z-u i)) - ∑ a ∈ d, c a/(z-a)

def check (s : Fin k → Finset I) (u w : I → F) (d : Finset F) (c : F → F)
    (m : Fin k → F → F) (z : F) (μ : V F k) : Prop :=
  (∑ j, ∑ i ∈ s j, (w i + μ j)/(z-u i)) =
    ∑ a ∈ d, (c a + ∑ j, μ j * m j a)/(z-a)

/--
id: F1432
from: [I0209, F0951]
keywords: [grouped rational sums, weighted table, honest counts]

One aggregate weighted column and group-specific counts reproduce the honest shifted fractions for any vector of offsets.
-/
theorem completeness (s : Fin k → Finset I) (u w : I → F) (d : Finset F)
    (inside : ∀ j, ∀ i ∈ s j, u i ∈ d) (z : F) (μ : V F k) :
    check s u w d (fun a => ∑ j, bins (s j) u w a)
      (fun j => mass (s j) u) z μ := by
  unfold check
  calc
    _ = ∑ j, ∑ a ∈ d, (bins (s j) u w a + μ j * mass (s j) u a)/(z-a) :=
        sum_congr rfl fun j _ => LateResidues.honest _ _ _ _ (inside j) _ _
    _ = _ := by rw [sum_comm]; simp_rw [← sum_div, sum_add_distrib]

omit [DecidableEq F] in
/--
id: F1433
from: [I0209]
keywords: [affine equation, common pole, weighted count]

Subtract the two fraction sums to obtain one global constant and separately testable local count slopes.
-/
theorem affine (s : Fin k → Finset I) (u w : I → F) (d : Finset F) (c : F → F)
    (m : Fin k → F → F) (z : F) (μ : V F k) :
    check s u w d c m z μ ↔
    base s u w d c z + AffineBatch.form (fun j => slope (s j) u d (m j) z) μ = 0 := by
  change _ ↔ base _ _ _ _ _ _ + ∑ j, μ j * slope (s j) u d (m j) z = 0
  unfold base check slope
  simp only [add_div,sum_add_distrib,sum_div,mul_sub,mul_sum,mul_div_assoc',
    mul_one, sum_sub_distrib]
  rw [sum_comm (s := d)]
  exact ⟨by intro e; linear_combination e, by intro e; linear_combination e⟩

/--
id: F1434
from: [I0209, F0951, F0952]
keywords: [partial fractions, local support, zero extension]

A count slope has a representation using only that group and the public table, irrespective of the support of the intercept.
-/
theorem localSupport (s : Finset I) (u : I → F) (d : Finset F) (m : F → F) (z : F) :
    slope s u d m z = ∑ a ∈ poles s u d, (mass s u a - pad d m a)/(z-a) := by
  have left := LateResidues.honest s u (fun _ => 0) (poles s u d)
    (fun _ h => mem_union_left _ (mem_image_of_mem u h)) z 1
  have right := LateResidues.extend d (poles s u d) subset_union_right (fun _ => 0) m z 1
  simp [bins, pad] at left right
  unfold slope
  simp only [one_div]
  rw [left, right, ← sum_sub_distrib]
  exact sum_congr rfl fun a _ => by simp [pad,sub_div]

/--
id: F1435
from: [I0209, F0666]
keywords: [characteristic, repeated invalid keys, multiplicity]

For a group smaller than the characteristic, a missing key contributes a nonzero residue to that slope regardless of claimed counts.
-/
theorem missing {p : ℕ} [CharP F p] (s : Finset I) (u : I → F) (d : Finset F)
    (m : F → F) (i : I) (hi : i ∈ s) (miss : u i ∉ d) (small : s.card < p) :
    mass s u (u i) - pad d m (u i) ≠ 0 := by
  rw [pad, if_neg miss, sub_zero, mass]
  exact Poles.missing (p := p) _ ⟨card_pos.mpr ⟨i, mem_filter.mpr ⟨hi,rfl⟩⟩,
    lt_of_le_of_lt (card_filter_le _ _) small⟩

/--
id: F1436
from: [I0209, F0949]
keywords: [weighted lookup, shared residue, repeated key]

When every key is valid, the discrepancy of any linear read uses only the public domain.
-/
theorem supported (s : Fin k → Finset I) (u w : I → F) (d : Finset F) (c : F → F)
    (inside : ∀ j, ∀ i ∈ s j, u i ∈ d) (x : F → F) :
    (∑ j, ∑ i ∈ s j, w i * x (u i)) - (∑ a ∈ d, c a * x a) =
    ∑ a ∈ d, ((∑ j, bins (s j) u w a) - c a) * x a := by
  have h : (∑ j, ∑ i ∈ s j, w i * x (u i)) =
      ∑ j, ∑ a ∈ d, bins (s j) u w a * x a :=
    sum_congr rfl fun j _ => regroup _ _ _ _ (inside j) x
  rw [h, sum_comm, ← sum_sub_distrib]
  exact sum_congr rfl fun a _ => by rw [sub_mul,sum_mul]

/--
id: F1437
from: [I0209, F1436]
keywords: [exponential read, constant error, public poles]

An incorrect aggregate read of valid keys forces a wrong coefficient on a public pole.
-/
theorem wrongRead (s : Fin k → Finset I) (u w : I → F) (d : Finset F) (c : F → F)
    (inside : ∀ j, ∀ i ∈ s j, u i ∈ d) (e : F → F)
    (wrong : (∑ j, ∑ i ∈ s j, w i * e (u i)) ≠ ∑ a ∈ d, c a * e a) :
    ∃ a ∈ d, ((∑ j, bins (s j) u w a) - c a) ≠ 0 := by
  by_contra! h
  apply sub_ne_zero.mpr wrong
  rw [supported s u w d c inside e]
  exact sum_eq_zero fun a ha => by rw [h a ha,zero_mul]

variable [Fintype F]

/--
id: F1438
from: [I0209, F0534, F0663, F0664, F0665, F1027, F1191]
keywords: [affine mixture, local pole bound, conditional soundness]

A nonzero rational witness for any coefficient suffices to bound the whole affine test by its own pole count. The other coefficients can be arbitrary functions of the pole.
-/
theorem selected (d : Finset F) (v : F → F) (a : F) (ha : a ∈ d) (hv : v a ≠ 0)
    (b : F → F) (h : F → V F k)
    (witness : ∀ z, (∑ t ∈ d, v t/(z-t)) ≠ 0 → h z ≠ 0 ∨ b z ≠ 0)
    (accept : Finset (F × V F k)) (ok : ∀ x ∈ accept, x.1 ∉ d)
    (pass : ∀ x ∈ accept, b x.1 + AffineBatch.form (h x.1) x.2 = 0) :
    bound (Q F) d.card accept := by
  have nz := Poles.pole d v a ha hv
  have pos : 0 < d.card := card_pos.mpr ⟨a,ha⟩
  conv => arg 2; rw [show d.card = d.card-1+1 from by omega]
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
  have cap := GateProjection.affineLane (b z) (h z) (witness z notRoot)
  refine (Nat.mul_le_mul_right _ (card_le_card ?_)).trans cap
  exact fun u hu => mem_filter.mpr ⟨mem_univ _, pass (z,u) (mem_filter.mp hu).2⟩

/--
id: F1439
from: [I0209, F0956, F1026, F1433, F1434, F1435, F1436, F1437, F1438]
keywords: [Q10, chunked count, soundness, rational lookup]

With fixed keys, weights and table columns, a false membership or global read costs at most the largest group size plus the table size in the uniform experiment.
-/
theorem risk {p : ℕ} [CharP F p] (s : Fin k → Finset I) (u w : I → F)
    (d : Finset F) (c : F → F) (m : Fin k → F → F) (e : F → F)
    (n : ℕ) (sizes : ∀ j, (s j).card ≤ n) (small : n < p)
    (wrong : (∃ j, ∃ i ∈ s j, u i ∉ d) ∨
      (∑ j, ∑ i ∈ s j, w i * e (u i)) ≠ ∑ a ∈ d, c a * e a)
    (accept : Finset (F × V F k))
    (pole : ∀ x ∈ accept, x.1 ∉ d)
    (keys : ∀ x ∈ accept, ∀ j, x.1 ∉ (s j).image u)
    (pass : ∀ x ∈ accept, check s u w d c m x.1 x.2) :
    bound (Q F) (n + d.card) accept := by
  let b := base s u w d c
  let h : F → V F k := fun z j => slope (s j) u d (m j) z
  have valid : ∀ x ∈ accept, b x.1 + AffineBatch.form (h x.1) x.2 = 0 :=
    fun x hx => (affine s u w d c m _ _).mp (pass x hx)
  by_cases good : ∀ j, ∀ i ∈ s j, u i ∈ d
  · have ne := wrong.resolve_left (fun ⟨j,i,hi,miss⟩ => miss (good j i hi))
    obtain ⟨a,ha,bad⟩ := wrongRead s u w d c good e ne
    refine ComparisonRisk.grow _ (selected d (fun a => (∑ j, bins (s j) u w a) - c a) a ha bad b h ?_ accept pole valid) (Nat.le_add_left _ _)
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
  refine ComparisonRisk.grow _ (selected (poles (s j) u d) (fun a => mass (s j) u a - pad d (m j) a) (u i)
    (mem_union_left _ (mem_image_of_mem u hi)) bad b h ?_ accept ?_ valid)
    ((cardinality (s j) u d).trans (Nat.add_le_add_right (sizes j) _))
  · intro z hz
    left
    intro eq
    apply hz
    rw [← localSupport]
    exact congrFun eq j
  · intro x hx
    exact fun hu => (mem_union.mp hu).elim (keys x hx j) (pole x hx)

omit [Fintype F] [DecidableEq F] in
/--
id: F1440
from: [I0209]
keywords: [shared sumcheck, affine batch, terminal read]

The single exponential read and randomly mixed table numerator reduce to the aggregate column and one linear combination of count columns.
-/
theorem terminal (d : Finset I) (c e x : I → F) (m : Fin k → I → F) (μ : V F k) (r : F) :
    (∑ a ∈ d, c a * e a) + r * (∑ a ∈ d, (c a + ∑ j, μ j * m j a) * x a) =
    (∑ a ∈ d, c a * (e a + r * x a)) +
      ∑ a ∈ d, (∑ j, μ j * m j a) * (r * x a) := by
  rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun a _ => by ring

omit [Fintype F] [DecidableEq F] in
/--
id: F1441
from: [I0209]
keywords: [adaptive correction, challenge order]

If the intercept is chosen after the offset, it can compensate an arbitrary slope change at the same pole.
-/
theorem adaptive (c m μ r : F) : (c + μ*r) + μ*(m-r) = c + μ*m := by ring

/--
id: F1442
from: [I0209]
keywords: [table storage, Qwen3-0.6B, score groups]

Seven groups at height 1,024 use 22 short columns including the eight shared limbs. Their terminal read is 192 bytes larger than the one-group read.
-/
theorem sizes :
    (28*8*1024^2 = 7*2^25) ∧ (2^25+65536 = 33619968) ∧
    ((8+2*7)*65536*2 = 2883584) ∧ (7*10*65536*2 = 9175040) ∧
    (7*10-(8+2*7) = 48) ∧ ((22-10)*16 = 192) := by decide

/--
id: F1443
from: [I0209]
keywords: [nonce work, pole count, quadratic extension]

Seven, fourteen and twenty-eight equally sized groups admit the stated local prices. For the seven-group case the two joint comparisons use three eighths or one fourth of the old mean trial count.
-/
theorem prices :
    ShiftWork.priced WindowRoots.order 33619968 120 18 ∧
    ¬ShiftWork.priced WindowRoots.order 33619968 120 17 ∧
    ShiftWork.priced WindowRoots.order (2^24+2^16) 120 17 ∧
    ShiftWork.priced WindowRoots.order (2^23+2^16) 120 16 ∧
    (2^19+2^18)*8 = (2^20+2^20)*3 ∧
    (2^18+2^18)*4 = 2^20+2^20 := by unfold ShiftWork.priced; decide

end
end Akita.LocalSlopes
