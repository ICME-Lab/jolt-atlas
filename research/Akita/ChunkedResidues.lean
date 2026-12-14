import Akita.SlackWeights

/-! I0181. Sable §7.3 with a weighted residue per chunk, one public
padding correction per root and one joint late Akita read. -/
namespace Akita.ChunkedResidues
open Finset RowCheck SlackWeights Suffix
variable {I A F : Type*} {k n : ℕ} [Field F]

/--
id: F1059
from: [I0181]
keywords: [LogUp, chunked lookup, common denominator]

Linear projection of adjusted root differences can use a single table of projected residues at a common pole.
-/
theorem common (s : Finset A) (d : Finset F) (c : A → F → F) (g b : A → F) (z : F) :
    (∑ j ∈ s, g j * (b j - ∑ a ∈ d, c j a / (z-a))) =
    (∑ j ∈ s, g j * b j) - ∑ a ∈ d, (∑ j ∈ s, g j * c j a) / (z-a) := by
  simp only [mul_sub, sum_sub_distrib, mul_sum, ← mul_div_assoc, sum_div]
  rw [sum_comm (s := s) (t := d)]

/--
id: F1060
from: [I0181]
keywords: [weighted residues, coefficient projection, terminal evaluation]

The exponential read and the projected numerator combine into a linear form on the original rectangular table.
-/
theorem terminal (s : Finset A) (d : Finset I) (c : A → I → F)
    (g : A → F) (e x : I → F) (r : F) :
    (∑ a ∈ d, (∑ j ∈ s, c j a) * e a) +
      r * (∑ a ∈ d, (∑ j ∈ s, c j a * g j) * x a) =
    ∑ a ∈ d, ∑ j ∈ s, c j a * (e a + r * g j * x a) := by
  rw [mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun a _ => ?_
  rw [sum_mul,sum_mul,mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F1061
from: [I0181]
keywords: [counterexample, rational addition, denominators]

Adding raw numerators and denominators independently can change the sum of fractions.
-/
theorem rawMix :
    let a : ℚ := 3
    let b : ℚ := 5
    let c : ℚ := 2
    let d : ℚ := 7
    a/b + c/d ≠ (a+c)/(b+d) ∧ (a*d + c*b)/(b*d) = a/b + c/d := by norm_num

/--
id: F1062
from: [I0181]
keywords: [counterexample, kernel, linear measurements]

For two distinct weights a projected table alone need not determine the unweighted sum.
-/
theorem projectedOnly (g : F) (h : g ≠ 1) :
    ∃ a b : F, a + g*b = 0 ∧ a+b ≠ 0 := by
  refine ⟨-g,1,by simp,?_⟩
  simpa [neg_add_eq_sub] using sub_ne_zero.mpr (Ne.symm h)

variable [Fintype F] [DecidableEq F]

/--
id: F1063
from: [I0181, F0976]
keywords: [Schwartz-Zippel, chunk projection, ideal challenge]

When a fixed chunk discrepancy is visible, equality interpolation misses it on at most k field units of the final tape.
-/
theorem project (v : Row k → F) (j : Row k) (ne : v j ≠ 0)
    (s : Finset (Fin k → F)) (ok : ∀ x ∈ s, ∑ i, v i * eqWeight x i = 0) :
    bound (Q F) k s := by
  have a := MultipleRoots.rootRisk v j ne univ
  simp only [Fintype.piFinset_univ,card_univ] at a
  have c := (div_le_div_iff₀ (by positivity) (by positivity)).mp a
  have sub : s ⊆ univ.filter (fun x : Fin k → F => ∑ i, v i * eqWeight x i = 0) :=
    fun x hx => mem_filter.mpr ⟨mem_univ _,ok x hx⟩
  unfold bound Q
  rw [Fintype.card_fun, Fintype.card_fin]
  refine (Nat.mul_le_mul_right _ (card_le_card sub)).trans ?_
  exact_mod_cast c

variable [Fintype A] [DecidableEq A]

/--
id: F1064
from: [I0181, F0534, F1027, F1063]
keywords: [adaptive soundness, chunked LogUp, conditional probability]

An event of cost m when every chunk equation holds costs at most m+k after a fresh high projection of genuine root differences.
-/
theorem combine (s : Finset (A × (Fin k → F))) (v : A → Row k → F)
    (b : Finset A) (m : ℕ) (boundFirst : bound (Q F) m b)
    (forces : ∀ x ∈ s, (∀ j, v x.1 j = 0) → x.1 ∈ b)
    (ok : ∀ x ∈ s, ∑ i, v x.1 i * eqWeight x.2 i = 0) :
    bound (Q F) (m+k) s := by
  refine Suffix.join s b _ _ _ boundFirst ?_
  intro x hx
  by_cases good : ∀ j, v x j = 0
  · exact ComparisonRisk.none _ _ _ fun y hy => hx (forces (x,y) (mem_filter.mp hy).2 good)
  push Not at good
  obtain ⟨j,ne⟩ := good
  exact project _ j ne _ fun y hy => ok (x,y) (mem_filter.mp hy).2

structure Layout (I F : Type*) [Field F] (k n : ℕ) where
  live : Row k → Finset I
  pad : Row k → Finset I
  u : Row k → I → F
  tag : Row k → I → Read (Fin n)
  diff : Row k → I → MvPolynomial (Fin n) F
  d : Finset F
  c : (Fin n → F) → Row k → F → F
  e : F → F

abbrev Tape (n : ℕ) (F : Type*) := (Fin n → F) × F × F

namespace Layout
variable (l : Layout I F k n)

noncomputable def w (x : Fin n → F) (j : Row k) := reads (l.tag j) (l.diff j) x
def domain (j : Row k) := world (l.live j) (l.pad j) (l.u j) l.d
def off (y : Tape n F) := ∀ j, y.2.1 ∉ l.domain j
def bad (x : Fin n → F) :=
  ∃ j, wrong (l.live j) (l.pad j) (l.u j) (l.w x j) l.d (l.c x j) l.e
noncomputable def delta (y : Tape n F) (j : Row k) :=
  let z := y.2.1
  let μ := y.2.2
  (∑ i ∈ l.live j, l.w y.1 j i / (z-l.u j i)) +
    μ * (∑ i ∈ l.pad j, 1 / (z-l.u j i)) -
    ((∑ a ∈ l.d, l.c y.1 j a / (z-a)) + μ * ((l.pad j).card / z))

def valid (l : Layout I F k n) (p M b : ℕ) : Prop :=
  0 ∈ l.d ∧
  (∀ j i, i ∈ l.live j → (l.tag j i).width ≤ M) ∧
  (∀ j, (l.live j).card * 2^M < p) ∧
  (∀ j i, i ∈ l.live j → (l.diff j i).totalDegree ≤ 7) ∧
  (∀ j, (l.pad j).card < p) ∧ (∀ j, (l.domain j).card ≤ b)

omit [Fintype F] [DecidableEq F] in
/--
id: F1065
from: [I0181]
keywords: [weighted lookup, exponential sum, detection]

An incorrect aggregate exponential read implies a wrong claim in at least one chunk.
-/
theorem aggregate (x : Fin n → F)
    (neq : (∑ j, ∑ i ∈ l.live j, l.w x j i * l.e (l.u j i)) ≠
      ∑ a ∈ l.d, (∑ j, l.c x j a) * l.e a) : l.bad x := by
  by_contra h
  apply neq
  simp_rw [sum_mul]
  rw [sum_comm (s := l.d)]
  refine sum_congr rfl fun j _ => ?_
  exact of_not_not (fun ne => h ⟨j,Or.inr (Or.inr ne)⟩)

omit [Fintype F] [DecidableEq F] in
/--
id: F1066
from: [I0181]
keywords: [residue, padding, common pole]

A vanishing chunk discrepancy is exactly the local weighted test used by the paired slack analysis.
-/
theorem matched (y : Tape n F) (j : Row k) (eq : l.delta y j = 0) :
    test (l.live j) (l.pad j) (l.u j) (l.w y.1 j) l.d (l.c y.1 j) y.2.1 y.2.2 :=
  sub_eq_zero.mp eq

/--
id: F1067
from: [I0181, F1026, F1027, F1029, F1053, F1054, F1066]
keywords: [common challenge, repeated roots, maximum local error]

Before projection one fixed live violation suffices. If every live key is in domain, a wrong chunk may be chosen after the prefix but before the common pole and shift.
-/
theorem individual {p M b : ℕ} [CharP F p] (two : (2:F) ≠ 0) (v : l.valid p M b)
    (s : Finset (Tape n F)) (off : ∀ y ∈ s, l.off y)
    (ok : ∀ y ∈ s, ∀ j, l.delta y j = 0) (bad : ∀ y ∈ s, l.bad y.1) :
    bound (Q F) (M+8+b) s := by
  obtain ⟨zero,size,small,hd,pad,cap⟩ := v
  by_cases all : ∀ j i, i ∈ l.live j → l.u j i ∈ l.d
  · refine ComparisonRisk.liftLast s _ _ ?_
    intro x
    by_cases active : (sectionAt s x).Nonempty
    · obtain ⟨y,hy⟩ := active
      obtain ⟨j,wrong⟩ := bad (x,y) (mem_filter.mp hy).2
      refine ComparisonRisk.grow _ (late _ _ _ (l.w x j) _ (l.c x j) l.e (pad j) zero
        (.inl (all j)) _ ?_ ?_ (fun _ _ => wrong)) ((cap j).trans (Nat.le_add_left _ _))
      · exact fun y hy => off (x,y) (mem_filter.mp hy).2 j
      · exact fun y hy => matched l (x,y) j (ok (x,y) (mem_filter.mp hy).2 j)
    exact ComparisonRisk.none _ _ _ fun y hy => active ⟨y,hy⟩
  push Not at all
  obtain ⟨j,i,hi,miss⟩ := all
  refine ComparisonRisk.grow _ (SlackWeights.risk two _ _ (l.u j) (l.tag j) (l.diff j) M
    (size j) (small j) (hd j) (pad j) _ zero (fun x => l.c x j) l.e s
    (fun y hy => off y hy j) (fun y hy => matched l y j (ok y hy j))
    (fun _ _ => Or.inr (Or.inl ⟨i,hi,miss⟩))) (Nat.add_le_add_left (cap j) _)

/--
id: F1068
from: [I0181, F1064, F1067]
keywords: [weighted LogUp, chunk commitment, shared table]

Combining all genuine root differences adds k units to the largest local bound, independent of the number of chunks at the preceding comparison.
-/
theorem batched {p M b : ℕ} [CharP F p] (two : (2:F) ≠ 0) (v : l.valid p M b)
    (s : Finset (Tape n F × (Fin k → F))) (off : ∀ y ∈ s, l.off y.1)
    (ok : ∀ y ∈ s, ∑ i, l.delta y.1 i * eqWeight y.2 i = 0)
    (bad : ∀ y ∈ s, l.bad y.1.1) :
    bound (Q F) (M+8+b+k) s := by
  classical
  let bset := (s.image Prod.fst).filter (fun y => ∀ j, l.delta y j = 0)
  refine combine s l.delta bset _ (individual l two v _ ?_ ?_ ?_) ?_ ok
  · intro x hx
    obtain ⟨w,hw,rfl⟩ := mem_image.mp (mem_filter.mp hx).1
    exact off w hw
  · exact fun _ hy => (mem_filter.mp hy).2
  · intro x hx
    obtain ⟨w,hw,rfl⟩ := mem_image.mp (mem_filter.mp hx).1
    exact bad w hw
  exact fun x hx h => mem_filter.mpr ⟨mem_image_of_mem _ hx,h⟩

/--
id: F1069
from: [I0181, F1026, F1032, F1068]
keywords: [comparison budget, early identity, late table]

Including a fixed family of early polynomial comparisons costs the larger of the early degree and the late projected bound.
-/
theorem joint {J : Type*} {p M b : ℕ} [CharP F p] (two : (2:F) ≠ 0) (v : l.valid p M b)
    (s : Finset (Tape n F × (Fin k → F)))
    (a : ℕ) (shift : J → Tape n F → F) (lhs rhs : J → Polynomial F)
    (fair : ∀ j, ComparisonRisk.flat (shift j))
    (dl : ∀ j, (lhs j).natDegree ≤ a) (dr : ∀ j, (rhs j).natDegree ≤ a)
    (early : ∀ y ∈ s, ∀ j, (lhs j).eval (shift j y.1) = (rhs j).eval (shift j y.1))
    (off : ∀ y ∈ s, l.off y.1)
    (ok : ∀ y ∈ s, ∑ i, l.delta y.1 i * eqWeight y.2 i = 0)
    (bad : ∀ y ∈ s, (∃ j, lhs j ≠ rhs j) ∨ l.bad y.1.1) :
    bound (Q F) (max a (M+8+b+k)) s := by
  by_cases prior : ∃ j, lhs j ≠ rhs j
  · obtain ⟨j,hj⟩ := prior
    exact ComparisonRisk.grow _ (ComparisonRisk.early _ _ _ _ a (fair j) (dl j) (dr j)
      hj (fun y hy => early y hy j)) (le_max_left _ _)
  exact ComparisonRisk.grow _ (batched l two v s off ok
    (fun y hy => (bad y hy).resolve_left prior)) (le_max_right _ _)

end Layout

def lateUnits (t k : ℕ) := 28 + ((28 * 8 * t^2) / 2^k + 65536) + k

/--
id: F1070
from: [I0181]
keywords: [Qwen3-0.6B, quadratic scaling, chunk size]

Doubling the padded height quadruples the rectangle count, so two extra chunk coordinates keep a fixed dyadic chunk size.
-/
theorem balanced (a : ℕ) :
    28 * 8 * (1024*2^a)^2 = 234881024 * 2^(2*a) := by
  rw [Nat.mul_comm 2 a, pow_mul, mul_pow]
  ring

/--
id: F1071
from: [I0181, F1070]
keywords: [pole count, dyadic partition, long context]

At the proposed heights and address width cap, only the cost of the high projection grows in the ideal late comparison.
-/
theorem localCap (a : ℕ) :
    lateUnits (1024*2^a) (2*a) = 234946588 + 2*a := by
  unfold lateUnits
  rw [balanced, Nat.mul_div_cancel _ (by positivity)]

/--
id: F1072
from: [I0181]
keywords: [quadratic extension, long context, communication, table witnesses]

At 16,384 rows the partition fits the ideal comparison budget. At 2,048 rows just two chunks exceed it. The eight signed-limb tables and high terminal have the stated byte sizes.
-/
theorem capacity :
    let q := (2^64-59)^2
    lateUnits 16384 8 * 2^100 ≤ q ∧ q < lateUnits 2048 1 * 2^100 ∧
      8 * 2 * 65536 * 2^8 = 268435456 ∧ (2*8 + 8)*16 = 384 := by decide

end Akita.ChunkedResidues
