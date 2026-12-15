import Akita.GatedLabels

/-! I0327. Recover maxima and exact nonlinear labels from shifted gaps,
without storing a winning address or an inverse per row. -/
namespace Akita.DirectGaps
open Finset
variable {I J F : Type*} [Field F] {p : ℕ}

def displacement (T L D : ℕ) := L * ((D-T)/L)

/--
id: F2309
from: [I0327, E02541]
keywords: [support, displacement, exact exceptions, zero plateau, direct gaps]

With a positive tail window only gaps outside the table need a
displacement. The number of nontrivial shift classes is bounded
by the upper gap, even when the integer range is very large.
-/
theorem encode {T L D G : ℕ} (pos : 0 < L) (bd : D ≤ G) :
    let d := displacement T L D
    d ≤ D ∧ D-d < T+L ∧ (d ≠ 0 ↔ T+L ≤ D) ∧
      (d ≠ 0 → T ≤ D-d) ∧ (D-T)/L ≤ (G-T)/L := by
  dsimp [displacement]
  have a := Nat.mod_add_div (D-T) L
  have b := Nat.mod_lt (D-T) pos
  have c := Nat.mul_div_le (D-T) L
  have short : D-T < L → L*((D-T)/L)=0 := by
    intro lt
    rw [Nat.div_eq_of_lt lt,mul_zero]
  refine ⟨by omega,by omega,by omega,by omega,?_⟩
  exact Nat.div_le_div_right (Nat.sub_le_sub_right bd T)

/--
id: F2310
from: [I0327, F2309, E02541]
keywords: [honest residual, exponential, ties, exact exception]

The honest residual has exactly the original zero set and label.
No rounding property is needed inside the prefix.
-/
theorem honest (e : ℕ → ℕ) {T L D : ℕ} (start : 0 < T) (pos : 0 < L)
    (tail : ∀ n, T ≤ n → e n = 0) :
    let d := displacement T L D
    (D-d=0 ↔ D=0) ∧ e (D-d) = e D ∧ (d ≠ 0 → e (D-d) = 0) := by
  have ⟨_,_,_,win,_⟩ := encode (D:=D) (T:=T) pos le_rfl
  by_cases h : displacement T L D = 0
  · simp [h]
  · have ht := win h
    dsimp
    exact ⟨by omega,(tail _ ht).trans (tail _ (by omega)).symm,fun _ => tail _ ht⟩

/--
id: F2311
from: [I0327, E02541]
keywords: [exception mask, nonnegative output, deterministic lift, zero plateau]

One known zero under the support mask forces all displaced labels to
vanish, provided the integer sum is too small to wrap.
-/
theorem mask [CharP F p] (s : Finset J) (a : J → ℕ)
    (bd : ∑ j ∈ s, a j < p) (zero : ∑ j ∈ s, (a j:F) = 0) :
    ∀ j ∈ s, a j = 0 := by
  rw [← Nat.cast_sum] at zero
  have dvd := (CharP.cast_eq_zero_iff F p _).mp zero
  have z : ∑ j ∈ s, a j = 0 := by
    by_contra nz
    exact (not_le.mpr bd) (Nat.le_of_dvd (Nat.pos_of_ne_zero nz) dvd)
  exact (sum_eq_zero_iff_of_nonneg (fun _ _ => Nat.zero_le _)).mp z

variable [DecidableEq I]

def zeros (s : Finset J) (row : J → I) (x : J → ℕ) (i : I) :=
  #{j ∈ s | row j = i ∧ x j = 0}

/--
id: F2312
from: [I0327, E02542]
keywords: [ties, nonzero product, row count, characteristic]

An honest product of multiplicities is nonzero exactly when all
rows have a hit, for rows shorter than the characteristic.
-/
theorem product [CharP F p] (r : Finset I) (s : Finset J) (row : J → I) (x : J → ℕ)
    (bd : ∀ i ∈ r, #{j ∈ s | row j = i} < p) :
    (∏ i ∈ r, (zeros s row x i:F)) ≠ 0 ↔ ∀ i ∈ r, ∃ j ∈ s, row j=i ∧ x j=0 := by
  rw [prod_ne_zero_iff]
  apply forall_congr'
  intro i
  apply forall_congr'
  intro hi
  have small : zeros s row x i < p := lt_of_le_of_lt
    (card_le_card (by
      intro j hj
      obtain ⟨mem,z,_⟩ := mem_filter.mp hj
      exact mem_filter.mpr ⟨mem,z⟩)) (bd i hi)
  have hit : 0 < zeros s row x i ↔ ∃ j ∈ s, row j=i ∧ x j=0 := by
    simp [zeros,card_pos,Finset.Nonempty]
  rw [← hit]
  constructor
  · intro nz
    exact Nat.pos_of_ne_zero (fun eq => nz (by rw [eq,Nat.cast_zero]))
  · intro pos eq
    exact (not_le.mpr small) (Nat.le_of_dvd pos ((CharP.cast_eq_zero_iff F p _).mp eq))

/--
id: F2313
from: [I0327, F0049, E02541]
keywords: [score gap, integer lift, bounded differences, virtual key]

An attaining score fixes the field reference. Only the difference
and reconstructed gap together have to be smaller than the modulus.
-/
theorem lift [CharP F p] {a b : ℤ} {d x : ℕ}
    (eq : (a:F) - (b:F) - (d:F) = (x:F))
    (small : |a-b| + d + x < (p:ℤ)) : a-b = (x:ℤ)+d := by
  have z : ((a-b-((x:ℤ)+d):ℤ):F) = 0 := by
    push_cast
    linear_combination eq
  have lt : |a-b-((x:ℤ)+d)| < (p:ℤ) := by
    have := neg_le_abs (a-b)
    have := le_abs_self (a-b)
    rw [abs_lt]
    constructor <;> omega
  have dvd := (CharP.intCast_eq_zero_iff F p _).mp z
  apply sub_eq_zero.mp
  apply Int.eq_zero_of_dvd_of_natAbs_lt_natAbs dvd
  rw [Int.natAbs_natCast]
  rw [Int.abs_eq_natAbs] at lt
  exact_mod_cast lt

/--
id: F2314
from: [I0327, F2311, F2312, F2313, E02541, E02542]
keywords: [attention maximum, row product, integer soundness, shifted keys, virtual gap, ties]

Exact membership, a zero masked sum and a nonzero virtual product
recover attained maxima, all ties and the true nonlinear labels.
The field reference itself has no range or integrality hypothesis.
-/
theorem recover [CharP F p] (r : Finset I) (s : Finset J)
    (row : J → I) (score : J → ℤ) (m : I → F) (d x : J → ℕ) (e : ℕ → ℕ)
    (top : e 0 ≠ 0) (absorb : ∀ a b, e a=0 → e (a+b)=0)
    (len : ∀ i ∈ r, #{j ∈ s | row j=i} < p)
    (key : ∀ j ∈ s, m (row j) - (score j:F) - (d j:F) = (x j:F))
    (room : ∀ a ∈ s, ∀ j ∈ s, row a=row j →
      |score a-score j| + d j + x j < (p:ℤ))
    (bd : ∑ j ∈ s, (if d j=0 then 0 else e (x j)) < p)
    (van : ∑ j ∈ s, (if d j=0 then 0 else (e (x j):F)) = 0)
    (hit : (∏ i ∈ r, (zeros s row x i:F)) ≠ 0) :
    ∀ i ∈ r, ∃ a ∈ s, row a=i ∧ m i=(score a:F) ∧ ∀ j ∈ s, row j=i →
      score j ≤ score a ∧ (score j=score a ↔ x j=0) ∧
        e (score a-score j).toNat=e (x j) := by
  have ok := mask (F:=F) s _ bd (by simpa using van)
  have off : ∀ j ∈ s, d j ≠ 0 → e (x j)=0 := by
    intro j hj nz
    simpa [nz] using ok j hj
  have orig : ∀ j ∈ s, x j=0 → d j=0 := by
    intro j hj z
    by_contra nz
    exact top (z ▸ off j hj nz)
  intro i hi
  obtain ⟨a,ha,ra,za⟩ := (product r s row _ len).mp hit i hi
  change x a=0 at za
  have ma : m i=(score a:F) := by
    have h := key a ha
    rw [ra,orig a ha za,za,Nat.cast_zero,sub_zero] at h
    exact sub_eq_zero.mp h
  refine ⟨a,ha,ra,ma,?_⟩
  intro j hj rj
  have h := key j hj
  rw [rj,ma] at h
  have liftj := lift h (room a ha j hj (ra.trans rj.symm))
  have fromj := orig j hj
  have gap : (score a-score j).toNat=x j+d j := by omega
  refine ⟨by omega,by omega,?_⟩
  rw [gap]
  by_cases none : d j=0
  · simp [none]
  · exact (absorb _ _ (off j hj none)).trans (off j hj none).symm

end Akita.DirectGaps
