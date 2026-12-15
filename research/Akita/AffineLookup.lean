import Akita.ColumnLookup

/-! I0286. Project a matrix of weighted reads onto one late vector.
The early matrix can contain fixed but still unevaluated entries. -/
namespace Akita.AffineLookup
open Finset hiding fold
open DirectBins LateResidues
noncomputable section

variable {F I J K : Type*} [Field F] [Fintype J] [DecidableEq F]

def read (s : Finset I) (u b : I → F) (f : F → F) := dot s (fun i => f (u i)) b

/--
id: F1964
from: [I0286, F0949, F1500, E02343]
keywords: [Freivalds, weighted histogram, table functions, cross totals]

Every function column reads the same projected histogram.
The first weight has fixed coefficient one. -/
theorem project (s : Finset I) (D : Finset F) (u b : I → F) (w : J → I → F)
    (f : F → F) (r : J → F) (cover : ∀ i ∈ s, u i ∈ D) :
    fold r (read s u b f) (fun j => read s u (w j) f) =
      dot D (bins s u (column b r w)) f := by
  unfold read
  rw [← commute,← show (∑ i ∈ s, column b r w i*f (u i)) =
      dot D (bins s u (column b r w)) f from regroup s u _ _ cover f]
  exact sum_congr rfl fun _ _ => mul_comm _ _

/--
id: F1965
from: [I0286, F1964, E02343]
keywords: [affine table test, padding, discrepancy, rational witness]

When all keys are valid, a false projected total forces a nonzero
discrepancy in at least one residue for every accepting table. -/
theorem mismatch (s : Finset I) (D : Finset F) (u b : I → F) (w : J → I → F)
    (f : F → F) (r : J → F) (cover : ∀ i ∈ s, u i ∈ D) (c : F → F)
    (diff : dot D c f ≠ fold r (read s u b f) (fun j => read s u (w j) f)) :
    ∃ x ∈ poles s u D, bins s u (column b r w) x - pad D c x ≠ 0 := by
  rw [project _ _ _ _ _ _ _ cover] at diff
  by_contra! h
  apply diff
  refine sum_congr rfl fun x hx => ?_
  have eq := sub_eq_zero.mp (h x (mem_union_right _ hx))
  rw [pad,if_pos hx] at eq
  rw [eq]

/--
id: F1966
from: [I0286, F0666, F1500, F1503, E02342]
keywords: [missing key, unit column, characteristic, repeated index, affine projection]

A unit direction has nonzero aggregate over the offending fiber.
No union bound over missing keys is necessary. -/
theorem guard [Fintype F] [DecidableEq J] {p : ℕ} [CharP F p]
    (s : Finset I) (u b : I → F) (w : J → I → F)
    (g : J) (unit : ∀ i ∈ s, w g i=1) (small : s.card < p)
    (i : I) (hi : i ∈ s) (t : Finset (J → F))
    (zero : ∀ r ∈ t, bins s u (column b r w) (u i) = 0) :
    Suffix.bound (Suffix.Q F) 1 t := by
  let a := fiber s u (u i)
  let one := fun _ : I => (1:F)
  have pos : (a.card : F) ≠ 0 := Poles.missing (p:=p) _
    ⟨card_pos.mpr ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩,lt_of_le_of_lt (card_filter_le _ _) small⟩
  have good : dot a one (w g) ≠ 0 := by
    have h : dot a one (w g) = (a.card : F) := by
      calc
        _ = ∑ _ ∈ a, (1:F) := sum_congr rfl fun l hl => by
          rw [unit l (mem_filter.mp hl).1, mul_one]
        _ = _ := by simp
    exact h ▸ pos
  refine DirectBins.risk (dot a one b) 0 (fun j => dot a one (w j)) (fun _ => 0)
    (.inr ⟨g,good⟩) t ?_
  intro r hr
  rw [← commute]
  simpa [dot,one,fold,bins,a] using zero r hr

/--
id: F1967
from: [I0286, F0534, F1503, F1811, F1965, F1966, E02343]
keywords: [adaptive histogram, independent poles, cross totals, affine projection, finite probability]

The vector may depend arbitrarily on the column draw. The same
vector is used at both poles. The column loss has numerator one
independently of the number of functions and directions. -/
theorem risk [Fintype F] [DecidableEq J] {p : ℕ} [CharP F p]
    (s : Finset I) (D : Finset F) (u b : I → F) (w : J → I → F)
    (g : J) (unit : ∀ i ∈ s, w g i=1) (small : s.card < p)
    (f : K → F → F) (v : K → F) (m : K → J → F)
    (bad : (∃ i ∈ s, u i ∉ D) ∨ ∃ k, v k ≠ read s u b (f k) ∨
      ∃ j, m k j ≠ read s u (w j) (f k))
    (c : (J → F) → F → F) (a : Finset ((J → F) × F × F))
    (table : ∀ y ∈ a, ∀ k, fold y.1 (v k) (m k) = dot D (c y.1) (f k))
    (ok : ∀ y ∈ a, ColumnLookup.passes s u (column b y.1 w) D (c y.1) y.2.1 ∧
                   ColumnLookup.passes s u (column b y.1 w) D (c y.1) y.2.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F)
      (Suffix.Q F+(s.card+D.card-1)*(s.card+D.card-1)) a := by
  classical
  have first (t : Finset (J → F)) (cap : Suffix.bound (Suffix.Q F) 1 t) :
      Suffix.bound (Suffix.Q F*Suffix.Q F) (Suffix.Q F) t := by
    unfold Suffix.bound at *
    rw [one_mul] at cap
    rw [← mul_assoc,mul_comm (Suffix.Q F) (Fintype.card (J → F))]
    exact Nat.mul_le_mul_right _ cap
  have later (r : J → F) (wrong : ∃ x ∈ poles s u D,
      bins s u (column b r w) x - pad D (c r) x ≠ 0) :=
    ColumnLookup.both s u (column b r w) D (c r) wrong (Suffix.sectionAt a r)
      (fun z hz => ok (r,z) (mem_filter.mp hz).2)
  by_cases cover : ∀ i ∈ s, u i ∈ D
  · obtain ⟨k,hk⟩ := bad.resolve_left (fun ⟨i,hi,no⟩ => no (cover i hi))
    let t := univ.filter fun r : J → F =>
      fold r (v k) (m k) = fold r (read s u b (f k)) (fun j => read s u (w j) (f k))
    have h := DirectBins.risk _ _ _ _ hk t (fun _ hr => (mem_filter.mp hr).2)
    refine Suffix.join _ t _ _ _ (first t h) ?_
    intro r hr
    by_cases z : (Suffix.sectionAt a r).Nonempty
    · obtain ⟨y,hy⟩ := z
      refine later r (mismatch s D u b w (f k) r cover (c r) ?_)
      intro eq
      exact hr (mem_filter.mpr ⟨mem_univ _, (table (r,y) (mem_filter.mp hy).2 k).trans eq⟩)
    · rw [not_nonempty_iff_eq_empty] at z
      simp [Suffix.bound,z]
  push Not at cover
  obtain ⟨i,hi,miss⟩ := cover
  let t := univ.filter fun r : J → F => bins s u (column b r w) (u i) = 0
  have h := guard s u b w g unit small i hi t (fun _ ht => (mem_filter.mp ht).2)
  refine Suffix.join _ t _ _ _ (first t h) ?_
  intro r hr
  refine later r ⟨u i,mem_union_left _ (mem_image_of_mem u hi),?_⟩
  rw [pad,if_neg miss,sub_zero]
  exact fun eq => hr (mem_filter.mpr ⟨mem_univ _,eq⟩)

omit [DecidableEq F] in
/--
id: F1968
from: [I0286, E02321, E02342]
keywords: [known count, hidden residual, weighted lookup, paired key]

Use the free constant column on w and independent coefficients on
the mark test and the common unit. Only one term contains R. -/
theorem columns (w t ea eb da db x r R : F) :
    r*da+(w+x*t+r)*db = w*db+x*(t*db)+r*(da+db) ∧
    r*ea+(w+x*t+r)*eb+R = (w*eb+R)+x*(t*eb)+r*(ea+eb) := by
  constructor <;> ring

omit [DecidableEq F] in
/--
id: F1969
from: [I0286, F1500, E02321]
keywords: [pending residual, one table sumcheck, public coefficient, late histogram]

After fixing the root claims all function and reciprocal tests can
use the same dot product. A hidden scalar travels with the claim. -/
theorem pending (D : Finset F) (c e : F → F) (p : J → F → F) (r : J → F)
    (R : F) (h : F) (scale : (D.card : F)*h=1) :
    fold r (dot D c e+R) (fun j => dot D c (p j)) =
      ∑ a ∈ D, (c a*column e r p a + R*h) := by
  rw [sum_add_distrib,sum_const,nsmul_eq_mul]
  change _ = dot D c (column e r p) + _
  rw [commute]
  have e0 : (D.card : F)*(R*h) = R := by rw [mul_left_comm,scale,mul_one]
  rw [e0]
  unfold fold
  ring

omit [DecidableEq F] in
/--
id: F1970
from: [I0286, E02342]
keywords: [post-challenge claim, missing bin, late binding]

One adjustable slope can make the line through a given
intercept reach any requested value at a nonzero sample. Binding the other totals is essential. -/
theorem repair (a b x : F) (nz : x ≠ 0) : a+x*((b-a)/x) = b := by field_simp;ring

/--
id: F1971
from: [I0286, F1967, E02340, E02342]
keywords: [two-pole bound, causal attention, Q10, signed gates]

Price the ideal test before the table mix and continued reductions.
Even the larger examples fit one more inverse-field unit. -/
theorem prices :
    let q : ℕ := (2^64-59)^2
    let n := 2*448*1024*1025/2
    let m := 2*40*1024*1025/2
    let g := 2*28*1024*3072
    n < 2^64-59 ∧ m < 2^64-59 ∧ g < 2^64-59 ∧
      q+(n+65537-1)^2 ≤ 2*q ∧ q+(m+35204-1)^2 ≤ 2*q ∧
      q+(g+65536-1)^2 ≤ 2*q := by decide

end
end Akita.AffineLookup
