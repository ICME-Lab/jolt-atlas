import Akita.TiledPlateau

/-! I0292. Count using small upper digits and positive occurrences
at arbitrary prebound addresses. Keep the small weighted table separate. -/
namespace Akita.DeficitLookup
open Finset hiding fold
open DirectBins LateResidues AffineLookup
noncomputable section
variable {F I J K : Type*} [Field F] [Fintype J] {p : ℕ}

/--
id: F2033
from: [I0292, F0666, F1129, E02381, E02382]
keywords: [positive multiplicity, column guard, finite characteristic, missing address]

A nonempty part of the prebound addresses makes a nonzero
contribution even when the integer weights are all different. -/
theorem massNe [CharP F p] (s t : Finset I) (h : I → ℕ)
    (sub : t ⊆ s) (pos : ∀ i ∈ s, 0 < h i)
    (size : ∑ i ∈ s, h i < p) (live : t.Nonempty) :
    ∑ i ∈ t, (h i : F) ≠ 0 := by
  rw [← Nat.cast_sum]
  apply Poles.missing (p:=p)
  exact ⟨sum_pos (fun i hi => pos i (sub hi)) live,
    (sum_le_sum_of_subset_of_nonneg sub (fun _ _ _ => Nat.zero_le _)).trans_lt size⟩

variable [DecidableEq F]

/--
id: F2034
from: [I0292, F1500, F1503, F1966, F2033, E02382]
keywords: [weighted shift, adaptive residues, bad fiber, affine projection]

Any missing key gives one bad affine equation. The coefficient
is the total positive integer weight on that fiber. -/
theorem missing [Fintype F] [DecidableEq J] [CharP F p]
    (s : Finset I) (u b : I → F) (w : J → I → F) (g : J) (h : I → ℕ)
    (pos : ∀ i ∈ s, 0 < h i) (guard : ∀ i ∈ s, w g i=h i)
    (small : ∑ i ∈ s, h i < p) (i : I) (hi : i ∈ s) (t : Finset (J → F))
    (zero : ∀ r ∈ t, bins s u (column b r w) (u i) = 0) :
    Suffix.bound (Suffix.Q F) 1 t := by
  let a := fiber s u (u i)
  let one := fun _ : I => (1:F)
  have sub : a ⊆ s := filter_subset _ _
  have nz : dot a one (w g) ≠ 0 := by
    have e : dot a one (w g) = ∑ j ∈ a, (h j : F) := by
      refine sum_congr rfl fun j hj => ?_
      rw [guard j (sub hj),show one j=1 by rfl,one_mul]
    rw [e]
    exact massNe s a h sub pos small ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩
  refine DirectBins.risk (dot a one b) 0 (fun j => dot a one (w j)) (fun _ => 0)
    (.inr ⟨g,nz⟩) t ?_
  intro r hr
  rw [← commute]
  simpa [dot,one,fold,bins,a] using zero r hr

/--
id: F2035
from: [I0292, F0534, F1503, F1811, F1965, F1967, F2034, E02382]
keywords: [two poles, positive column, broad histogram, deficit weights, conditional risk]

Only the number of listed addresses enters the pole bound.
The larger total mass enters the characteristic condition alone. -/
theorem risk [Fintype F] [DecidableEq J] [CharP F p]
    (s : Finset I) (D : Finset F) (u b : I → F) (w : J → I → F)
    (g : J) (h : I → ℕ) (pos : ∀ i ∈ s, 0 < h i)
    (guard : ∀ i ∈ s, w g i=h i) (small : ∑ i ∈ s, h i < p)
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
  obtain ⟨t,ht,protect⟩ : ∃ t : Finset (J → F), Suffix.bound (Suffix.Q F) 1 t ∧
      ∀ r ∉ t, (∀ k, fold r (v k) (m k) = dot D (c r) (f k)) →
        ∃ x ∈ poles s u D, bins s u (column b r w) x - pad D (c r) x ≠ 0 := by
    by_cases cover : ∀ i ∈ s, u i ∈ D
    · obtain ⟨k,err⟩ := bad.resolve_left fun ⟨i,hi,no⟩ => no (cover i hi)
      let t := univ.filter fun r : J → F =>
        fold r (v k) (m k) = fold r (read s u b (f k)) (fun j => read s u (w j) (f k))
      refine ⟨t,DirectBins.risk _ _ _ _ err t (fun _ hr => (mem_filter.mp hr).2),?_⟩
      intro r hr eq
      exact mismatch s D u b w (f k) r cover (c r)
        fun e => hr (mem_filter.mpr ⟨mem_univ _,(eq k).trans e⟩)
    push Not at cover
    obtain ⟨i,hi,miss⟩ := cover
    let t := univ.filter fun r : J → F => bins s u (column b r w) (u i) = 0
    refine ⟨t,missing s u b w g h pos guard small i hi t
      (fun _ hr => (mem_filter.mp hr).2),?_⟩
    intro r hr _
    refine ⟨u i,mem_union_left _ (mem_image_of_mem u hi),?_⟩
    rw [pad,if_neg miss,sub_zero]
    exact fun e => hr (mem_filter.mpr ⟨mem_univ _,e⟩)
  refine Suffix.join _ t _ _ _ ?_ ?_
  · unfold Suffix.bound at *
    rw [one_mul] at ht
    rw [← mul_assoc,mul_comm (Suffix.Q F) (Fintype.card (J → F))]
    exact Nat.mul_le_mul_right _ ht
  intro r hr
  by_cases z : (Suffix.sectionAt a r).Nonempty
  · obtain ⟨y,hy⟩ := z
    have wrong := protect r hr (table (r,y) (mem_filter.mp hy).2)
    exact ColumnLookup.both s u (column b r w) D (c r) wrong (Suffix.sectionAt a r)
      fun v hv => ok (r,v) (mem_filter.mp hv).2
  · rw [not_nonempty_iff_eq_empty] at z
    simp [Suffix.bound,z]

omit [DecidableEq F] in
/--
id: F2036
from: [I0292, F2033, E02380, E02382]
keywords: [disjoint supports, guard roles, false marker, forbidden address]

Once the b mass is fixed, the indicator leaves no room for
residual keys or deficit addresses in the b region. The same
argument applies after real marks have exhausted their cap. -/
theorem exclude [CharP F p] (s t : Finset I) (h : I → ℕ)
    (sub : t ⊆ s) (pos : ∀ i ∈ s, 0 < h i)
    (size : ∑ i ∈ s, h i < p) (N : F)
    (same : (∑ i ∈ t, (h i : F)) + N = N) : t=∅ := by
  by_contra n
  exact massNe s t h sub pos size (nonempty_iff_ne_empty.mpr n)
    (add_right_cancel (same.trans (zero_add N).symm))

/--
id: F2037
from: [I0292, F0949, E02370, E02380, E02381]
keywords: [two supports, residual multiplicity, weighted histogram, reciprocal test]

An ordinary upper digit panel and a small full field panel are a
single table for every linear test, including both reciprocal tests. -/
theorem split (A B : Finset F) (apart : Disjoint A B) (r : F) (m c f : F → F) :
    dot (A ∪ B) (fun x => if x ∈ A then r*m x else c x) f =
      r*dot A m f+dot B c f := by
  unfold dot
  rw [sum_union apart,mul_sum]
  congr 1
  · exact sum_congr rfl fun i hi => by simp only [if_pos hi,mul_assoc]
  · exact sum_congr rfl fun i hi => by
      simp only [if_neg (fun hh => disjoint_left.mp apart hh hi)]

/--
id: F2038
from: [I0292, F0949, F2037, E02381]
keywords: [deficit address, linear histogram, arbitrary repetitions, completeness]

Move all deficit contributions to the occurrence side of any
linear equation. There is no hidden distinctness requirement. -/
theorem transfer (s : Finset I) (D : Finset F) (u h m c f : F → F)
    (key weight : I → F) (ok : ∀ i ∈ s, key i ∈ D)
    (counts : ∀ x ∈ D, u x = m x + bins s key weight x) (r : F) :
    r*dot D u f+dot D c h =
      r*dot D m f+dot D c h+r*∑ i ∈ s, weight i*f (key i) := by
  rw [regroup s key weight D ok f]
  have eq : dot D u f = dot D m f+dot D (bins s key weight) f := by
    unfold dot
    rw [← sum_add_distrib]
    exact sum_congr rfl fun i hi => by rw [counts _ hi,add_mul]
  rw [eq]
  unfold dot
  ring

/--
id: F2039
from: [I0292, E02381]
keywords: [upper digit, public cap, euclidean division, replicated address]

A single interval of B consecutive values gives an exact
encoding below its cap by adding B at every deficit address. -/
theorem encode (B A m : ℤ) (pos : 0 < B) (cap : m ≤ A) :
    let d := (A-m)/B
    0 ≤ d ∧ A-B < m+B*d ∧ m+B*d ≤ A ∧ m+B*d=A-(A-m)%B := by
  have e := Int.emod_add_mul_ediv (A-m) B
  have lo := Int.emod_nonneg (A-m) pos.ne'
  have hi := Int.emod_lt_of_pos (A-m) pos
  dsimp only
  exact ⟨Int.ediv_nonneg (by omega) pos.le,by omega,by omega,by omega⟩

/--
id: F2040
from: [I0292, F2039, E02381]
keywords: [short count, unique correction multiplicity, lower bound, cap]

The deficit cost for a fixed step and upper digit interval is
forced. No order or history of assignments can reduce it. -/
theorem unique (B A m d : ℤ) (pos : 0 < B) (non : 0 ≤ d)
    (lo : A-B < m+B*d) (hi : m+B*d ≤ A) : m ≤ A ∧ d=(A-m)/B := by
  have := mul_nonneg pos.le non
  refine ⟨by omega, le_antisymm ((Int.le_ediv_iff_mul_le pos).mpr (by linarith)) ?_⟩
  apply Int.lt_add_one_iff.mp
  rw [Int.ediv_lt_iff_lt_mul pos]
  linarith

omit [DecidableEq F] in
/--
id: F2041
from: [I0292, F2034, E02380, E02381]
keywords: [positive excess, invalid location, canceled residue, counterexample]

Moving a positive excess to an unrestricted table address
would cancel every pole of the same number of illegal unit hits. -/
theorem wrongSide (s : Finset I) (r z x : F) :
    (∑ _ ∈ s, r/(z-x)) - (#s : F)*r/(z-x)=0 := by
  rw [sum_const,nsmul_eq_mul,mul_div_assoc,sub_self]

omit [DecidableEq F] in
/--
id: F2042
from: [I0292, F2033, E02381]
keywords: [characteristic bound, zero coefficient, bad address, weight sum]

If the positive mass reaches the characteristic, an illegal
unit and a single correction can cancel even at every pole. -/
theorem wrap [CharP F p] (hp : 0 < p) (r z x : F) :
    r/(z-x)+(↑(p-1:ℕ) : F)*r/(z-x)=0 := by
  have u : (1:F)+↑(p-1:ℕ)=0 := by
    conv_lhs => lhs; rw [← Nat.cast_one (R:=F)]
    rw [← Nat.cast_add,show 1+(p-1)=p by omega]
    exact CharP.cast_eq_zero F p
  rw [← add_div,← one_add_mul,u,zero_mul,zero_div]

/--
id: F2043
from: [I0292, F2030, E02383]
keywords: [aligned subcubes, Q10, dense fallback, early count panel, byte capacity]

Padded upper digits and two tile bytes fit alongside the full
body and tail even with separate dyadic alignment. -/
theorem aligned :
    let body := 448*2^19
    let tail := 448*2^9
    let n := body+tail
    n=235110400 ∧ tail ≤ 2^18 ∧ n < (256:ℕ)^4 ∧
      body/128+tail/128 ≤ 2^21 ∧ 2049 ≤ (256:ℕ)^2 ∧
      body+2^24+2*2^21+2^18 ≤ (2:ℕ)^28 ∧ body%(2^24)=0 := by decide

/--
id: F2044
from: [I0292, F2035, F2043, E02382, E02383]
keywords: [adaptive deficit list, capacity, pole count, interactive error]

With up to one correction per residual the listed pole cost
remains under one field unit beyond the affine draw. Check the
mass condition separately for arbitrary positive weights. -/
theorem price :
    let q : ℕ := (2^64-59)^2
    let n := 2*235110400
    let t := 2^22
    let a := t+1+256
    n+256*t < 2^64-59 ∧ q+(n+t+a-1)^2 ≤ 2*q := by decide

end
end Akita.DeficitLookup
