import Akita.CappedMass

/-! I0674. Simultaneous interval rounding for downward-closed tests. -/
namespace Akita.SafeOrigin
open Finset
variable {I : Type*}

def pick (a b c : ℤ) := max a (min b c)
def low (x a b : ℤ) := if 0 ≤ x then x*a else x*b
def code (A B : I → ℤ) (c : ℤ) (i : I) := pick (A i) (B i) c - c
def meets (A B : I → ℤ) (c : ℤ) (z : I → ℤ) :=
  ∀ i, A i ≤ z i+c ∧ z i+c ≤ B i
def safe (P : (I → ℤ) → Finset I → ℤ → Prop) (z : I → ℤ) :=
  ∀ x s H, P x s H → ∀ r ⊆ s, ∑ i ∈ r, x i*z i ≤ H
def cuts (P : (I → ℤ) → Finset I → ℤ → Prop) (A B : I → ℤ) (c : ℤ) :=
  ∀ x s H, P x s H → ∀ r ⊆ s,
    (∑ i ∈ r, low (x i) (A i) (B i)) - (∑ i ∈ r, x i)*c ≤ H

/--
id: F4622
from: [I0674, F4569, E04757]
keywords: [nearest admissible code, signed product, positive part, projected interval]

The coefficient nearest the origin minimizes the positive part of
each signed product, for every multiplier at once.
-/
theorem project (a b c x : ℤ) (ab : a ≤ b) :
    (a ≤ pick a b c ∧ pick a b c ≤ b) ∧
    max (x*(pick a b c-c)) 0 = max (low x a b - x*c) 0 := by
  unfold pick low
  refine ⟨⟨le_max_left _ _, max_le ab (min_le_left _ _)⟩,?_⟩
  rcases le_total 0 x with pos | neg
  · rw [if_pos pos]
    by_cases h : c ≤ a
    · rw [min_eq_right (h.trans ab), max_eq_left h, mul_sub]
    · have k : max a (min b c) ≤ c := max_le (by omega) (min_le_right _ _)
      rw [max_eq_right (mul_nonpos_of_nonneg_of_nonpos pos (sub_nonpos.mpr k)),
        max_eq_right (sub_nonpos.mpr (mul_le_mul_of_nonneg_left (by omega) pos))]
  · by_cases z : x=0
    · simp [z]
    rw [if_neg (by omega)]
    by_cases h : b ≤ c
    · rw [min_eq_left h, max_eq_right ab, mul_sub]
    · have k : c ≤ max a (min b c) :=
        le_max_of_le_right (le_min (by omega) le_rfl)
      rw [max_eq_right (mul_nonpos_of_nonpos_of_nonneg neg (sub_nonneg.mpr k)),
        max_eq_right (sub_nonpos.mpr (mul_le_mul_of_nonpos_left (by omega) neg))]

/--
id: F4623
from: [I0674, F4620, E04757, E04761]
keywords: [submask test, signed partial sum, maximum over subsets, positive support]

A family of upper bounds on all subsets of one tile depends
only on the positive parts of its terms.
-/
theorem allSubsets (s : Finset I) (v : I → ℤ) (H : ℤ) :
    (∀ r ⊆ s, ∑ i ∈ r, v i ≤ H) ↔ ∑ i ∈ s, max (v i) 0 ≤ H := by
  constructor
  · intro h
    apply le_trans _ (h (s.filter fun i => 0 ≤ v i) (filter_subset _ _))
    rw [sum_filter]
    refine sum_le_sum fun i _ => ?_
    split <;> omega
  · intro h r sub
    exact (sum_le_sum (s:=r) fun i _ => le_max_left (v i) 0).trans
      ((sum_le_sum_of_subset_of_nonneg sub fun i _ _ => le_max_right (v i) 0).trans h)

variable (P : (I → ℤ) → Finset I → ℤ → Prop) (A B : I → ℤ)

/--
id: F4624
from: [I0674, F4570, E04761]
keywords: [necessary origin cuts, signed endpoint, tile mass, affine inequalities]

Every feasible rounding and origin passes the endpoint tests.
-/
theorem necessary (c : ℤ) (z : I → ℤ) (box : meets A B c z) (ok : safe P z) :
    cuts P A B c := by
  intro x s H hp r sub
  apply le_trans _ (ok x s H hp r sub)
  rw [sum_mul,← sum_sub_distrib]
  refine sum_le_sum fun i _ => ?_
  have h := box i
  unfold low
  split_ifs with pos
  · linarith only [mul_le_mul_of_nonneg_left h.1 pos]
  · linarith only [mul_le_mul_of_nonpos_left h.2 (le_of_not_ge pos)]

/--
id: F4625
from: [I0674, F4622, F4623, E04761, E04762]
keywords: [optimal code, signed clipping, submask constraint, one rounding for all inputs]

The canonical vector obtained from the origin realizes every cut.
-/
theorem canonical (c : ℤ) (ab : ∀ i, A i ≤ B i) (h : cuts P A B c) :
    meets A B c (code A B c) ∧ safe P (code A B c) := by
  refine ⟨fun i => ?_,?_⟩
  · simpa [code] using (project (A i) (B i) c 0 (ab i)).1
  intro x s H hp
  have upper : ∀ r ⊆ s, ∑ i ∈ r, (low (x i) (A i) (B i) - x i*c) ≤ H := by
    intro r sub
    rw [sum_sub_distrib,← sum_mul]
    exact h x s H hp r sub
  rw [allSubsets] at upper ⊢
  apply le_trans _ upper
  exact sum_le_sum fun i _ => (project (A i) (B i) c (x i) (ab i)).2.le

/--
id: F4626
from: [I0674, F4624, F4625, E04761]
keywords: [simultaneous feasibility, signed tile, origin shift, quantization interval]

The endpoint inequalities suffice for a single vector chosen
before seeing any input. The family of signed rows may be infinite.
-/
theorem choose (c : ℤ) (ab : ∀ i, A i ≤ B i) :
    (∃ z, meets A B c z ∧ safe P z) ↔ cuts P A B c := by
  constructor
  · rintro ⟨z,hz,ok⟩
    exact necessary P A B c z hz ok
  · intro h
    exact ⟨_,canonical P A B c ab h⟩

/--
id: F4627
from: [I0674, F4626, E04761]
keywords: [integer interval of origins, mixed signs, zero tile mass, interpolation]

Between two feasible origins every integer origin is feasible.
No assumption on the signs of the row sums is necessary.
-/
theorem between (a b c : ℤ) (ac : a ≤ c) (cb : c ≤ b)
    (left : ∃ z, meets A B a z ∧ safe P z)
    (right : ∃ z, meets A B b z ∧ safe P z) :
    ∃ z, meets A B c z ∧ safe P z := by
  have ab : ∀ i, A i ≤ B i := by
    obtain ⟨_,box,_⟩ := left
    exact fun i => (box i).1.trans (box i).2
  rw [choose P A B _ ab] at left right ⊢
  intro x s H hp r sub
  rcases le_total 0 (∑ i ∈ r, x i) with pos|neg
  · exact le_trans (sub_le_sub_left (mul_le_mul_of_nonneg_left ac pos) _)
      (left x s H hp r sub)
  · exact le_trans (sub_le_sub_left (mul_le_mul_of_nonpos_left cb neg) _)
      (right x s H hp r sub)

/--
id: F4628
from: [I0674, F4569, E04757]
keywords: [asymmetric storage, clipped weight, allowable offset, signed code]

When the storage range contains zero it suffices to intersect
its constraints with the admissible origins.
-/
theorem storage (l u c : ℤ) (hl : l ≤ 0) (hu : 0 ≤ u) (ab : ∀ i, A i ≤ B i) (i : I) :
    (l ≤ code A B c i ∧ code A B c i ≤ u) ↔ A i-u ≤ c ∧ c ≤ B i-l := by
  have h := ab i
  unfold code pick
  omega

variable [Fintype I]
open CappedMass

def bounded (u z : I → ℤ) (M L H : ℤ) :=
  ∀ x, row u M x → ∀ s : Finset I, -L ≤ ∑ i ∈ s, x i*z i ∧ ∑ i ∈ s, x i*z i ≤ H

def tests (u : I → ℤ) (M L H : ℤ) (x : I → ℤ) (_ : Finset I) (h : ℤ) :=
  (row u M x ∧ h=H) ∨ (row u M (-x) ∧ h=L)

/--
id: F4629
from: [I0674, F4621, E04761]
keywords: [pairing signs, two-sided bounds, partial sums, family of tests]

The two signed test families describe exactly the two-sided bound.
-/
theorem signs (u z : I → ℤ) (M L H : ℤ) :
    bounded u z M L H ↔ safe (tests u M L H) z := by
  have rev (x : I → ℤ) (s : Finset I) :
      ∑ i ∈ s, (-x) i*z i ≤ L ↔ -L ≤ ∑ i ∈ s, x i*z i := by
    simp only [Pi.neg_apply,neg_mul,sum_neg_distrib]
    omega
  constructor
  · intro h x s k test r _
    rcases test with ⟨hx,rfl⟩|⟨hx,rfl⟩
    · exact (h x hx r).2
    · simpa only [neg_neg] using (rev (-x) r).mpr (h (-x) hx r).1
  · intro h x hx s
    exact ⟨(rev x s).mp (h (-x) s L (.inr ⟨by simpa,rfl⟩) s (Subset.refl _)),
      h x s H (.inl ⟨hx,rfl⟩) s (Subset.refl _)⟩

/--
id: F4630
from: [I0674, F4621, F4622, F4624, F4625, F4628, F4629, E04762]
keywords: [capped inputs, two dual thresholds, rounding feasibility, accumulator width, storage interval]

At a given origin, two scalar witnesses and coordinate tests
decide simultaneous storage, rounding and all partial sums.
-/
theorem joint (u : I → ℤ) (c l b M L H : ℤ) (ab : ∀ i, A i ≤ B i)
    (hl : l ≤ 0) (hb : 0 ≤ b) (caps : ∀ i, 0 ≤ u i) (lo : 0 < M) (hi : M ≤ ∑ i, u i) :
    (∃ z, meets A B c z ∧ (∀ i, l ≤ z i ∧ z i ≤ b) ∧ bounded u z M L H) ↔
      (∀ i, A i-b ≤ c ∧ c ≤ B i-l) ∧
      (∃ t, price u (positive (code A B c)) M t ≤ H) ∧
      (∃ t, price u (positive (-code A B c)) M t ≤ L) := by
  rw [← CappedMass.safe _ _ _ _ _ caps lo hi]
  constructor
  · rintro ⟨z,box,mem,h⟩
    have cut := necessary _ A B c z box ((signs u z M L H).mp h)
    have pass := (canonical _ A B c ab cut).2
    refine ⟨fun i => ?_,(signs _ _ _ _ _).mpr pass⟩
    have p := box i
    have q := mem i
    omega
  · rintro ⟨mem,h⟩
    refine ⟨code A B c,fun i => ?_,fun i => (storage A B l b c hl hb ab i).mpr (mem i),h⟩
    simpa [code] using (project (A i) (B i) c 0 (ab i)).1

end Akita.SafeOrigin
