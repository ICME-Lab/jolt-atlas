import Akita.ReadoutGrid
import Akita.TiedScale

/-! I0618. A less generous upper test can make the positive tail shorter.
All steps and thresholds are integers, with Euclidean quotients. -/
namespace Akita.LowerCeiling
open Finset HeadCover
variable {D : Type*} [Fintype D]

/--
id: F4202
from: [I0618, F3951]
keywords: [strict winner, raw threshold, one-sided test, lower ceiling, leader sign]

Every covered row is safe. In particular every leader above the
strict raw threshold remains in the negative set.
-/
theorem safe (w y c : D → ℤ) (s r e T L : ℤ)
    (hs : 0 < s) (hr : 0 ≤ r) (he : 0 ≤ e)
    (hw : HeadCover.sq w ≤ r^2) (hy : HeadCover.sq (diff 1 s y c) ≤ (s*e)^2)
    (cap : L ≤ T/s) :
    (e*r + dot w c ≤ L → dot w y ≤ T) ∧
    (T < dot w y → L < e*r + dot w c) := by
  have high := (ReadoutGrid.sandwich w y c s r e T hs hr he hw hy).2
  have h : e*r + dot w c ≤ L → dot w y ≤ T := by
    intro hl
    have ok : 0 ≤ (T - dot w y)/s := by linarith only [high,hl,cap]
    have u := (Int.le_ediv_iff_mul_le hs).mp ok
    simpa only [zero_mul,sub_nonneg] using u
  exact ⟨h,fun H => lt_of_not_ge fun v => H.not_ge (h v)⟩

/--
id: F4203
from: [I0618, F4180, F4181]
keywords: [byte cap, displacement, shifted threshold, signed high, low word]

Moving the public floor toward zero cannot overflow the same byte
budget. For a negative floor the allowed interval is a singleton.
-/
theorem shifted (a U s M R e r w b L : ℤ)
    (hu : 0 < U) (hs : 0 < s) (hb : U ≤ b*s)
    (hr : 0 ≤ r ∧ r ≤ R) (he : 0 ≤ e)
    (leader : |a| ≤ (R*(M+e))*s) (candidate : |w| ≤ R*M)
    (room : 2*R*(M+e)+b < 2^23)
    (h : let F := (PolicyPrefix.round U a*U-U/2-1)/s; min F 0 ≤ L ∧ L ≤ F) :
    let x := L-e*r-w
    (-128 ≤ x/65536 ∧ x/65536 < 128 ∧
      0 ≤ x%65536 ∧ x%65536 < 65536 ∧ x%65536+(x/65536)*65536 = x) := by
  have std := (TiedScale.slack a U s M R e r w b hu hs hb hr he leader candidate).trans_lt room
  have r0 := hr.1.trans hr.2
  have bb := nonneg_of_mul_nonneg_left (hu.le.trans hb) hs
  have x := (abs_le.mp candidate).2
  have z : e*r+w < 2^23 := by
    have y := mul_le_mul_of_nonneg_left hr.2 he
    linarith only [x,y,room,bb,mul_nonneg r0 he,(abs_nonneg _).trans candidate]
  rw [abs_lt] at std
  dsimp only at h ⊢
  apply TiedScale.digits
  rw [abs_lt]
  omega

variable {ι : Type*}

def charge (p L : ℤ) : ℕ :=
  (if p ≤ L-65536 then 5 else 0) + (if L < p then 13 else 0)

/--
id: F4204
from: [I0618, E04406]
keywords: [integer ceiling, breakpoint, weighted interval, monotonicity]

For each allowed L find a lower endpoint or submitted value with no
higher cost on any row. Count repeated scores with multiplicity.
-/
theorem slide (rows : Finset ι) (p : ι → ℤ) (lo L : ℤ) (h : lo ≤ L) :
    ∃ x ∈ insert lo (rows.image p), lo ≤ x ∧ x ≤ L ∧
       (∀ i ∈ rows, (x < p i ↔ L < p i)) ∧
       (∑ i ∈ rows, charge (p i) x) ≤ ∑ i ∈ rows, charge (p i) L := by
  let s := (insert lo (rows.image p)).filter (· ≤ L)
  have hlo : lo ∈ s := mem_filter.mpr ⟨mem_insert_self _ _,h⟩
  have ne : s.Nonempty := ⟨_,hlo⟩
  let x := s.max' ne
  obtain ⟨inside,b⟩ := mem_filter.mp (show x ∈ s from max'_mem _ _)
  have same : ∀ i ∈ rows, (x < p i ↔ L < p i) := by
    intro i hi
    exact ⟨fun hx => lt_of_not_ge fun hp => hx.not_ge (le_max' _ _
      (mem_filter.mpr ⟨mem_insert_of_mem (mem_image_of_mem _ hi),hp⟩)),lt_of_le_of_lt b⟩
  refine ⟨x,inside,le_max' _ _ hlo,b,same,?_⟩
  refine sum_le_sum fun i hi => ?_
  unfold charge
  simp only [same i hi]
  split_ifs <;> omega

/--
id: F4205
from: [I0618, F4204]
keywords: [breakpoint search, argmin, weighted window, integer interval]

A minimum found on the finite set of eligible breakpoints is globally
optimal over all integral ceilings in the interval.
-/
theorem optimal (rows : Finset ι) (p : ι → ℤ) (lo hi best : ℤ)
    (test : ∀ x ∈ insert lo (rows.image p), lo ≤ x → x ≤ hi →
      (∑ i ∈ rows, charge (p i) best) ≤ ∑ i ∈ rows, charge (p i) x)
    (L : ℤ) (h : lo ≤ L ∧ L ≤ hi) :
    (∑ i ∈ rows, charge (p i) best) ≤ ∑ i ∈ rows, charge (p i) L := by
  obtain ⟨x,a,b,c,_,d⟩ := slide rows p lo L h.1
  exact (test x a b (c.trans h.2)).trans d

/--
id: F4206
from: [I0618, E04406]
keywords: [interval test, exact outsider, support width, one word, lower bound]

Characterize the possibility of omitting every edit on a given
subset. The empty set still needs a legal interval.
-/
theorem clean (rows : Finset ι) (p : ι → ℤ) (lo hi : ℤ) (h : lo ≤ hi) :
    (∃ x, lo ≤ x ∧ x ≤ hi ∧ ∀ i ∈ rows, charge (p i) x = 0) ↔
      (∀ i ∈ rows, p i ≤ hi ∧ lo < p i + 65536) ∧
      (∀ i ∈ rows, ∀ j ∈ rows, p i < p j + 65536) := by
  constructor
  · rintro ⟨x,a,b,c⟩
    have ok : ∀ i ∈ rows, p i ≤ x ∧ x < p i + 65536 := by
      intro i m
      have d := c i m
      unfold charge at d
      split_ifs at d <;> omega
    exact ⟨fun i m => ⟨(ok i m).1.trans b,a.trans_lt (ok i m).2⟩,
      fun i m j n => (ok i m).1.trans_lt (ok j n).2⟩
  · rintro ⟨a,b⟩
    let s := insert lo (rows.image p)
    have u : lo ∈ s := mem_insert_self _ _
    have ne : s.Nonempty := ⟨_,u⟩
    let x := s.max' ne
    have m : x = lo ∨ ∃ i ∈ rows, p i = x :=
      (mem_insert.mp (show x ∈ s from max'_mem _ _)).imp_right mem_image.mp
    refine ⟨x,le_max' _ _ u,?_,?_⟩
    · rcases m with v|⟨i,g,e⟩
      · exact v.le.trans h
      · exact e ▸ (a i g).1
    · intro j g
      have l : p j ≤ x := le_max' _ _ (mem_insert_of_mem (mem_image_of_mem _ g))
      have v : x < p j + 65536 := by
        rcases m with r|⟨i,w,e⟩
        · exact r.le.trans_lt (a j g).2
        · exact e ▸ b i w j g
      unfold charge
      split_ifs <;> omega

end Akita.LowerCeiling
