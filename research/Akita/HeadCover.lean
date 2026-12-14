import Akita.LongReply
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-! Reuse an input embedding as an exact vocabulary exception. The
remaining candidates share a one-sided certificate at a reference
input. Both the norm and the reference claims must be authenticated. -/
namespace Akita.HeadCover
open Finset Causal
variable {D : Type*} [Fintype D]

def dot (w x : D → ℤ) := ∑ j, w j * x j
def sq (x : D → ℤ) := ∑ j, x j ^ 2
def diff (p h : ℤ) (x a : D → ℤ) (j : D) := p * x j - h * a j

/--
id: F0543
from: [I0131]
keywords: [vocabulary projection, representative cover, residual decomposition]

Rewriting an input as a multiple of a representative and a residual is exact over integers.
-/
theorem error (w x a : D → ℤ) (p h : ℤ) :
    dot w (diff p h x a) = p * dot w x - h * dot w a := by
  unfold dot diff
  rw [Finset.mul_sum, Finset.mul_sum, ← sum_sub_distrib]
  exact sum_congr rfl (fun _ _ => by ring)

/--
id: F0544
from: [I0131]
keywords: [vocabulary projection, representative cover, squared norm]

An upper bound on the squared norm suffices. Squaring a budget requires a sign check.
-/
theorem bound (w v : D → ℤ) (r b : ℤ) (norm : sq w ≤ r)
    (pos : 0 ≤ b) (budget : r * sq v ≤ b^2) : dot w v ≤ b := by
  have h : dot w v ^ 2 ≤ sq w * sq v := sum_mul_sq_le_sq_mul_sq univ w v
  have hv : 0 ≤ sq v := sum_nonneg (fun _ _ => sq_nonneg _)
  have t := h.trans ((mul_le_mul_of_nonneg_right norm hv).trans budget)
  nlinarith

/--
id: F0545
from: [I0131, F0543, F0544]
keywords: [vocabulary projection, representative cover, score transfer]

An authenticated upper score at a reference vector certifies a target row under this integer budget.
-/
theorem transfer (w x a : D → ℤ) (r p h u t : ℤ)
    (norm : sq w ≤ r) (hp : 0 < p) (hh : 0 ≤ h) (anchor : dot w a ≤ u)
    (sign : 0 ≤ p * t - h * u)
    (budget : r * sq (diff p h x a) ≤ (p * t - h * u)^2) :
    dot w x ≤ t := by
  have e := bound w _ _ _ norm sign budget
  rw [error] at e
  apply le_of_mul_le_mul_left _ hp
  linarith [mul_le_mul_of_nonneg_left anchor hh]

/--
id: F0546
from: [I0131, F0545]
keywords: [vocabulary projection, representative cover, negative budget counterexample]

An identical query still gives a false transfer if a negative budget is squared.
-/
theorem signNeeded :
    ∃ w x a : Fin 1 → ℤ, ∃ t : ℤ, dot w a ≤ 1 ∧
      sq w * sq (diff 1 1 x a) ≤ (1*t - 1*1)^2 ∧ t < dot w x := by
  refine ⟨fun _ => 1, fun _ => 1, fun _ => 1, 0, ?_⟩
  norm_num [dot,sq,diff]

/--
id: F0547
from: [I0131, F0499]
keywords: [vocabulary projection, representative cover, causal token reuse]

Each internal winner of this causal prefix has a subsequent authenticated input occurrence.
-/
theorem nextInput (ids : ℕ → ℕ) (j : ℕ) (hj : j < 1000) :
    ∃ i < 1024, ids i = ids (24 + j) := ⟨_,by omega,rfl⟩

/--
id: F0548
from: [I0131, F0547]
keywords: [vocabulary projection, representative cover, final token]

The last token may need an independent row check.
-/
theorem lastFresh :
    ∃ ids : ℕ → ℕ, ∀ i < 1024, ids i ≠ ids 1024 :=
  ⟨id,fun _ hi => ne_of_lt hi⟩

/--
id: F0549
from: [I0131, F0190, F0547]
keywords: [vocabulary projection, representative cover, greedy winner]

Direct comparisons on known tokens and strict upper bounds elsewhere suffice for the original tie rule.
-/
theorem direct (w : ℕ → D → ℤ) (x : D → ℤ) (winner : ℕ)
    (known : ℕ → Prop) (hw : winner < 151936) (seen : known winner)
    (y : ℤ) (actual : ∀ i < 151936, known i →
      0 ≤ gap y (dot (w i) x) i winner)
    (short : ∀ i, known i → i = winner → gap y (dot (w i) x) i winner < 1024)
    (elsewhere : ∀ i < 151936, ¬ known i → dot (w i) x ≤ 1024*y + 511 - 1024) :
    y = logit (dot (w winner) x) ∧ (∀ i < 151936, logit (dot (w i) x) ≤ y) ∧
    (∀ i < winner, logit (dot (w i) x) < y) := by
  refine (greedy (fun i => dot (w i) x) 151936 winner hw y).mp ⟨?_,short _ seen rfl⟩
  intro i hi
  by_cases h : known i
  · exact actual i hi h
  · have z := elsewhere i hi h
    simp only [gap]
    split <;> omega

/--
id: F0550
from: [I0131, F0545, F0549]
keywords: [vocabulary projection, representative cover, unknown labels]

All vocabulary labels are bounded by an authenticated representative plus exact tied exceptions.
-/
theorem covered (w : ℕ → D → ℤ) (x a : D → ℤ) (winner : ℕ)
    (known : ℕ → Prop) (hw : winner < 151936) (seen : known winner)
    (y p h : ℤ) (hp : 0 < p) (hh : 0 ≤ h)
    (u r : ℕ → ℤ)
    (actual : ∀ i < 151936, known i →
      0 ≤ gap y (dot (w i) x) i winner)
    (value : y = logit (dot (w winner) x))
    (cert : ∀ i < 151936, ¬ known i →
      sq (w i) ≤ r i ∧ dot (w i) a ≤ u i ∧
      0 ≤ p*(1024*y + 511 - 1024) - h*u i ∧
      r i * sq (diff p h x a) ≤ (p*(1024*y + 511 - 1024) - h*u i)^2) :
    (∀ i < 151936, logit (dot (w i) x) ≤ y) ∧
    (∀ i < winner, logit (dot (w i) x) < y) := by
  have short : ∀ i, known i → i = winner → gap y (dot (w i) x) i winner < 1024 := by
    rintro _ _ rfl
    simp only [gap, logit, lt_self_iff_false, if_false] at value ⊢
    omega
  refine (direct w x winner known hw seen y actual short ?_).2
  intro i hi notin
  obtain ⟨norm,anchor,sign,budget⟩ := cert i hi notin
  exact transfer _ _ _ _ _ _ _ _ norm hp hh anchor sign budget

/--
id: F0551
from: [I0131, F0550]
keywords: [vocabulary projection, representative cover, known rows]

Known candidate products can enter the right side without changing the common projection on the left.
-/
theorem masked {I K : Type*} [CommRing K] (s : Finset I)
    (known : I → Prop) [DecidablePred known] (c y u : I → K) :
    ∑ i ∈ s, c i * ((if known i then y i else u i) - y i) =
      ∑ i ∈ s.filter (fun i => ¬ known i), c i * (u i - y i) := by
  rw [sum_filter]
  refine sum_congr rfl (fun i _ => ?_)
  by_cases h : known i <;> simp [h]

/--
id: F0552
from: [I0131, F0504]
keywords: [vocabulary projection, representative cover, norm buckets]

The observed ten-bucket census saves twenty whole low tables before selector, registration and verification costs.
-/
theorem counts :
    Panels.low 1024 (1001-238) = 136 ∧
    (156-136) * (2:ℕ)^24 * 3 / 8 = 125829120 ∧
    238*151936*1024 = 37028626432 ∧ 132*1001*1024 = 135303168 ∧
    316163*1024 = 323750912 ∧ 763*10*4=30520 := by decide

end Akita.HeadCover
