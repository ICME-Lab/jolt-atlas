import Akita.FoldedCover

/-! I0485. Exact output decisions from a short auxiliary input. -/
namespace Akita.CoarseWinner
open Finset HeadCover Causal FoldedCover

variable {D : Type*} [Fintype D]

/--
id: F3301
from: [I0485, F0543, F0544, F0557, E03442, E03444]
keywords: [vocabulary projection, coarse input, integer Cauchy, separable threshold]

The approximation is arbitrary. Only its certified distance matters.
-/
theorem coarse (w y u : D → ℤ) (s R e T : ℤ)
    (hs : 0 < s) (hr : 0 ≤ R) (he : 0 ≤ e)
    (hw : HeadCover.sq w ≤ R^2) (hy : HeadCover.sq (diff 1 s y u) ≤ (s*e)^2)
    (good : dot w u ≤ T/s - R*e) : dot w y ≤ T := by
  have top := (Int.le_ediv_iff_mul_le hs).mp (le_sub_iff_add_le.mp good)
  have budget : R^2 * HeadCover.sq (diff 1 s y u) ≤ (R*(s*e))^2 := by
    rw [mul_pow R]
    exact mul_le_mul_of_nonneg_left hy (sq_nonneg _)
  have h := bound w _ _ _ hw (by positivity : 0 ≤ R*(s*e)) budget
  rw [error] at h
  linarith

/--
id: F3302
from: [I0485, F1353, F1354, E03444]
keywords: [squared error, signed lifting, auxiliary input, norm certification]

The error for a 12-bit signed auxiliary input and a bounded scale can
be certified as a single dot product even on a relaxed final-state box.
-/
theorem energy (y u : Row) (s c : ℤ) (hs : |s| ≤ 2048)
    (hy : ∀ j, |y j| ≤ 505680) (hu : ∀ j, |u j| ≤ 2048)
    (hc : |c| ≤ 2^56)
    (eqn : (c : ZMod P) = (HeadCover.sq (diff 1 s y u) : ZMod P)) :
    c = HeadCover.sq (diff 1 s y u) := by
  have h : ∀ j, |diff 1 s y u j| ≤ 2^23 := by
    intro j
    have t : |s*u j| ≤ (2048:ℤ)*2048 := by
      rw [abs_mul]
      exact mul_le_mul hs (hu j) (abs_nonneg _) (by decide)
    unfold diff
    rw [one_mul]
    exact (abs_sub _ _).trans ((add_le_add (hy j) t).trans (by decide))
  have f : HeadCover.sq (diff 1 s y u) = dot (diff 1 s y u) (diff 1 s y u) := by
    simp only [HeadCover.sq,dot,pow_two]
  rw [f] at eqn ⊢
  exact liftDot _ _ h h c hc eqn

/--
id: F3303
from: [I0485, F0058, F1353, E03446]
keywords: [signed displacement, sparse exception, range check, integer lift]

The exact claim is independent of the unsigned encoding of its displacement.
-/
theorem word (w u : Row) (L r a : ℤ)
    (hw : ∀ j, |w j| ≤ 2^23) (hu : ∀ j, |u j| ≤ 2^23)
    (hl : |L| ≤ 2^32) (hr : 0 ≤ r ∧ r < 65536) (ha : |a| ≤ 2^32)
    (eqn : ((L-r-a : ℤ) : ZMod P) = (dot w u : ZMod P)) :
    L - dot w u = r + a := by
  have bound : |L-r-a| ≤ 2^56 := by
    rw [abs_le] at hl ha ⊢
    omega
  have d := Parity.no_wrap bound (magnitude u w hu hw) (by decide) eqn
  omega

/--
id: F3304
from: [I0485, F3301, F3303, E03446, E03447]
keywords: [signed displacement, one-sided cover, exception incidence, coarse comparison]

Use a common integer cap L for an entire group. A positive displacement
is a high part. Only a negative displacement can require a direct edge.
-/
theorem edge (w y u : D → ℤ) (s R e T L r a : ℤ)
    (hs : 0 < s) (hr : 0 ≤ R) (he : 0 ≤ e)
    (hw : HeadCover.sq w ≤ R^2) (hy : HeadCover.sq (diff 1 s y u) ≤ (s*e)^2)
    (link : L - dot w u = r + a) (lo : 0 ≤ r)
    (cap : L ≤ T/s - R*e)
    (direct : a < 0 → dot w y ≤ T) : dot w y ≤ T := by
  rcases lt_or_ge a 0 with h|h
  · exact direct h
  exact coarse w y u s R e T hs hr he hw hy (by omega)

/--
id: F3305
from: [I0485, F0190, F3304, E03444, E03447]
keywords: [greedy decoding, original Q10, first maximum, covered vocabulary]

Each ordinary vocabulary row may use the same anchor and a different
registered radius. The exact score of the named winner fixes both caps.
-/
theorem rounded (n k : ℕ) (hk : k < n) (w : ℕ → D → ℤ) (y u : D → ℤ)
    (s e : ℤ) (R L r a : ℕ → ℤ) (hs : 0 < s) (he : 0 ≤ e)
    (hy : HeadCover.sq (diff 1 s y u) ≤ (s*e)^2)
    (h : ∀ i < n,
      let T := 1024*logit (dot (w k) y) + 511 - (if i < k then 1024 else 0)
      0 ≤ R i ∧ HeadCover.sq (w i) ≤ (R i)^2 ∧ L i - dot (w i) u = r i + a i ∧
      0 ≤ r i ∧ L i ≤ T/s - R i*e ∧ (a i < 0 → dot (w i) y ≤ T)) :
    (∀ i < n, logit (dot (w i) y) ≤ logit (dot (w k) y)) ∧
    (∀ i < k, logit (dot (w i) y) < logit (dot (w k) y)) := by
  apply And.right ((greedy (fun i => dot (w i) y) n k hk (logit (dot (w k) y))).mp ?_)
  constructor
  · intro i hi
    obtain ⟨p,q,g,l,v,f⟩ := h i hi
    unfold gap
    exact sub_nonneg.mpr (edge (w i) y u s (R i) e _ _ _ _ hs p he q hy g l v f)
  · simp only [gap,lt_self_iff_false,if_false,logit]
    omega

/--
id: F3306
from: [I0485, F1363, E03448]
keywords: [sparse comparison, row selector, channel projection, embedding link]

Each of the two terminal views after reducing a sparse edge list
can be folded with another row read at its own channel point.
-/
theorem twoViews {I J F : Type*} [Fintype I] [Fintype J] [DecidableEq I] [Field F]
    (W : I → D → F) (slot : J → I) (a : J → F) (b : I → F)
    (g h : D → F) (v : F) :
    (∑ i, b i * ip (W i) h) + v * (∑ j, a j * ip (W (slot j)) g) =
    ∑ i, ∑ d, W i d * (b i * h d + v * scatter slot a i * g d) := by
  rw [transpose slot a (fun i => ip (W i) g),mul_sum,←sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  unfold ip
  simp only [mul_sum,←sum_add_distrib]
  exact sum_congr rfl fun d _ => by ring

end Akita.CoarseWinner
