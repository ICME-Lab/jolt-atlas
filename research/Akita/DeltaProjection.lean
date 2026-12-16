import Akita.DeltaAdjoint

/-! I0394. Compare an entire Gated DeltaNet output and its final state
to one input-only projection with adaptive feedback. -/
namespace Akita.DeltaProjection
open Finset Readback DeltaAdjoint
noncomputable section
variable {T : ℕ} {I J F : Type*} [Field F] [Fintype I] [Fintype J]

abbrev Rows (T : ℕ) (I : Type*) := Fin T ⊕ I
def time (p : Rows T I → F) (t : ℕ) := if h : t < T then p (.inl ⟨t,h⟩) else 0
def finish (p : Rows T I → F) (i : I) := p (.inr i)

def actual (T : ℕ) (q : ℕ → I → F) (s : ℕ → J → I → F) : Rows T I → J → F
  | .inl t, j => dot (q t.val) (s (t.val+1) j)
  | .inr i, j => s T j i

def read (u : J → F) (p : Rows T I → F) (x : Rows T I → J → F) :=
  ∑ i, p i * dot u (x i)

def target (T : ℕ) (u : J → F) (h : I → F) (t : ℕ → F) (v : ℕ → J → F)
    (initial : J → I → F) :=
  (∑ i, h i * ∑ j, u j * initial j i) + ∑ n ∈ range T, t n * dot u (v n)

variable (a b : ℕ → F) (k q : ℕ → I → F) (v : ℕ → J → F) (s : ℕ → J → I → F)

omit [Fintype J] in
/--
id: F2660
from: [I0394, F2659, E02774]
keywords: [weighted column, final state, cache, Gated DeltaNet]

One random row vector covers token outputs and final key rows. -/
theorem column (p : Rows T I → F) {h : ℕ → I → F} {t : ℕ → F}
    (ok : Valid a b (time p) k q T (finish p) h t)
    (step : ∀ i < T, ∀ j, s (i+1) j = update (a i) (b i) (v i j) (k i) (s i j)) (j : J) :
    ∑ i, p i * actual T q s i j =
      dot (h 0) (s 0 j) + ∑ i ∈ range T, t i * v i j := by
  have e := eliminate a b (time p) k q ok v s step j
  rw [← Fin.sum_univ_eq_sum_range] at e
  rw [Fintype.sum_sum_type]
  simpa only [time,Fin.isLt,dif_pos,Fin.eta,finish,actual,dot] using e

/--
id: F2661
from: [I0394, F0943, F2660, E02774]
keywords: [value projection, transpose, shared scalar, Gated DeltaNet]

The target needs projected inputs and the initial boundary only,
even when the certificate depends on both masks. -/
theorem reduce (u : J → F) (p : Rows T I → F) {h : ℕ → I → F} {t : ℕ → F}
    (ok : Valid a b (time p) k q T (finish p) h t)
    (step : ∀ i < T, ∀ j, s (i+1) j = update (a i) (b i) (v i j) (k i) (s i j)) :
    read u p (actual T q s) = target T u (h 0) t v (s 0) := by
  calc
    _ = ∑ j, u j * ∑ i, p i * actual T q s i j := by
      simp only [read,dot,mul_sum]
      rw [sum_comm]
      exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring
    _ = _ := by
      simp only [column a b k q v s p ok step, target,dot,mul_add,sum_add_distrib,mul_sum]
      congr 1
      · rw [sum_comm]
        exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
      · rw [sum_comm]
        exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring

/--
id: F2662
from: [I0394, F0946, F0947, F2658, F2661, E02774]
keywords: [rank-one test, conditional soundness, adaptive feedback, Gated DeltaNet]

For a fixed false output or boundary, exact feedback and projection
can pass on at most two field units of mask pairs. -/
theorem missed [Fintype F] [DecidableEq F] [DecidableEq I] [DecidableEq J]
    (step : ∀ i < T, ∀ j, s (i+1) j = update (a i) (b i) (v i j) (k i) (s i j))
    (y : Rows T I → J → F) (bad : y ≠ actual T q s)
    (yes : Finset ((J → F) × (Rows T I → F)))
    (eq : ∀ w ∈ yes, ∃ h t,
      Valid a b (time w.2) k q T (finish w.2) h t ∧
      read w.1 w.2 y = target T w.1 (h 0) t v (s 0)) :
    Suffix.bound (Suffix.Q F) 2 yes := by
  obtain ⟨i,hi⟩ := Function.ne_iff.mp bad
  obtain ⟨j,hj⟩ := Function.ne_iff.mp hi
  apply Reciprocals.rankOne 0 (y - actual T q s) i j (sub_ne_zero.mpr hj)
  intro w hw
  obtain ⟨h,t,valid,check⟩ := eq w hw
  rw [← reduce a b k q v s w.1 w.2 valid step] at check
  simp only [Pi.sub_apply,mul_sub,sum_sub_distrib,zero_add]
  exact sub_eq_zero.mpr check

end
end Akita.DeltaProjection
