import Akita.AffineProbes

/-! I0702. Unimodular sample points turn rational representations
of integer functions into integer coefficients. -/
namespace Akita.ProbeIntegral
open AffineProbes Finset
open SharedDivisor (low)

variable {n : ℕ} {B : ℤ} {D : Fin n → ℤ → ℤ} {p : Fin n → ℤ} {f : ℤ → ℤ}

def table (K : Type) [CommRing K] (D : Fin n → ℤ → ℤ) (i : Fin n) (x : ℤ) : K :=
  D i x

structure Samples (B : ℤ) (D : Fin n → ℤ → ℤ) (p : Fin n → ℤ) : Prop where
  zero : low B 0
  one : low B 1
  anchors : ∀ i, D i 0=0 ∧ D i 1=0
  diagonal : ∀ i, low B (p i) ∧ D i (p i)=1
  above : ∀ i j, i<j → D j (p i)=0

def integral (B : ℤ) (D : Fin n → ℤ → ℤ) (f : ℤ → ℤ) : Prop :=
  ∃ c d : ℤ, ∃ a : Fin n → ℤ, ∀ x, low B x → f x=c+d*x+∑ i, a i*D i x

/--
id: F5085
from: [I0280, I0702, F1907, E02305, E04989]
keywords: [integral coefficients, triangular samples, integer interpolation, unit diagonal]

Each rational coefficient is integral if the previous ones can
be subtracted using integer arithmetic and the pivot is one.
-/
theorem eliminate (s : Samples B D p) (t : Fin n → ℚ)
    (h : ∀ i, ∃ z : ℤ, (z:ℚ)=∑ j, t j*D j (p i)) :
    ∀ i, ∃ z : ℤ, (z:ℚ)=t i := by
  intro i
  induction i using WellFoundedLT.induction with
  | ind i ih =>
    have each (j : Fin n) : ∃ z : ℤ, (z:ℚ)=if j=i then 0 else t j*D j (p i) := by
      rcases lt_trichotomy j i with lt|eq|gt
      · obtain ⟨v,e⟩ := ih j lt
        exact ⟨v*D j (p i),by rw [if_neg lt.ne,Int.cast_mul,e]⟩
      · exact ⟨0,by simp [eq]⟩
      · exact ⟨0,by simp [s.above _ _ gt]⟩
    choose g hg using each
    obtain ⟨v,e⟩ := h i
    have id : (v:ℚ)=t i+↑(∑ j, g j) := by
      calc
        _ = ∑ j, t j*D j (p i) := e
        _ = ∑ j, ((if j=i then t i else 0)+(g j:ℚ)) := by
          refine sum_congr rfl (fun j _ => ?_)
          rw [hg]
          by_cases eq : j=i
          · simp [eq,(s.diagonal i).2]
          · simp [eq]
        _ = _ := by simp [sum_add_distrib]
    exact ⟨v-∑ j, g j,by rw [Int.cast_sub,id,add_sub_cancel_right]⟩

/--
id: F5086
from: [I0280, I0702, F5063, F5085, E04989]
keywords: [rational representation, affine interpolation, integer dictionary, saturation]

It suffices to establish the representation in characteristic
zero. The two free coefficients are set by the first two samples.
-/
theorem lift (s : Samples B D p) (h : reads B (table ℚ D) f) : integral B D f := by
  obtain ⟨c,d,t,k⟩ := h
  have e0 : (f 0:ℚ)=c := by
    simpa [table,fun i => (s.anchors i).1] using k 0 s.zero
  have e1 : (f 1:ℚ)=c+d := by
    simpa [table,fun i => (s.anchors i).2] using k 1 s.one
  have ed : ((f 1-f 0:ℤ):ℚ)=d := by rw [Int.cast_sub,e0,e1]; ring
  have val (i : Fin n) : ∃ z : ℤ, (z:ℚ)=∑ j, t j*D j (p i) := by
    refine ⟨f (p i) - (f 0+(f 1-f 0)*p i),?_⟩
    rw [Int.cast_sub,Int.cast_add,Int.cast_mul,e0,ed,k _ (s.diagonal i).1]
    exact add_sub_cancel_left _ _
  choose a ha using eliminate s t val
  refine ⟨f 0,f 1-f 0,a,fun x hx => ?_⟩
  apply Int.cast_injective (α:=ℚ)
  rw [Int.cast_add,Int.cast_add,Int.cast_mul,Int.cast_sum,e0,ed,k x hx]
  simp only [Int.cast_mul,ha,table]

/--
id: F5087
from: [I0702, F5063, F5086, E04989]
keywords: [base change, arbitrary characteristic, read transfer, cancellation free]

The same coefficients specialize to every field, including
fields where a scalar used in the rational proof is zero.
-/
theorem transfer (K : Type) [Field K] (s : Samples B D p)
    (h : reads B (table ℚ D) f) : reads B (table K D) f := by
  obtain ⟨c,d,t,k⟩ := lift s h
  refine ⟨c,d,fun i => t i,fun x hx => ?_⟩
  rw [k x hx]
  simp [table]

end Akita.ProbeIntegral
