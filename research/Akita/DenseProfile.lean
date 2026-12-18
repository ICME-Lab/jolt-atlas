import Akita.Palette

/-! I0712. Check forced changes on a row of repeated integer cells. -/
namespace Akita.DenseProfile
open RatioDirection RatioBracket KeepPrice Finset CeilingEnergy
open RadiusCrossing (rn)
variable {J : Type} [Fintype J]

def changes {I : Type} [Fintype I] (h k : I → ℤ) : ℕ :=
  ∑ i, if k i=h i then 0 else 1

def hard (a : ℤ) (b : ℕ) :=
  ∃ x h k : Row, (∀ i, |x i|≤2^62) ∧ test x h k 8192 a (a+1) ∧
    changes h k=b ∧ (∀ z, 0<score x z 8192 a → z=k)

def sumScore (w : J → ℕ) (x h : J → ℤ) (a : ℤ) :=
  (∑ j, w j • value (x j) a (h j))-a*8192^2

abbrev valid (w : J → ℕ) (x h k : J → ℤ) (a : ℤ) (b : ℕ) :=
  (∑ j, w j)=1024 ∧ 0<a ∧
  (∀ j, |x j|≤2^62 ∧ rn (x j) (a+1)=h j ∧
    |2*(x j-a*k j)|+sumScore w x k a≤a) ∧
  sumScore w x h (a+1)≤0 ∧ 0<sumScore w x k a ∧
  (∑ j, w j • (if k j=h j then 0 else (1:ℕ)))=b

/--
id: F5291
from: [I0712, F4786, F5284, F5289, E05087]
keywords: [replicated score, palette expansion, integer sum]

One histogram can be reused at every trial and every assignment
of a direction to its types.
-/
theorem replicate (w : J → ℕ) (t : Fin 1024 → J) (eq : Palette.expands w t)
    (x h : J → ℤ) (a : ℤ) : score (x ∘ t) (h ∘ t) 8192 a=sumScore w x h a := by
  rw [ForcedBudget.total,sumScore]
  exact congrArg (fun s => s-a*8192^2) (eq ℤ (fun j => value (x j) a (h j)))

/--
id: F5292
from: [I0712, F5279, F5289, F5291, E05087]
keywords: [unique predecessor, multiplicity check, forced change count, signed source]

The finite checks yield a full row with a unique positive
predecessor at the prescribed number of changes.
-/
theorem expand (w : J → ℕ) (x h k : J → ℤ) (a : ℤ) (b : ℕ)
    (ok : valid w x h k a b) : hard a b := by
  obtain ⟨size,ha,cells,up,lo,count⟩ := ok
  obtain ⟨t,eq⟩ := Palette.realize (Fin 1024) w (by simpa using size)
  have yes : 0<score (x ∘ t) (k ∘ t) 8192 a :=
    lo.trans_eq (replicate w t eq x k a).symm
  refine ⟨x ∘ t,h ∘ t,k ∘ t,fun i => (cells (t i)).1,⟨?_,?_,yes⟩,?_,?_⟩
  · funext i
    simpa [code] using (cells (t i)).2.1
  · exact (replicate w t eq x h (a+1)).trans_le up
  · exact (eq ℕ (fun j => if k j=h j then 0 else 1)).trans count
  · apply KeepPrice.unique _ _ _ _ ha yes
    intro i
    rw [replicate w t eq]
    exact (cells (t i)).2.2

/--
id: F5293
from: [I0712, F5278, F5292, E05079]
keywords: [Hamming distance, all changes, unique predecessor]

A unique positive predecessor at distance 1024 forces every entry
of every positive predecessor to change.
-/
theorem full (a : ℤ) (hardest : hard a 1024) :
    ∃ x h k : Row, (∀ i, |x i|≤2^62) ∧ test x h k 8192 a (a+1) ∧ forced x h 8192 a := by
  obtain ⟨x,h,k,cap,t,b,u⟩ := hardest
  refine ⟨x,h,k,cap,t,?_⟩
  intro z yes i same
  rw [u z yes] at same
  have lt : changes h k < ∑ _ : Fin 1024, (1:ℕ) :=
    sum_lt_sum (fun j _ => by split <;> omega) ⟨i,mem_univ i,by simp [same]⟩
  simp [b] at lt

end Akita.DenseProfile
