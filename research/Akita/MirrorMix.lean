import Akita.MirrorTest

/-! I0709. The triangular change of coordinates enabling a single product. -/
namespace Akita.MirrorMix
open Finset RowCheck MirrorSlots SignProducts
noncomputable section
variable {I F : Type*} [Fintype I] {n : ℕ} [Field F]

def combine (A B u v : F) := A*(A+B)*u-(A+B)^2*v
def test (a : I → Row n) (u v : I → F) (c : F) (r : Fin n → F) :=
  (∑ i, combine (eqWeight r (a i)) (eqWeight r (SignProducts.flip (a i))) (u i) (v i))
    +c*mass r

/--
id: F5201
from: [I0359, I0709, F2483, F5197, E05045, E05046]
keywords: [triangular change of basis, complementary product, common mixed term]

After the change of weights the cross term only shifts the common target.
-/
theorem transform (a : I → Row n) (u v : I → F) (c : F) (r : Fin n → F) :
    test a u v c r = MirrorTest.value a (fun i => u i-v i) (fun i => -v i)
      ((∑ i, (u i-2*v i))+c) r := by
  unfold test MirrorTest.value
  rw [add_mul,← add_assoc,add_left_inj,sum_mul,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  unfold combine
  rw [← SignProducts.uniform (a i) r]
  ring

/--
id: F5202
from: [I0709, F5199, F5201, E05045]
keywords: [zero equivalence, triangular residuals, aggregate guard]

There is no extra cross-sum claim to authenticate.
-/
theorem reflect (u v : I → F) (c : F) :
    MirrorTest.clear (fun i => u i-v i) (fun i => -v i)
      ((∑ i, (u i-2*v i))+c) ↔ MirrorTest.clear u v c := by
  have e (z : ∀ i, u i=0 ∧ v i=0) : (∑ i, (u i-2*v i))=0 := by
    simp [fun i => (z i).1,fun i => (z i).2]
  constructor
  · rintro ⟨w,h⟩
    have z (i : I) : u i=0 ∧ v i=0 := by
      have t := neg_eq_zero.mp (w i).2
      exact ⟨(sub_eq_zero.mp (w i).1).trans t,t⟩
    rw [e z,zero_add] at h
    exact ⟨z,h⟩
  · rintro ⟨z,rfl⟩
    exact ⟨fun i => by simp [(z i).1,(z i).2],by rw [e z,add_zero]⟩

/--
id: F5203
from: [I0359, I0709, F5191, F5200, F5201, F5202, E05045]
keywords: [paired score discrepancies, fixed errors, one pooled residual, uniform grid]

One polynomial test suffices for arbitrary fixed row residuals and
one fixed group residual, with no division by a sampled coefficient.
-/
theorem count [DecidableEq F] (two : (2:F)≠0) (hn : 0<n)
    (a : I → Row n) (ha : Function.Injective (addr a)) (u v : I → F) (c : F)
    (bad : ¬MirrorTest.clear u v c) (S : Finset F) :
    #{r ∈ Fintype.piFinset (fun _ : Fin n => S) | test a u v c r=0} / (#S^n : ℚ≥0) ≤
    ((2*n : ℕ) : ℚ≥0) / #S := by
  simp only [transform]
  exact MirrorTest.count two hn a ha _ _ _ (mt (reflect u v c).mp bad) S

/--
id: F5204
from: [I0359, I0709, F5203, E05045]
keywords: [zero residual, honest evaluation, arbitrary row set]

Exact inputs pass at every point, including Boolean coordinates.
-/
theorem complete (a : I → Row n) (u v : I → F) (c : F)
    (ok : MirrorTest.clear u v c) (r : Fin n → F) : test a u v c r=0 := by
  simp [test,combine,fun i => (ok.1 i).1,fun i => (ok.1 i).2,ok.2]

end
end Akita.MirrorMix
