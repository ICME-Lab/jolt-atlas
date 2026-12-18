import Akita.SlantWord

/-! I0708. Fill both halves using a short overlapping stride. -/
namespace Akita.SlantCover
open JointWindow TernaryCell SlantWord
open SharedDivisor (low)

/--
id: F5188
from: [I0268, I0708, F1749, F5183, E05024]
keywords: [shorter coordinate, reflected spill, overlapping stride, joint coverage]

After taking the smaller coordinate's quotient, the residual on
the other side fits the eight-step overlapping interval.
-/
theorem half (e g : ℤ) (reg : region e g) (le : e≤g) :
    ∃ m j v w : ℤ, (0≤m ∧ m≤3620) ∧ (0≤j ∧ j≤8) ∧
      word v ∧ word w ∧ 36992*m+v=e ∧ 36992*(3620-m)+65280*j+w=g := by
  unfold region at reg
  let m := e/36992
  have bound : 0≤m ∧ m≤3620 := by unfold m; omega
  have short : low (65536+65280*8) (g-36992*(3620-m)) := by
    unfold low m
    omega
  obtain ⟨j,l,h,rem⟩ :=
    (IntervalStride.image 65536 8 65280 _ (by decide) (by decide)).mpr short
  refine ⟨m,j,e-36992*m,_,bound,⟨l,h⟩,?_,rem,by ring,by ring⟩
  unfold word low m
  omega

/--
id: F5189
from: [I0708, F5186, F5188, E05023, E05024]
keywords: [diagonal coverage, three word decoder, full strip, reflected address]

All pairs in the diagonal region, including both axes, are covered.
-/
theorem cover (e g : ℤ) (reg : region e g) :
    ∃ s v w : ℤ, word s ∧ word v ∧ word w ∧ first s v=e ∧ second s w=g := by
  rcases le_total e g with a|b
  · obtain ⟨m,j,v,w,hm,hj,hv,hw,bv,bw⟩ := half e g reg a
    obtain ⟨s,l,r⟩ := bases m (-j) hm (by omega)
    refine ⟨_,v,w,s,hv,hw,?_,?_⟩
    · unfold first
      rw [l]
      unfold left
      omega
    · unfold second
      rw [r]
      unfold right
      omega
  · obtain ⟨m,j,w,v,hm,hj,hw,hv,bw,bv⟩ := half g e (by unfold region at *; omega) b
    obtain ⟨s,l,r⟩ := bases (3620-m) j (by omega) (by omega)
    refine ⟨_,v,w,s,hv,hw,?_,?_⟩
    · unfold first
      rw [l]
      unfold left
      omega
    · unfold second
      rw [r]
      unfold right
      omega

end Akita.SlantCover
