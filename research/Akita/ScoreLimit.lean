import Akita.ScoreWeights

/-! I0710. An upper bound on the number of pairs for any number
of formal variables at fixed total degree. -/
namespace Akita.ScoreLimit
open MvPolynomial ScoreCone ScoreWeights SignedCount
noncomputable section
variable {I F σ : Type*} [Field F] [Fintype I]
variable (a b : I → MvPolynomial σ F) (m : MvPolynomial σ F)

def degree (d : ℕ) :=
  m.totalDegree≤d ∧ ∀ i, (a i).totalDegree≤d ∧ (b i).totalDegree≤d

def single (d : ℕ) :=
  detects a b m ∧ (∀ i, factors (a i) (b i) m) ∧ degree a b m d

/--
id: F5240
from: [I0710, F5223, F5238, E05063]
keywords: [product identity, reflected channels, common square, nonzero second weight]

A separating product gives the square relation even without an
explicit nonvanishing hypothesis for the second weight.
-/
theorem reflected (two : (2:F)≠0) (d : ℕ) (ok : single a b m d) (t : Channel I) :
    slot a b m t * slot a b m (other t)=m^2 := by
  classical
  have nz (i : I) : b i≠0 := by
    intro h
    have z := (ok.1 (fun _ => 0) (fun j => if j=i then 1 else 0) 0
      (by simp [mix,h])).1 i
    simp at z
  have ht : (2:MvPolynomial σ F)≠0 := by
    simpa only [map_ofNat] using (C_ne_zero.mpr two : (C (2:F) : MvPolynomial σ F)≠0)
  rcases t with _|⟨i,k⟩
  · simp [slot,other,pow_two]
  · have e := ScoreCone.square (a i) (b i) m ht (nz i) (ok.2.1 i)
    cases k
    · exact e
    · exact (mul_comm _ _).trans e

omit [Fintype I] in
/--
id: F5241
from: [I0710, F5236, F5238, E05054]
keywords: [degree invariant, linear transform, shared centre]

The degree bound holds in one basis exactly when it holds in the other.
-/
theorem slots (d : ℕ) : degree a b m d ↔ ∀ t, (slot a b m t).totalDegree≤d := by
  constructor
  · rintro ⟨hm,h⟩ (_|⟨i,k⟩)
    · exact hm
    · obtain ⟨ha,hb⟩ := h i
      cases k
      · exact (totalDegree_sub _ _).trans (max_le ha hm)
      · have e : (-b i).totalDegree≤d := by rwa [totalDegree_neg]
        exact (totalDegree_sub _ _).trans
          (max_le ((totalDegree_sub _ _).trans (max_le e ha)) hm)
  · intro h
    have hm : m.totalDegree≤d := h none
    refine ⟨hm,fun i => ?_⟩
    have ha : (a i).totalDegree≤d := by
      have z := (totalDegree_add _ _).trans (max_le (h (some (i,false))) hm)
      simpa [slot,plus] using z
    have z := (totalDegree_add _ _).trans (max_le
      ((totalDegree_add _ _).trans (max_le (h (some (i,true))) hm)) ha)
    exact ⟨ha,by simpa [slot,minus,totalDegree_neg] using z⟩

/--
id: F5242
from: [I0710, F5235, F5238, F5239, F5240, F5241, E05062]
keywords: [paired score capacity, total degree, central trinomial bound, unrestricted variables]

At most half of the noncentral balanced words can be used as rows.
There is no restriction on the number of variables or on the
polynomials used for the two linear factors.
-/
theorem capacity (two : (2:F)≠0) (d : ℕ) (ok : single a b m d) :
    2*Fintype.card I+1≤ways d 0 := by
  obtain ⟨nz,sep⟩ := projective _ ((criterion a b m).mp ok.1)
  have small := (slots a b m d).mp ok.2.2
  have bd := SquareCapacity.bound m (nz none) (slot a b m)
    (fun t => slot a b m (other t)) sep (reflected a b m two d ok) d 0
    (fun t => by simpa using small t) (fun t => by simpa using small (other t))
  change Fintype.card (Option (I × Bool))≤ways d 0 at bd
  rw [Fintype.card_option,Fintype.card_prod,Fintype.card_bool] at bd
  rwa [mul_comm]

/--
id: F5243
from: [I0706, I0710, F5228, F5229, F5242, E05060]
keywords: [minimum total degree, strict capacity threshold, paired scores]

At 4477 or more rows a single separating product needs degree
at least eleven over every field of characteristic different from two.
-/
theorem eleven (two : (2:F)≠0) (d : ℕ) (ok : single a b m d)
    (rows : 4477≤Fintype.card I) : 11≤d := by
  by_contra! e
  have bd := (capacity a b m two d ok).trans (mono 0 (show d≤10 by omega))
  change 2*Fintype.card I+1≤ways 10 0 at bd
  rw [levels.1] at bd
  omega

end
end Akita.ScoreLimit
