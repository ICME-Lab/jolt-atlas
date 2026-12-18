import Akita.SquareCapacity

/-! I0710. Switch between actual score coefficients and reflected
endpoints. The scalar in the middle is shared by all rows. -/
namespace Akita.ScoreWeights
open Finset MvPolynomial ScoreCone
noncomputable section
variable {I F σ : Type*} [Field F]

abbrev Channel (I : Type*) := Option (I × Bool)
def slot (a b : I → MvPolynomial σ F) (m : MvPolynomial σ F) :
    Channel I → MvPolynomial σ F
  | none => m
  | some (i,false) => plus (a i) m
  | some (i,true) => minus (a i) (b i) m

def other : Channel I → Channel I
  | none => none
  | some (i,t) => some (i,!t)

variable [Fintype I]

def encode (u v : I → F) (c : F) : Channel I → F
  | none => (∑ i, (u i-2*v i))+c
  | some (i,false) => u i-v i
  | some (i,true) => -v i

def mix (a b : I → MvPolynomial σ F) (m : MvPolynomial σ F) (u v : I → F) (c : F) :=
  (∑ i, (C (u i)*a i+C (v i)*b i))+C c*m

def detects (a b : I → MvPolynomial σ F) (m : MvPolynomial σ F) :=
  ∀ u v c, mix a b m u v c=0 → MirrorTest.clear u v c

def free {T : Type*} [Fintype T] (z : T → MvPolynomial σ F) :=
  ∀ r : T → F, (∑ t, C (r t)*z t)=0 → ∀ t, r t=0

/--
id: F5236
from: [I0709, I0710, F5201, F5202, F5223, E05054]
keywords: [residual basis, common coefficient, reflected slots, exact polynomial]

The earlier triangular transform is a basis change for arbitrary weights.
-/
theorem basis (a b : I → MvPolynomial σ F) (m : MvPolynomial σ F) (u v : I → F) (c : F) :
    mix a b m u v c=∑ t, C (encode u v c t)*slot a b m t := by
  rw [Fintype.sum_option,Fintype.sum_prod_type]
  simp only [Fintype.sum_bool,slot,encode,mix,plus,minus,map_add,map_sum,map_sub,
    map_mul,map_ofNat]
  rw [add_mul,sum_mul]
  have eq (i : I) :
      C (u i)*a i+C (v i)*b i =
      (C (u i)-2*C (v i))*m+
      (C (-v i)*(-b i-a i-m)+(C (u i)-C (v i))*(a i-m)) := by
    rw [map_neg]
    ring
  simp_rw [eq]
  rw [sum_add_distrib]
  ring

/--
id: F5237
from: [I0709, I0710, F5202, F5236, E05054]
keywords: [inverse residual transform, central correction, arbitrary errors]

The change of coordinates reaches every assignment to the paired
channels and the centre.
-/
theorem onto (r : Channel I → F) : ∃ u v c, encode u v c=r := by
  let u (i : I) := r (some (i,false))-r (some (i,true))
  let v (i : I) := -r (some (i,true))
  refine ⟨u,v,r none-(∑ i, (u i-2*v i)),?_⟩
  funext t
  rcases t with _|⟨i,b⟩
  · simp [encode]
  · cases b <;> simp [encode,u,v]

/--
id: F5238
from: [I0709, I0710, F5202, F5236, F5237, E05054]
keywords: [polynomial separation, paired channel independence, triangular transform]

Detecting every fixed error vector is exactly linear independence of
the translated endpoint polynomials and their common centre.
-/
theorem criterion (a b : I → MvPolynomial σ F) (m : MvPolynomial σ F) :
    detects a b m ↔ free (slot a b m) := by
  constructor
  · intro h r eq t
    obtain ⟨u,v,c,rfl⟩ := onto r
    rw [← basis] at eq
    obtain ⟨z,rfl⟩ := h u v c eq
    rcases t with _|⟨i,k⟩
    · simp [encode,fun j => (z j).1,fun j => (z j).2]
    · cases k <;> simp [encode,(z i).1,(z i).2]
  · intro h u v c eq
    rw [basis] at eq
    have z := h _ eq
    exact (MirrorMix.reflect u v c).mp
      ⟨fun i => ⟨z (some (i,false)),z (some (i,true))⟩,z none⟩

/--
id: F5239
from: [I0710, F5235, F5238, E05053]
keywords: [projective separation, nonzero polynomial, distinct channels]

Independence implies nonzero entries and projective separation.
-/
theorem projective {T : Type*} [Fintype T] (z : T → MvPolynomial σ F) (h : free z) :
    (∀ i, z i≠0) ∧ SquareCapacity.separate z := by
  classical
  constructor
  · intro i e
    have eq := h (fun j => if j=i then 1 else 0) (by simp [e]) i
    simp at eq
  · intro i j t e
    by_contra ne
    have eq := h (fun k => (if k=i then 1 else 0)-(if k=j then t else 0))
      (by simp [map_sub,sub_mul,sum_sub_distrib,apply_ite C,e]) i
    simp [ne] at eq

end
end Akita.ScoreWeights
