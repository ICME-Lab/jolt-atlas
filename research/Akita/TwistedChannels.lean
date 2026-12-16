import Akita.PanelRead

/-! I0383. Twisted channel blocks. All automorphism exponents
in the terminal read are nonnegative. -/
namespace Akita.TwistedChannels
open Fold Finset
noncomputable section
variable {I J R V : Type*} [Fintype I] [Fintype J] [CommRing R]
  [AddCommGroup V] [Module R V] {D : ℕ}
  (σ : ℕ → R →+* R)

abbrev Block (D : ℕ) := Fin (D+1)
def index (i k : Block D) : Fin (2*D+1) :=
  ⟨D-i.val+k.val,by omega⟩

def twist (n : ℕ) (y : J → R) := fun j => σ n (y j)

def fold (c : R) (w : Block D → J → R) :=
  response (fun k : Block D => σ k.val c) (fun k => twist σ k.val (w k))

def read (x : Block D → J → R) (z : J → R) :=
  ∑ i : Block D, ∑ j, σ (D-i.val) (z j)*σ D (x i j)

def lag (w x : Block D → J → R) (l : Fin (2*D+1)) :=
  ∑ i, ∑ k, if l=index i k then ∑ j, σ l.val (w k j)*σ D (x i j) else 0

def middle (D : ℕ) : Fin (2*D+1) := ⟨D,by omega⟩

/--
id: F2616
from: [I0383, F2105, E02735, E02737]
keywords: [Frobenius, diagonal, lag, cross-correlation, channel blocks]

Exactly the original channel pairs contribute to the middle lag. -/
theorem diagonal (w x : Block D → J → R) :
    lag σ w x (middle D) = σ D (∑ i, ∑ j, w i j*x i j) := by
  have eq (i k : Block D) : middle D=index i k ↔ i=k := by
    rw [Fin.ext_iff,Fin.ext_iff]
    change D=D-i.val+k.val ↔ _
    omega
  simp only [lag,eq,map_sum,map_mul]
  simp [middle]

/--
id: F2617
from: [I0383, F2192, F2604, F2616, E02735, E02737]
keywords: [twisted folding, Frobenius, lag coefficients, linearized polynomial]

A single twisted short response suffices for a reading with
2D+1 coefficients on D+1 channel blocks. -/
theorem expand (law : ∀ m n y, σ m (σ n y)=σ (m+n) y)
    (w x : Block D → J → R) (c : R) :
    read σ x (fold σ c w) =
      ∑ l : Fin (2*D+1), σ l.val c * lag σ w x l := by
  unfold read fold response lag
  simp only [sum_apply,Pi.smul_apply,smul_eq_mul,twist,map_sum,map_mul,law,
    sum_mul,mul_sum,mul_ite,mul_zero]
  rw [sum_comm (f:=fun l : Fin (2*D+1) => fun i : Block D =>
    ∑ k, if l=index i k then ∑ j, σ l.val c * (σ l.val (w k j)*σ D (x i j)) else 0)]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm,sum_comm (s:=univ) (t:=univ) (f:=fun l : Fin (2*D+1) =>
    fun k : Block D => if l=index i k then ∑ j, σ l.val c * (σ l.val (w k j)*σ D (x i j)) else 0)]
  refine sum_congr rfl fun k _ => ?_
  rw [sum_ite_eq']
  simp [index,mul_assoc]

/--
id: F2618
from: [I0383, F2616, F2617, E02736]
keywords: [base-field mask, twisted product, convolution, channel projection]

For a scalar query fixed by all the automorphisms, compute
each ordinary correlation before permuting its coefficients. -/
theorem correlation (w x : Block D → J → R)
    (fixed : ∀ n i j, σ n (x i j)=x i j) (l : Fin (2*D+1)) :
    lag σ w x l = σ l.val (∑ i, ∑ k, if l=index i k then
      ∑ j, w k j*x i j else 0) := by
  simp [lag,map_sum,apply_ite,fixed]

omit [Fintype J] in
/--
id: F2619
from: [I0383, F0005, F2105, F2617, E02737]
keywords: [registered image, short response, row contraction, twisted order]

Use images of already twisted blocks for the common inner map.
No compatibility between that map and an automorphism is assumed. -/
theorem image (H : (J → R) →ₗ[R] V) (w : I → Block D → J → R)
    (a : I → R) (c : R) :
    H (fold σ c (response a w)) =
      ∑ k : Block D, ∑ i, σ k.val (c*a i) • H (twist σ k.val (w i k)) := by
  have t (k : Block D) : twist σ k.val (response a w k) =
      ∑ i, σ k.val (a i) • twist σ k.val (w i k) := by
    funext j
    simp [twist,response,sum_apply,map_sum]
  unfold fold
  simp only [response] at t ⊢
  simp only [t,smul_sum,map_sum,map_smul,map_mul,smul_smul]

end
end Akita.TwistedChannels
