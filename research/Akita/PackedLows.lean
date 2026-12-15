import Akita.SplitGaps

/-! I0336. One delayed column argument for all lane reads of a packed code.
Pay for separability only when the terminal really has that form. -/
namespace Akita.PackedLows
open Finset ColumnLookup Polynomial
noncomputable section
variable {F I : Type*} [Field F] {a V d p : ℕ}

/--
id: F2359
from: [I0336, F2298, E02573]
keywords: [low-bit packing, Cartesian alphabet, signed word, lane capacity]

The exact alphabet for unrestricted low tuples has a bijection
to a single interval, including lanes originally used as padding.
-/
theorem packing (a V : ℕ) : Nonempty ((Fin a → Fin V) ≃ Fin (V^a)) :=
  ⟨Fintype.equivOfCardEq (by simp)⟩

def bothLanes (x y : Fin a → F) (j : Fin (a+a)) : F :=
  Sum.elim x y (finSumFinEquiv.symm j)

def tag (F : Type*) [One F] [Zero F] (x : ℕ) : F := if x=0 then 1 else 0

def cost (A B : Fin a → F) (r : Fin a → ℕ) :=
  ∑ i, (A i*(r i:F)+B i*tag F (r i))

/--
id: F2360
from: [I0336, F2356, E02579]
keywords: [column projection, packed lanes, low residue, zero indicator]

Two columns per lane handle arbitrary lane coefficients.
-/
theorem arbitrary (A B : Fin a → F) (r : Fin a → ℕ) :
    cost A B r = ∑ i, bothLanes A B i*
      bothLanes (fun j => (r j:F)) (fun j => tag F (r j)) i := by
  rw [← Equiv.sum_comp (finSumFinEquiv (m:=a) (n:=a)), Fintype.sum_sum_type]
  simp only [cost,bothLanes,sum_add_distrib,Equiv.symm_apply_apply,Sum.elim_inl,Sum.elim_inr]

/--
id: F2361
from: [I0336, F2356, E02579]
keywords: [rank one, packed word, separated weights, code functions]

Two functions per packed word suffice when the coefficient
families each separate across the lane axis.
-/
theorem separated (A B : Fin a → F) (u v : F) (r : Fin a → ℕ) :
    cost (fun i => u*A i) (fun i => v*B i) r =
    u*(∑ i, A i*(r i:F)) + v*(∑ i, B i*tag F (r i)) := by
  simp only [cost,sum_add_distrib,mul_sum,mul_assoc]

/--
id: F2362
from: [I0336, F2356, E02579]
keywords: [binary low, indicator, affine column, rank]

For binary residues only one function per lane remains.
-/
theorem binary (A B : Fin a → F) (r : Fin a → ℕ) (bits : ∀ i, r i<2) :
    cost A B r = (∑ i, B i)+∑ i, (A i-B i)*(r i:F) := by
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  have h := bits i
  rcases (show r i=0 ∨ r i=1 by omega) with h | h <;> simp [h,tag]

/--
id: F2363
from: [I0336, F2360, F2362, E02579]
keywords: [three symbols, independent columns, additive lower bound, low alphabet]

At three or more symbols the 2a functions are linearly independent
even modulo constants. This constrains a fixed basis for all weights.
-/
theorem independent (A B : Fin a → F) (C : F) (size : 3 ≤ V)
    (constant : ∀ r : Fin a → ℕ, (∀ i, r i<V) → cost A B r=C) :
    ∀ i, A i=0 ∧ B i=0 := by
  intro i
  let v (x : ℕ) (j : Fin a) := if j=i then x else 1
  have cmp (x : ℕ) (h : x<3) : A i*(x:F)+B i*tag F x=A i := by
    have a1 := constant (v x) (by intro j; unfold v; split <;> omega)
    have a2 := constant (fun _ => 1) (by intro _; change 1<V; omega)
    have eq := a1.trans a2.symm
    unfold cost at eq
    rw [← add_sum_erase _ _ (mem_univ i),← add_sum_erase _ (fun j =>
      A j*((1:ℕ):F)+B j*tag F 1) (mem_univ i)] at eq
    have same : ∑ j ∈ univ.erase i, (A j*(v x j:F)+B j*tag F (v x j)) =
        ∑ j ∈ univ.erase i, (A j*((1:ℕ):F)+B j*tag F 1) := by
      apply sum_congr rfl
      intro j hj
      simp [v,(mem_erase.mp hj).1]
    rw [same] at eq
    simpa [v,tag] using add_right_cancel eq
  have at2 := cmp 2 (by decide)
  have at0 := cmp 0 (by decide)
  norm_num [tag] at at2 at0
  have z : A i=0 := by linear_combination at2
  exact ⟨z,at0.trans z⟩

variable [DecidableEq F]

/--
id: F2364
from: [I0336, F1812, F2360, F2361, E02579]
keywords: [late code histogram, two poles, packed terminal, fixed decoding]

Any exact factorization into d columns can discharge all end
coefficients. Both invalid words and a wrong combined read pay
the same fixed-prefix error.
-/
theorem risk [CharP F p] [Fintype F] (s : Finset I) (k : I → F)
    (A B : I → Fin a → F) (r : F → Fin a → ℕ) (D : Finset F) (small : s.card < p)
    (w : I → Fin d → F) (f : F → Fin d → F)
    (factor : ∀ i ∈ s, k i ∈ D →
      cost (A i) (B i) (r (k i)) = ∑ j, w i j * f (k i) j)
    (m : F[X]) (size : m.natDegree ≤ 2*d-1)
    (bad : (∃ i ∈ s, k i ∉ D) ∨ m.coeff d ≠ ∑ i ∈ s, cost (A i) (B i) (r (k i)))
    (c : F → F → F) (z : Finset (F × F × F))
    (table : ∀ y ∈ z, m.eval y.1 = ∑ x ∈ D, c y.1 x * readAt f y.1 x)
    (ok : ∀ y ∈ z, passes s k (weights w y.1) D (c y.1) y.2.1 ∧
                     passes s k (weights w y.1) D (c y.1) y.2.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F)
      (max d (2*d-1)*Suffix.Q F+(s.card+D.card-1)*(s.card+D.card-1)) z := by
  refine ColumnLookup.risk s k w f D small m size ?_ c z table ok
  by_contra! h
  have total := sum_congr (s₁:=s) rfl fun i hi => factor i hi (h.1 i hi)
  exact bad.elim (fun ⟨i,hi,miss⟩ => miss (h.1 i hi)) (fun wrong => wrong (h.2.trans total.symm))

end
end Akita.PackedLows
