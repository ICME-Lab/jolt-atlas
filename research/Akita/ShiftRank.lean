import Akita.DigitAxis
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.LinearAlgebra.Dimension.RankNullity

/-! I0307. The dimension cost of sharing an input shift across
multiple output channels, including a possible eigenvalue defect. -/
namespace Akita.ShiftRank
open Module
noncomputable section
variable {F V Y K : Type*} [Field F] [AddCommGroup V] [Module F V]
  [AddCommGroup Y] [Module F Y]

def reads (S : End F V) (L : V →ₗ[F] Y) (b : F) (n : ℕ) (A : Submodule F V) :=
  ∀ x ∈ A, ∀ i : ℕ, i ≤ n → L ((S^i) x) = b^i • L x

abbrev seen (L : V →ₗ[F] Y) (A : Submodule F V) :=
  LinearMap.range (L.comp A.subtype)

/--
id: F2161
from: [I0307, I0306, F2154, F2155, E02462]
keywords: [registered columns, weight span, shifted reads, linear extension]

Correctness on the actual encodings already implies correctness on
their linear span, whether or not the encoder is linear.
-/
theorem columns {I : Type*} (S : End F V) (L : V →ₗ[F] Y) (b : F) (n : ℕ)
    (v : I → V) (ok : ∀ j (i : ℕ), i ≤ n → L ((S^i) (v j)) = b^i • L (v j)) :
    reads S L b n (Submodule.span F (Set.range v)) := by
  intro x hx i hi
  let f := (L.comp (S^i)) - b^i • L
  have sub : Submodule.span F (Set.range v) ≤ LinearMap.ker f := by
    apply Submodule.span_le.mpr
    rintro _ ⟨j,rfl⟩
    exact LinearMap.mem_ker.mpr (sub_eq_zero.mpr (ok j i hi))
  exact sub_eq_zero.mp (LinearMap.mem_ker.mp (sub hx))

/--
id: F2162
from: [I0307, E02459, E02461, E02462]
keywords: [shift register, subspace growth, eigenvalue defect, rank-nullity]

The translated columns decode to zero. Their image plus the
observable dimensions must fit in the enlarged space.
-/
theorem growth [FiniteDimensional F V] (P : End F V) (L : V →ₗ[F] Y) (A B : Submodule F V)
    (step : ∀ x ∈ A, P x ∈ B) (hide : ∀ x ∈ A, L (P x) = 0) :
    finrank F A + finrank F (seen L B) ≤ finrank F B + finrank F (LinearMap.ker P) := by
  let f := (P.comp A.subtype).codRestrict B (fun x => step x x.property)
  let g := L.comp B.subtype
  have sub : LinearMap.range f ≤ LinearMap.ker g := by
    rintro _ ⟨x,rfl⟩
    exact LinearMap.mem_ker.mpr (hide x x.property)
  let k := (A.subtype.comp (LinearMap.ker f).subtype).codRestrict
    (LinearMap.ker P) (fun x => LinearMap.mem_ker.mpr
      (congrArg (fun t : B => (t:V)) (LinearMap.mem_ker.mp x.property)))
  have inj : Function.Injective k := by
    intro x y h
    exact Subtype.ext (Subtype.ext (congrArg (fun t : LinearMap.ker P => (t:V)) h))
  have h1 := LinearMap.finrank_le_finrank_of_injective inj
  have h2 := Submodule.finrank_mono sub
  have h3 := f.finrank_range_add_finrank_ker
  have h4 := g.finrank_range_add_finrank_ker
  change finrank F A + finrank F (LinearMap.range g) ≤ _
  omega

/--
id: F2163
from: [I0307, F2162, E02461, E02462]
keywords: [shared input, dimension lower bound, Krylov space, digit shifts, eigenvalue]

Each additional power of the same shift exacts the observable
rank, up to the dimension of the radix eigenspace.
-/
theorem ladder [FiniteDimensional F V] (S : End F V) (L : V →ₗ[F] Y) (b : F) (n : ℕ) (A : Submodule F V)
    (ok : reads S L b n A) :
    finrank F A + n*finrank F (seen L A) ≤
      finrank F V + n*finrank F (LinearMap.ker (S - b • (1 : End F V))) := by
  induction n generalizing A with
  | zero => simpa using A.finrank_le
  | succ n ih =>
    let B := A ⊔ A.map S
    have inc : A ≤ B := le_sup_left
    have next : reads S L b n B := by
      intro v hv i hi
      obtain ⟨x,hx,z,hz,rfl⟩ := Submodule.mem_sup.mp hv
      obtain ⟨y,hy,rfl⟩ := Submodule.mem_map.mp hz
      have once : L (S y) = b • L y := by simpa using ok y hy 1 (by omega)
      have plus : L ((S^i) (S y)) = b^(i+1) • L y := by
        rw [← End.mul_apply, ← pow_succ]
        exact ok y hy (i+1) (by omega)
      rw [map_add, map_add, ok x hx i (by omega), plus, map_add, once,
        smul_add, smul_smul, pow_succ]
    have step : ∀ x ∈ A, (S - b • (1 : End F V)) x ∈ B := by
      intro x hx
      exact B.sub_mem (show S x ∈ B from
        (show A.map S ≤ B from le_sup_right) (Submodule.mem_map.mpr ⟨x,hx,rfl⟩))
        (B.smul_mem b (inc hx))
    have hide : ∀ x ∈ A, L ((S - b • (1 : End F V)) x) = 0 := by
      intro x hx
      change L (S x - b • x) = 0
      rw [map_sub,map_smul,sub_eq_zero]
      simpa using ok x hx 1 (by omega)
    have more : seen L A ≤ seen L B := by
      rintro _ ⟨x,rfl⟩
      exact ⟨⟨x,inc x.property⟩,rfl⟩
    have one := growth _ L A B step hide
    have larger := Submodule.finrank_mono more
    have weight := Nat.mul_le_mul_left n larger
    have rest := ih B next
    rw [Nat.succ_mul,Nat.succ_mul]
    omega

/--
id: F2164
from: [I0307, F2152, E02461]
keywords: [negacyclic shift, invertible difference, radix, eigenvector]

If the radix does not satisfy the wrap relation, no nonzero state
is a radix eigenvector. The ambient algebra need not be a field.
-/
theorem eigen (S : End F V) (b : F) (r : ℕ)
    (wrap : ∀ x, (S^r) x = -x) (ne : b^r+1 ≠ 0) :
    LinearMap.ker (S - b • (1 : End F V)) = ⊥ := by
  apply LinearMap.ker_eq_bot'.mpr
  intro x hx
  have e : S x = b • x := sub_eq_zero.mp hx
  have step (i : ℕ) : (S^i) x = b^i • x := by
    induction i with
    | zero => simp
    | succ i ih =>
      rw [pow_succ, End.mul_apply, e, map_smul, ih, smul_smul, pow_succ']
  have zero : (b^r+1) • x = 0 := by
    rw [add_smul, ← step, wrap, one_smul, neg_add_cancel]
  exact (smul_eq_zero.mp zero).resolve_left ne

/--
id: F2165
from: [I0307, F2161, F2163, F2164, E02459, E02462]
keywords: [multiple outputs, optimal digit convolution, negacyclic shift, matrix rank]

Read the zeroth and next n powers on every actual registered
column. The lower bound uses the observed spans of two linear spaces.
-/
theorem packed [FiniteDimensional F V] {I : Type*} (S : End F V) (L : V →ₗ[F] Y) (b : F) (r n : ℕ)
    (wrap : ∀ x, (S^r) x = -x) (ne : b^r+1 ≠ 0) (v : I → V)
    (ok : ∀ j (i : ℕ), i ≤ n → L ((S^i) (v j)) = b^i • L (v j)) :
    let A := Submodule.span F (Set.range v)
    finrank F A + n*finrank F (seen L A) ≤ finrank F V := by
  have h := ladder S L b n _ (columns S L b n v ok)
  rw [eigen S b r wrap ne] at h
  simpa using h

/--
id: F2166
from: [I0307, F2165, E02454]
keywords: [capacity, row depth, physical ring dimension, packed product]

Full column ranks leave no spare dimension in the unpadded
interval construction, even with a simultaneous decoder.
-/
theorem required (d e s a t D : ℕ) (weights : s*d ≤ a)
    (outputs : s ≤ t) (rank : a+e*t ≤ D) : s*(d+e) ≤ D := by
  have h := Nat.mul_le_mul_left e outputs
  rw [mul_add, mul_comm s e]
  omega

/--
id: F2167
from: [I0307, F2163, F2164]
keywords: [eigenvalue obstruction, identity shift, missing hypothesis]

With the identity shift and radix one, every degree can be
read from a single dimension. The correction can be necessary.
-/
theorem exceptional (n : ℕ) :
    reads (1 : End ℚ ℚ) LinearMap.id 1 n ⊤ ∧
      finrank ℚ (LinearMap.ker ((1 : End ℚ ℚ) - (1:ℚ) • 1)) = 1 := by
  have eq : (1 : End ℚ ℚ) - (1:ℚ) • 1 = 0 := by rw [one_smul, sub_self]
  rw [eq, LinearMap.ker_zero, finrank_top, finrank_self]
  simp [reads]

/--
id: F2168
from: [I0307, I0306, E02458]
keywords: [nondegenerate pairing, rank-one restriction, annihilator, encoding dimension]

For arbitrary single-output encoders, rank one on two subspaces
leaves at most one dimension above the ambient dimension in total.
-/
theorem pairing [FiniteDimensional F V] (p : V →ₗ[F] Dual F V) (nd : Function.Injective p)
    (A B : Submodule F V) (l r : Dual F V)
    (factor : ∀ x ∈ A, ∀ y ∈ B, p x y = l x * r y) :
    finrank F A + finrank F B ≤ finrank F V + 1 := by
  let f := l.comp A.subtype
  let g := p.comp (A.subtype.comp (LinearMap.ker f).subtype)
  have sub : LinearMap.range g ≤ B.dualAnnihilator := by
    rintro _ ⟨x,rfl⟩
    apply (Submodule.mem_dualAnnihilator _).mpr
    intro y hy
    change p x.val.val y = 0
    have h : l x.val.val = 0 := LinearMap.mem_ker.mp x.property
    rw [factor _ x.val.property _ hy, h, zero_mul]
  have inj : Function.Injective g := nd.comp (Subtype.val_injective.comp Subtype.val_injective)
  have x1 := LinearMap.finrank_le_finrank_of_injective
    (f := g.rangeRestrict) (fun _ _ e => inj (congrArg Subtype.val e))
  have x2 := Submodule.finrank_mono sub
  have x3 := Subspace.finrank_add_finrank_dualAnnihilator_eq B
  have x4 := f.finrank_range_add_finrank_ker
  have x5 := (LinearMap.range f).finrank_le
  rw [finrank_self] at x5
  omega

/--
id: F2169
from: [I0307, F2168, E02458]
keywords: [field extension, scalar decoder, multiplication pairing, nondegenerate bilinear map]

For multiplication in a field extension any nonzero scalar
decoder gives the required nondegenerate pairing.
-/
theorem product [Field K] [Algebra F K] [FiniteDimensional F K]
    (h : Dual F K) (nz : ∃ w, h w ≠ 0) (A B : Submodule F K) (l r : Dual F K)
    (factor : ∀ x ∈ A, ∀ y ∈ B, h (x*y) = l x * r y) :
    finrank F A + finrank F B ≤ finrank F K + 1 := by
  let p := (LinearMap.mul F K).compr₂ h
  refine pairing p ?_ A B l r factor
  apply LinearMap.ker_eq_bot.mp
  apply LinearMap.ker_eq_bot'.mpr
  intro x hx
  by_contra bad
  obtain ⟨w,hw⟩ := nz
  have val : h (x*(x⁻¹*w)) = 0 := congrArg (fun f : Dual F K => f (x⁻¹*w)) hx
  rw [← mul_assoc, mul_inv_cancel₀ bad, one_mul] at val
  exact hw val

end
end Akita.ShiftRank
