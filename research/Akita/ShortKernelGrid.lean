import Akita.FrobeniusPivots

/-! I0385. A small digit alphabet in one split field component
of a negacyclic ring. The sampler need not fill the grid. -/
namespace Akita.ShortKernelGrid
open Finset Module FrobeniusPivots OrbitProjection
noncomputable section
variable {p m s : ℕ} {E R B : Type*} [Fact p.Prime]
  [Field E] [CharP E p] [CommRing R] [CharP R p]
local instance : Algebra (ZMod p) E := ZMod.algebra E p

abbrev Word (m : ℕ) (B : Type*) := Fin m → B × B

def Near (p : ℕ) (d : B → ℤ) :=
  ∀ x y : B × B, (d x.1-d y.1)^2+(d x.2-d y.2)^2 < (p:ℤ)

def pair (d : B → ℤ) (r : ZMod p) (a : B × B) :=
  (d a.1 : ZMod p)+r*(d a.2 : ZMod p)

/--
id: F2624
from: [I0385, F2068, F2069, E02742]
keywords: [split component, square root of minus one, small integer alphabet]

Each half-factor coordinate remembers both short digits. -/
theorem inject (d : B → ℤ) (inj : Function.Injective d) (near : Near p d)
    (r : ZMod p) (root : r^2= -1) : Function.Injective (pair d r) := by
  intro a b h
  have eq : ((d a.1-d b.1 : ℤ) : ZMod p)+r*((d a.2-d b.2 : ℤ) : ZMod p)=0 := by
    push_cast
    unfold pair at h
    linear_combination h
  obtain ⟨e,f⟩ := pair_zero root _ _ (near a b) eq
  exact Prod.ext (inj (sub_eq_zero.mp e)) (inj (sub_eq_zero.mp f))

def project (b : Basis (Fin m) (ZMod p) E) (r : ZMod p) (d : B → ℤ)
    (x : Word m B) := ∑ i, pair d r (x i) • b i

/--
id: F2625
from: [I0385, F2069, F2070, F2624, E02742]
keywords: [power basis, split projection, evaluation, negacyclic word]

At θ^m=r, projecting the two halves of a word is exactly
evaluation of the original coefficient polynomial. -/
theorem power (b : Basis (Fin m) (ZMod p) E) (r : ZMod p) (d : B → ℤ)
    (x : Word m B) (θ : E) (basis : ∀ i, b i=θ^i.val)
    (rel : θ^m=algebraMap (ZMod p) E r) :
    Polynomial.aeval θ (encode p (fun i => (d (x i).1,d (x i).2)))=project b r d x := by
  simp only [encode,side,map_add,map_mul,map_pow,map_sum,Polynomial.aeval_X,
    Polynomial.aeval_C,rel,mul_sum,← sum_add_distrib,project,pair]
  refine sum_congr rfl fun i _ => ?_
  rw [basis,Algebra.smul_def,map_add,map_mul,add_mul,mul_assoc]

/--
id: F2626
from: [I0385, F2624, F2625, E02742]
keywords: [power basis, projections, pair coordinates]

Reading any coordinate returns the two digits packed in it. -/
theorem coord (b : Basis (Fin m) (ZMod p) E) (r : ZMod p) (d : B → ℤ)
    (x : Word m B) (i : Fin m) :
    b.repr (project b r d x) i=pair d r (x i) := by
  simp [project,map_sum,Finsupp.finset_sum_apply,Finsupp.single_apply]

/--
id: F2627
from: [I0385, F2617, F2621, E02742]
keywords: [component error, ring projection, Frobenius powers, fixed lag]

A false lag test projects to a linearized equation through
any ring homomorphism to a field of the same characteristic. -/
theorem factor (π : R →+* E) (c : R) (u : Fin (s+1) → R)
    (eq : (∑ i, iterateFrobenius R p i.val c*u i)=0) :
    linear p (π ∘ u) (π c)=0 := by
  have h := congrArg π eq
  rw [map_zero,map_sum] at h
  simp only [map_mul,π.map_iterateFrobenius] at h
  exact h

variable [Fintype E]

/--
id: F2628
from: [I0385, F2623, F2624, F2626, F2627, E02740, E02742]
keywords: [kernel grid, pivot restriction, paired digits, short challenge]

On any subset of the grid, at most s original digit pairs
determine each challenge hiding a fixed error. -/
theorem restricted (d : B → ℤ) (inj : Function.Injective d) (near : Near p d)
    (r : ZMod p) (root : r^2= -1) (b : Basis (Fin m) (ZMod p) E)
    (u : Fin (s+1) → E) (i : Fin (s+1)) (bad : u i≠0)
    (ok : Finset (Word m B)) (h : ∀ x ∈ ok, linear p u (project b r d x)=0) :
    ∃ a : Finset (Fin m), a.card ≤ s ∧
      Function.Injective (fun x : ↥ok => fun j : ↥a => x.val j.val) := by
  obtain ⟨a,n,sep⟩ := separate b u i bad
  refine ⟨a,n,?_⟩
  intro x y eq
  have same : project b r d x.val=project b r d y.val := by
    apply sep _ _ (h _ x.property) (h _ y.property)
    intro j hj
    rw [coord,coord]
    exact congrArg (pair d r) (congrFun eq ⟨j,hj⟩)
  apply Subtype.ext
  funext j
  apply inject d inj near r root
  rw [← coord b,← coord b,same]

/--
id: F2629
from: [I0385, F2627, F2628, E02742]
keywords: [challenge alphabet, small digits, Frobenius bound, negacyclic split]

The numerator on the full grid is at most the alphabet
size to twice the largest Frobenius index. -/
theorem bound [Fintype B] [Nonempty B] (d : B → ℤ) (inj : Function.Injective d)
    (near : Near p d) (r : ZMod p) (root : r^2= -1) (b : Basis (Fin m) (ZMod p) E)
    (π : R →+* E) (c : Word m B → R) (component : ∀ x, π (c x)=project b r d x)
    (u : Fin (s+1) → R) (i : Fin (s+1)) (bad : π (u i)≠0)
    (ok : Finset (Word m B)) (h : ∀ x ∈ ok, (∑ j, iterateFrobenius R p j.val (c x)*u j)=0) :
    ok.card ≤ Fintype.card B ^ (2*s) := by
  classical
  have test (x) (hx : x ∈ ok) : linear p (π ∘ u) (project b r d x)=0 := by
    rw [← component]
    exact factor π _ _ (h _ hx)
  obtain ⟨a,n,short⟩ := restricted d inj near r root b _ i bad ok test
  have count := Fintype.card_le_of_injective _ short
  rw [Fintype.card_fun,Fintype.card_prod,Fintype.card_coe,Fintype.card_coe,← sq,← pow_mul] at count
  exact count.trans (Nat.pow_le_pow_right Fintype.card_pos (by omega))

/--
id: F2630
from: [I0385, F2629, E02737]
keywords: [independent signs, short challenge, channel groups, conditional error]

With 32 channel groups, words of 256 signs and all signs
independent, the numerator bound leaves 132 bits. -/
theorem signs : 2^(2*(2*(32-1))) * 2^132 = Fintype.card (Word 128 Bool) := by
  rw [Fintype.card_fun,Fintype.card_prod,Fintype.card_bool,Fintype.card_fin]
  decide +kernel

end
end Akita.ShortKernelGrid
