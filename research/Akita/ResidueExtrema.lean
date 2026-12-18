import Akita.CornerReads
import Mathlib.Algebra.Group.Pointwise.Set.Basic

/-! I0670. The key can be a product of residue groups. The signed
quantity is accumulated without reduction. -/
namespace Akita.ResidueExtrema
open scoped Pointwise
open Finset

variable {K X : Type*}

def represents (S T : Set (K × ℤ)) :=
  T ⊆ S ∧ ∀ k e, (k,e) ∈ S → ∃ l u, (k,l) ∈ T ∧ (k,u) ∈ T ∧ l ≤ e ∧ e ≤ u

def fiber (S : Set (K × ℤ)) (k : K) := {e | (k,e) ∈ S}
def ends (S : Set (K × ℤ)) :=
  {z ∈ S | z.2 = sInf (fiber S z.1) ∨ z.2 = sSup (fiber S z.1)}

/--
id: F4588
from: [I0670, F4551, F4578, E04747]
keywords: [attainable extrema, exact representation, modular error, finite support]

At most two actual values per key suffice for the representation.
No key or cost is invented, including for empty fibers.
-/
theorem compress (S : Set (K × ℤ)) (finite : S.Finite) : represents S (ends S) := by
  refine ⟨fun _ h => h.1,fun k e h => ?_⟩
  have nonempty : (fiber S k).Nonempty := ⟨e,h⟩
  have small : (fiber S k).Finite := (finite.image Prod.snd).subset
    (fun v hv => ⟨(k,v),hv,rfl⟩)
  exact ⟨_,_,⟨Int.csInf_mem nonempty small.bddBelow,Or.inl rfl⟩,
    ⟨Int.csSup_mem nonempty small.bddAbove,Or.inr rfl⟩,
    csInf_le small.bddBelow h,le_csSup small.bddAbove h⟩

variable {S T U V : Set (K × ℤ)}

/--
id: F4589
from: [I0670, F4588, E04747]
keywords: [compositional summary, attainable bounds, transitivity, repeated compression]

Compressing a summary preserves its original guarantee.
-/
theorem trans (h : represents S T) (g : represents T U) : represents S U := by
  refine ⟨g.1.trans h.1,fun k e he => ?_⟩
  obtain ⟨l,u,hl,hu,lw,up⟩ := h.2 k e he
  obtain ⟨a,_,ha,_,al,_⟩ := g.2 k l hl
  obtain ⟨_,b,_,hb,_,ub⟩ := g.2 k u hu
  exact ⟨a,b,ha,hb,al.trans lw,up.trans ub⟩

/--
id: F4590
from: [I0670, F4552, F4578, F4588, E04747]
keywords: [interval predicate, exact acceptance, convex cost fiber, extremal witness]

A predicate true between two accepted costs at each fixed key
passes the full set exactly when it passes the summary.
-/
theorem all (h : represents S T) (P : K → ℤ → Prop)
    (interval : ∀ k l e u, l ≤ e → e ≤ u → P k l → P k u → P k e) :
    (∀ k e, (k,e) ∈ S → P k e) ↔ ∀ k e, (k,e) ∈ T → P k e := by
  refine ⟨fun ok k e he => ok k e (h.1 he),fun ok k e he => ?_⟩
  obtain ⟨l,u,hl,hu,lw,up⟩ := h.2 k e he
  exact interval k l e u lw up (ok k l hl) (ok k u hu)

/--
id: F4591
from: [I0670, F4578, F4590, E04747]
keywords: [quantization certificate, local tolerance, signed error, residue extrema]

The test includes any fixed bias in n and E. It captures
disagreements as well as agreements of the actual rounded outputs.
-/
theorem verify {D : ℕ} [NeZero D] (H t : ℤ) (hh : 0 < H)
    (n E : X → ℤ) (A : Set (ZMod D × ℤ))
    (h : represents (Set.range (fun x => ((n x : ZMod D),E x))) A) :
    (∀ x, |(H*n x+E x)/(H*D)-n x/D| ≤ t) ↔
      ∀ k e, (k,e) ∈ A → -(t*(H*D)) ≤ H*k.val+e ∧ H*k.val+e < (t+1)*(H*D) := by
  have hd : (0:ℤ) < D := by exact_mod_cast NeZero.pos D
  let P := fun (k : ZMod D) (e : ℤ) =>
    -(t*(H*D)) ≤ H*k.val+e ∧ H*k.val+e < (t+1)*(H*D)
  have iv : ∀ k l e u, l ≤ e → e ≤ u → P k l → P k u → P k e := by
    unfold P
    intros
    omega
  rw [← all h P iv]
  simp only [CornerReads.discrepancy _ _ _ _ _ hh hd]
  constructor
  · rintro ok k e ⟨x,eq⟩
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
    simpa only [P,ZMod.val_intCast] using ok x
  · intro ok x
    simpa only [P,ZMod.val_intCast] using ok _ _ ⟨x,rfl⟩

/--
id: F4592
from: [I0670, F4588, E04747]
keywords: [Minkowski sum, min-plus convolution, independent choices, compositional bounds]

Either block can be reduced before adding. The two independent
choices must both be admissible together.
-/
theorem merge [Add K] (h : represents S T) (g : represents U V) :
    represents (S+U) (T+V) := by
  constructor
  · intro z hz
    obtain ⟨x,hx,y,hy,rfl⟩ := Set.mem_add.mp hz
    exact Set.add_mem_add (h.1 hx) (g.1 hy)
  · intro k e he
    obtain ⟨⟨a,x⟩,hx,⟨b,y⟩,hy,eq⟩ := Set.mem_add.mp he
    obtain ⟨l,u,hl,hu,lx,xu⟩ := h.2 _ _ hx
    obtain ⟨p,q,hp,hq,py,yq⟩ := g.2 _ _ hy
    change (a+b,x+y) = (k,e) at eq
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
    exact ⟨l+p,u+q,Set.add_mem_add hl hp,Set.add_mem_add hu hq,
      add_le_add lx py,add_le_add xu yq⟩

/--
id: F4593
from: [I0670, F4588, F4589, F4592, E04747]
keywords: [repeated squaring, block addition, residue distribution, fixed mass]

Reuse a compressed block for both inputs of a doubling step.
The choices inside the two copies remain independent.
-/
theorem block [AddMonoid K] (m n : ℕ) (h : represents (m • S) T)
    (g : represents (n • S) U) (ht : T.Finite) (hu : U.Finite) :
    represents ((m+n) • S) (ends (T+U)) := by
  rw [add_nsmul]
  exact trans (merge h g) (compress _ (ht.add hu))

/--
id: F4594
from: [I0670, F4580, F4593, E04747]
keywords: [integer composition, fixed mass, repeated sum, histograms]

A sum with replacement has exactly the same support as the
nonnegative integer rows of the specified mass.
-/
theorem histogram {I : Type*} [Fintype I] [AddCommMonoid K]
    (a : I → K) (n : ℕ) (z : K) :
    z ∈ n • Set.range a ↔ ∃ x : I → ℕ, ∑ i, x i = n ∧ ∑ i, x i • a i = z := by
  classical
  constructor
  · induction n generalizing z with
    | zero =>
      intro hz
      rw [zero_smul,Set.mem_zero] at hz
      exact ⟨fun _ => 0,by simp,by simp [hz]⟩
    | succ n ih =>
      intro hz
      rw [succ_nsmul] at hz
      obtain ⟨v,hv,_,⟨i,rfl⟩,rfl⟩ := Set.mem_add.mp hz
      obtain ⟨x,hx,rfl⟩ := ih _ hv
      refine ⟨fun j => x j + if j=i then 1 else 0,?_,?_⟩
      · simp [sum_add_distrib,hx]
      · simp [add_smul,sum_add_distrib,ite_smul]
  · rintro ⟨x,rfl,rfl⟩
    suffices ∀ s : Finset I, ∑ i ∈ s, x i • a i ∈ (∑ i ∈ s, x i) • Set.range a from
      this univ
    intro s
    induction s using Finset.induction_on with
    | empty => simp
    | @insert i s hi ih =>
      rw [sum_insert hi,sum_insert hi,add_nsmul]
      exact Set.add_mem_add (Set.nsmul_mem_nsmul ⟨i,rfl⟩) ih

end Akita.ResidueExtrema
