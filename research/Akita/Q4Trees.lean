import Akita.Q4Checks
import Akita.WeightedDevice
import Akita.ScalarLeaf

/-! I0785. Backward certificates for the three descents in gkr.rs.
The first curvature is relative to the retained endpoints. Later
coordinates carry a nonzero homogeneous scale. -/
namespace Akita.Q4Trees
open Q4Tape Q4Checks Finset Suffix TreeEndpoints WeightedDevice Polynomial
variable {F : Type} [Field F] {Ω : Type*} {n m : ℕ} {P R : Ω → Prop}

def First (F : Type) [Field F] (P R : Ω → Prop) :=
  ∃ x : Draw Ω F, ∀ w, ∃ l h z : F, ∃ p : F[X], p.natDegree≤2 ∧
    ∀ a, (P (x.put w a) → quad a l h z=p.eval a) ∧
      (l=p.eval 0 → h=p.eval 1 → R (x.put w a))

def Next (F : Type) [Field F] (P R : Ω → Prop) :=
  ∃ x : Draw Ω F, ∀ w, ∃ b s y u z : F, ∃ p : F[X], p.natDegree≤2 ∧ b≠0 ∧
    ∀ a, (P (x.put w a) → top y (b*s) b u z a=step y*b*p.eval a) ∧
      (s=(1-y)*p.eval 0+y*p.eval 1 → R (x.put w a))

def Layer (F : Type) [Field F] (n : ℕ) (P R : Ω → Prop) :=
  ∃ v : ℕ → Ω → Prop, v 0=R ∧ v n=P ∧
    ∀ i<n, if i=0 then First F (v (i+1)) (v i) else Next F (v (i+1)) (v i)

def Descent (F : Type) [Field F] (m n : ℕ) (P R : Ω → Prop) :=
  ∃ v : ℕ → Ω → Prop, v 0=R ∧ Test F 1 P (v n) ∧
    ∀ i<n, Layer F (m+i) (v (i+1)) (v i)

def Count (F : Type) [Field F] (n : ℕ) (P R : Ω → Prop) :=
  ∃ pair, Descent F 6 n P pair ∧ Projection F 5 pair R

def Fraction (F : Type) [Field F] (n : ℕ) (P R : Ω → Prop) :=
  2≤n ∧ ∃ v : ℕ → Ω → Prop, Test F 1 (v 0) R ∧ Test F 1 P (v (n-1)) ∧
    ∀ i<n-1, ∃ mid, Layer F (i+1) (v (i+1)) mid ∧
      Test F (if i=n-2 then 2 else 1) mid (v i)

def price (m n : ℕ) := 1+∑ i ∈ range n, (m+i)*2
def fee (n : ℕ) := 1+(∑ i ∈ range (n-1), ((i+1)*2 + if i=n-2 then 2 else 1))+1

variable [Fintype F] [DecidableEq F] [Fintype Ω]

/--
id: F5903
from: [I0785, F4369, F5892, E05535]
keywords: [inherited pair, first curvature, weighted descent, endpoint error]

If one endpoint is wrong, select its Boolean address in the
quadratic discrepancy theorem. No accuracy is required of the
interpolation at the unused low coordinate.
-/
theorem First.cost (t : First F P R) : Cost (Q F) 2 P R := by
  obtain ⟨x,g⟩ := t
  apply Q4Tape.scalar x
  intro w u hit
  obtain ⟨l,h,z,p,hp,e⟩ := g w
  by_cases a : l=p.eval 0
  · by_cases b : h=p.eval 1
    · have empty : u=∅ := eq_empty_of_forall_notMem
        fun i hi => (hit i hi).2 ((e i).2 a b)
      simp [empty]
    · exact falseFirst 1 l h z p hp (by simpa using b) u fun i hi => (e i).1 (hit i hi).1
  · exact falseFirst 0 l h z p hp (by simpa using a) u fun i hi => (e i).1 (hit i hi).1

/--
id: F5904
from: [I0785, F4365, F4368, F5892]
keywords: [weighted step, projective scale, finite tape, zero coordinate]

Later steps include the nondividing zero branch.
-/
theorem Next.cost (t : Next F P R) : Cost (Q F) 2 P R := by
  obtain ⟨x,g⟩ := t
  apply Q4Tape.scalar x
  intro w u hit
  obtain ⟨b,s,y,v,z,p,hp,hb,e⟩ := g w
  by_cases a : s=(1-y)*p.eval 0+y*p.eval 1
  · have empty : u=∅ := eq_empty_of_forall_notMem
      fun i hi => (hit i hi).2 ((e i).2 a)
    simp [empty]
  exact falseStep y b s v z hb p hp a u fun i hi => (e i).1 (hit i hi).1

/--
id: F5905
from: [I0785, F5897, F5903, F5904]
keywords: [weighted layer, unreduced endpoints, cost, depth]

There is no preliminary interpolation charge inside the layer.
-/
theorem Layer.cost (t : Layer F n P R) : Cost (Q F) (n*2) P R := by
  obtain ⟨v,rfl,rfl,g⟩ := t
  suffices ∀ i<n, Cost (Q F) 2 (v (i+1)) (v i) by
    simpa using Q4Tape.walk (fun _ => 2) v this
  intro i hi
  have w := g i hi
  split at w <;> exact w.cost

/--
id: F5906
from: [I0785, F5895, F5897, F5899, F5905]
keywords: [product walk, terminal line, root propagation, adaptive pairs]

Charge the final scalar line exactly once across the walk.
-/
theorem Descent.cost (t : Descent F m n P R) : Cost (Q F) (price m n) P R := by
  obtain ⟨v,rfl,last,g⟩ := t
  exact last.cost.chain (Q4Tape.walk (fun i => (m+i)*2) v (fun i hi => (g i hi).cost))

/--
id: F5907
from: [I0785, F4371, F5902, F5906]
keywords: [64 roots, split pair, five coordinates, count tree]

A selected wrong half of the 64 count roots needs only five high
coordinates. Its first weighted layer nevertheless has depth six.
-/
theorem Count.cost (t : Count F n P R) : Cost (Q F) (price 6 n+5) P R := by
  obtain ⟨_,a,b⟩ := t
  exact a.cost.chain b.cost

/--
id: F5908
from: [I0785, F5569, F5895, F5897, F5899, F5905]
keywords: [fraction tree, scalar leaf, cross term, retained pair]

The root tag and final line each cost one. Intermediate tags are
affine. The cross test before the last layer is quadratic.
-/
theorem Fraction.cost (t : Fraction F n P R) : Cost (Q F) (fee n) P R := by
  obtain ⟨_,v,root,last,h⟩ := t
  refine (last.cost.chain (Q4Tape.walk
    (fun i => (i+1)*2 + if i=n-2 then 2 else 1) v ?_)).chain root.cost
  intro i hi
  obtain ⟨_,a,b⟩ := h i hi
  exact a.cost.chain b.cost

/--
id: F5909
from: [I0785, O0418, F5906, F5907, F5908]
keywords: [Q4Head38, application trees, interactive union, depth schedule]

Individual field-unit costs for the shipped trees. This statement
does not assert simultaneous occurrence or independence of losses.
-/
theorem depths : price 1 29=871 ∧ price 6 16+5=438 ∧ price 6 20+5=626 ∧
    fee 28=786 ∧ fee 27=731 ∧ fee 25=627 := by decide

end Akita.Q4Trees
