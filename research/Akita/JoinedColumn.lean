import Akita.MatrixTerminal
import Akita.PublicFractions

/-! I0641. Transfer the entire rational probe to the existing occurrence trees.
The projection assumes the label, probe, both endpoints and the omitted sum
are fixed before the tags. No conclusion here replaces the opening assumptions. -/
namespace Akita.JoinedColumn
open Finset DeferredUpdates
noncomputable section
variable {F I J H : Type} [Field F]

/--
id: F4391
from: [I0641, F3853, F4379, E04606]
keywords: [deferred occurrence, histogram, label total, equality weight]

Starting the quadratic transcript at the label total omits precisely the
all-ones weight times the original mixture times the occurrence sum.
-/
theorem owed (s : List (F × F × F)) (v η k : F) :
    let x := s.map Prod.fst
    s.foldl (fun w e => nextClaim w e.2.1 e.2.2 e.1) (v+η*k) =
    s.foldl (fun w e => nextClaim w e.2.1 e.2.2 e.1) v +
      η*(QuotientReads.weight x (2^x.length-1)*k) := by
  dsimp only
  rw [MatrixTerminal.corner,carry]
  ring

/--
id: F4392
from: [I0641, F4295, E04606]
keywords: [rational column, weighted lookup, mixture, common denominator]

Use the original factors with scaled weights and the table with fresh
tags times the histogram equality weights. Both use the same two poles.
-/
theorem sites (s : Finset H) (u w : H → F) (blocks : Finset I) (live : I → Finset J)
    (x : I → J → F) (t : I → F) (r : J → F) (θ a b c : F) :
    θ*(∑ j ∈ s, ((c-u j)*w j)/((a-u j)*(b-u j))) +
      (∑ i ∈ blocks, t i * ∑ j ∈ live i,
        r j * ((c-x i j)/((a-x i j)*(b-x i j)))) =
    (∑ j ∈ s, ((c-u j)*(θ*w j))/((a-u j)*(b-u j))) +
      (∑ i ∈ blocks, ∑ j ∈ live i,
        ((c-x i j)*(t i*r j))/((a-x i j)*(b-x i j))) := by
  rw [PublicFractions.regroup, mul_sum]
  congr 1
  exact sum_congr rfl fun _ _ => by ring

/--
id: F4393
from: [I0641, F4294, E04606]
keywords: [affine test, endpoint error, independent coordinate, histogram terminal]

The whole error vector consists of one constant term and the differences
between the claimed and actual columns. No inverse of a random value occurs.
-/
theorem residual [Fintype I] (b l r t : I → F) (p g θ η k : F) :
    p-g+(∑ i, t i*(b i-l i)) - η*(θ*k+∑ i, t i*r i) =
    p-(g+η*(θ*k)) + ∑ i, t i*(b i-(l i+η*r i)) := by
  have h : (∑ i, (t i*(b i-l i)-η*(t i*r i))) =
      ∑ i, t i*(b i-(l i+η*r i)) := sum_congr rfl fun _ _ => by ring
  rw [sum_sub_distrib, ← mul_sum] at h
  rw [← h]
  ring

/--
id: F4394
from: [I0641, F4393, F0945]
keywords: [conditional soundness, affine projection, independent tags, false endpoint]

For fixed data and a true root, a false endpoint or false column passes
on at most one field fraction of all independent tag vectors. This does
not charge a subsequent false root as passing this event.
-/
theorem project [Fintype F] [Fintype I] [DecidableEq I]
    (b l r : I → F) (p g θ η k : F)
    (wrong : p ≠ g+η*(θ*k) ∨ ∃ i, b i ≠ l i+η*r i)
    (s : Finset (I → F))
    (pass : ∀ t ∈ s, p-g+(∑ i, t i*(b i-l i)) = η*(θ*k+∑ i, t i*r i)) :
    Suffix.bound (Suffix.Q F) 1 s := by
  have form : ∀ t ∈ s, p-(g+η*(θ*k)) + ∑ i, t i*(b i-(l i+η*r i)) = 0 := by
    intro t ht
    rw [← residual,pass t ht,sub_self]
  by_cases bad : ∃ i, b i ≠ l i+η*r i
  · obtain ⟨i,hi⟩ := bad
    exact Reciprocals.affine (p-(g+η*(θ*k))) (fun j => b j-(l j+η*r j))
      i (sub_ne_zero.mpr hi) s form
  push Not at bad
  have ne : p ≠ g+η*(θ*k) := wrong.resolve_right (fun ⟨j,hj⟩ => hj (bad j))
  have empty : s = ∅ := eq_empty_of_forall_notMem fun t ht => by
    have h := form t ht
    simp only [bad,sub_self,mul_zero,sum_const_zero,add_zero] at h
    exact ne (sub_eq_zero.mp h)
  simp [Suffix.bound,empty]

/--
id: F4395
from: [I0641, F4393]
keywords: [honest endpoint, column projection, zero tag, zero mixture]

Genuine operands and the delayed equality suffice for every tag vector,
even at a zero mixture, a zero equality corner or a repeated pole.
-/
theorem honest [Fintype I] (l r t : I → F) (g θ η k : F) :
    g+η*(θ*k)-g+(∑ i, t i*((l i+η*r i)-l i)) = η*(θ*k+∑ i, t i*r i) := by
  apply sub_eq_zero.mp
  rw [residual (fun i => l i+η*r i) l r]
  simp

/--
id: F4396
from: [I0641, F4394]
keywords: [late tag, challenge order, two components, histogram projection]

If tags arrive before the columns, two zero histogram endpoints allow
a nonzero false vector perpendicular to every given tag pair.
-/
theorem early (x y : F) :
    ∃ u v : F, (u ≠ 0 ∨ v ≠ 0) ∧ x*u+y*v=0 := by
  by_cases h : x=0
  · exact ⟨1,0,Or.inl one_ne_zero,by simp [h]⟩
  exact ⟨-y,x,Or.inr h,by ring⟩

/--
id: F4397
from: [I0641, F4301, F4355]
keywords: [fraction weight, common low coordinates, aligned block, dot product]

At a common final point the 26 extra weight reads have one low dot
product. Only the equality coefficients for the starting blocks vary.
-/
theorem weights (s : Finset I) (v : Finset J) (a t : I → F) (b r : J → F) :
    (∑ i ∈ s, ∑ j ∈ v, (a i*b j)*(t i*r j)) =
      (∑ i ∈ s, a i*t i)*(∑ j ∈ v, b j*r j) := by
  rw [sum_mul]
  apply sum_congr rfl
  intro i _
  rw [mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F4398
from: [I0641, I0642, F4393]
keywords: [trace discharge, private label sum, signed equation, deferred residual]

Carry the private label dot product to the same early trace as the
private key. The former is subtracted at unit weight before the two
independent key and weight terminal challenges.
-/
theorem privatePart (p g t b pub priv η root k owed z : F) :
    p-g+t*(b-pub)-η*root+z*k = t*priv+z*owed ↔
    p-g+t*(b-(pub+priv))-η*root+z*(k-owed)=0 := by
  constructor
  · intro h
    linear_combination h
  · intro h
    linear_combination h

/--
id: F4399
from: [I0641, I0642, F4354, E04606]
keywords: [occurrence capacity, power of two, alignment, spare leaves]

Round the occupied positions up to whole blocks before inserting all
26 new blocks. At the longest height use only the final slab for them.
-/
theorem room (n : ℕ) (h : n=256 ∨ n=512 ∨ n=1024) :
    let u := 84*1024*n+448*(n*(n+1)/2)
    let b := 2^18
    let start := (u+b-1)/b*b
    let cap := if n=1024 then 2^28+2^26 else 2^18*n
    u ≤ start ∧ b ∣ start ∧ start+26*b ≤ cap ∧
      (n=1024 → 2^28 ≤ start ∧ cap-u=12353536) := by
  rcases h with rfl|rfl|rfl <;> decide

end
end Akita.JoinedColumn
