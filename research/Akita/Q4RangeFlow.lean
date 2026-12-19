import Akita.Q4TagFlow

/-! I0820. Public top equations, ordered subtrees and one tag block. -/
namespace Akita.Q4RangeFlow
open Q4Field Q4Program Q4Question Q4Words Q4Bags Q4ForestCost Q4Guarded
  EntryPrices Q4Interval Suffix Finset
open scoped Q4Field
noncomputable section
variable {W : Type} {n : ℕ} {w : W} {b : Book}

abbrev Header := Col → ℕ
abbrev Poles := E × E
abbrev Roots := WordPair × Tensor
structure Out (n : ℕ) where
  r : Poles
  z : Roots
  a : Words
  c : Counts
  tag : V E n

def wordErr (s : Source) (r : Poles) (a : Words) (i : Bool) :=
  (a i).line-project (factor s r ∘ Q4Inventory.address i ∘ nat) (a i).x
def binErr (s : Source) (r : Poles) (c : Counts) (i : Bool) :=
  (c i).line-project (Q4Bags.gate s r ∘ Q4Inventory.label i ∘ nat) (cx c i)

structure Spec (n : ℕ) where
  goal : Source → Prop
  receipt : Source → Poles → Prop
  check : Header → Poles → Roots → Prop
  leaf : Source → Poles → Bin → E
  errors : Source → Poles → Words → Counts → V E n

def legacy : Spec 4 where
  goal := valid
  receipt := passes
  check o r z :=
    (∀ j, bin Q4Forest.layout z.2 true j=r.2^(1114112-o j)*(r.2-1)^o j) ∧
    both (z.1 false)*both (z.1 true)=∏ j ∈ planes, (bin Q4Forest.layout z.2 false j)^power j
  leaf := Q4Bags.gate
  errors s r a c := ![binErr s r c false,binErr s r c true,
    -wordErr s r a false,-wordErr s r a true]

def changed : Spec 2 where
  goal := Q4OneDraw.exactCounts
  receipt := Q4OneDraw.receipt
  check o r z :=
    (∀ j ∈ Q4Overflow.below, Q4Receipt.joined z.2 true j=r.2^(1114112-o j)*(r.2-1)^o j) ∧
    (∀ q (j : Col), Q4Checksums.bound q≤j.val →
      Q4NewLeaf.price z.2 q false j*Q4NewLeaf.price z.2 q true j=
        (r.2*(r.2-1))^(2^Q4Ranges.width q)) ∧
    both (z.1 false)*both (z.1 true)=Q4Receipt.tally z.2
  leaf := Q4NewLeaf.leaf
  errors s r a _ := ![-wordErr s r a false,-wordErr s r a true]

def script (n : ℕ) := draw (Work × Poles) 128 :: post Roots ::
  (front ++ (back ++ [draw (V E n) 1]))

def run (d : Spec n) (s : W → Source) (o : Header) : Flow W (Out n) (script n) :=
  ask 128 (fun w => d.goal (s w))
    (fun w (x : Work × Poles) => x.1 ∈ pass 24 ∧ d.receipt (s w) x.2) fun x =>
  .gate (x.1 ∈ pass 24) <|
  send fun z : Roots =>
  .gate (d.check o x.2 z) <|
  bind (word (fun w => factor (s w) x.2) z.1) fun a =>
  bind (count (fun w => d.leaf (s w) x.2) z.2) fun c =>
  liftOut (fun t => Out.mk x.2 z a c t)
    (Q4TagFlow.tags (fun _ => 0) (fun w => d.errors (s w) x.2 a c))

structure Path (b : Book) (d : Spec n) (s : Source) (o : Header) (y : Out n) : Prop where
  guard : ∃ u, u ∈ pass 24 ∧ Seen b 128 (d.goal s)
    (fun x : Work × Poles => x.1 ∈ pass 24 ∧ d.receipt s x.2) (u,y.r)
  checked : d.check o y.r y.z
  word : ∀ i, Q4ProductWalk.Path b (factor s y.r) 0 (Q4Inventory.words i) 0 (y.z.1 i)
    (Q4Inventory.address i ∘ nat) (y.a i).x (y.a i).line
  count : ∀ i, Q4ProductWalk.Count b (d.leaf s y.r) (Q4Inventory.bins i) (y.z.2 i)
    (Q4Inventory.label i ∘ nat) (cx y.c i) (y.c i).line
  tag : Seen b 1 ((0:E)=0 ∧ d.errors s y.r y.a y.c=0)
    (fun a => 0+AffineBatch.form (d.errors s y.r y.a y.c) a=0) y.tag

/--
id: F6904
from: [I0820, F6531, F6532, F6872, F6873, F6874, F6875, F6895, F6896, F6900]
keywords: [work and two poles, public mass header, ordered walks, single tag]

The roots follow the whole guarded reply. The public checks read
only the counts from the lead, the two poles and the root reports.
All four walks finish before drawing the final vector.
-/
theorem path {d : Spec n} {s : W → Source} {o : Header} {y : Out n}
    (r : Gives b w (run d s o) y) : Path b d (s w) o y := by
  obtain ⟨x,t,k⟩ := asked r
  obtain ⟨z,a⟩ := sent k.2
  obtain ⟨l,h,u⟩ := cut a.2
  obtain ⟨v,m,e⟩ := cut u
  obtain ⟨j,q,rfl⟩ := output e
  have words := Q4ForestCost.words h
  have counts := Q4ForestCost.counts m
  have tag := Q4TagFlow.affine q
  exact ⟨⟨x.1,k.1,t⟩,a.1,words,counts,tag⟩

/--
id: F6905
from: [I0820, F6871, F6898, F6904]
keywords: [range price, guarded work, public tree bill, both tag lengths]

Both modes have the same early price.
-/
theorem debit (n : ℕ) : bill (script n)=2935 := by
  rw [script,bill,bill,Q4Program.add,Q4ForestCost.debit.1,Q4Program.add,
    Q4ForestCost.debit.2.1,bill,bill]
  rfl

end
end Akita.Q4RangeFlow
