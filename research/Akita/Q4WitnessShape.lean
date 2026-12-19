import Akita.Q4Carriers

/-! I0811. Source-to-successor accounting in base field cells.
The native quotient of a packing row has two basis planes.
No scalar-row quotient is included. -/
namespace Akita.Q4WitnessShape
open Q4Carriers
set_option maxRecDepth 4096
set_option maxHeartbeats 800000
noncomputable section

structure Fold where
  src : List Group
  lift : Bool
  binary : Bool
  dst : Group
  rowBits : ℕ
  ring : ℕ
  deriving DecidableEq

def path : List Fold :=
  [⟨start,true,true,a,6,2048⟩,⟨[a],true,true,b,4,256⟩,⟨[b],true,true,c,4,128⟩,
   ⟨[c],true,true,d,4,128⟩,⟨[d],false,true,e,4,128⟩,
   ⟨[e],false,true,f,4,128⟩,⟨[f],false,false,t,3,128⟩]

variable (g : Group) (l : Fold)
def main := width g*g.response+g.blocks*rowWidth g+partialWidth g
def quotient := packed g + g.dim*g.rank + outer g
def mainSize := (l.src.map main).sum
def qSize := if l.lift then 22*((l.src.map quotient).sum+128) else 0
def nChain := if l.binary then l.src.length+1 else 0
def digitOne := if l.binary then 64*((l.src.map outer).sum+128) else 0
def digitTwo := 64*64*nChain l
def qOne := if l.lift then 22*64*nChain l else 0
def qTwo := if l.lift then 22*32*nChain l else 0
def size := mainSize l+qSize l+digitOne l+qOne l+digitTwo l+qTwo l
def rows := 1+1+(l.src.map (fun i => 1+i.rank+i.slices)).sum+2*nChain l

/--
id: F6697
from: [I0811, F6693, F6695, F6696]
keywords: [recursive witness, response, partial, quotient, compression chain]

Separate the contributions in (75) and (76). The shared D
image is used once at each depth.
-/
theorem sizes :
    path.map mainSize=[155680768,8810496,1864704,769024,481792,311296,222208] ∧
    path.map qSize=[216832,30976,25344,22528,0,0,0] ∧
    path.map digitOne=[204800,24576,16384,16384,16384,16384,0] ∧
    path.map qOne=[5632,2816,2816,2816,0,0,0] ∧
    path.map digitTwo=[16384,8192,8192,8192,8192,8192,0] ∧
    path.map qTwo=[2816,1408,1408,1408,0,0,0] := by decide

/--
id: F6698
from: [I0811, F6596, F6693, F6697]
keywords: [interface profile, live length, outgoing source, exact handoff, terminal]

Every edge uses the very group of its receiver. The terminal
has only the inner state. There is a single witness claim
on every edge and no incoming or outgoing setup claim.
-/
theorem matched :
    path.map Fold.src=levels ∧ path.map Fold.dst=nextGroups ∧
    (path.map Fold.src).drop 1 ++ [[t]] = path.map (fun i => [i.dst]) ∧
    (∀ i ∈ path, size i=i.dst.live) ∧ path.map (fun i => i.dst.vars)=Q4Folds.widths ∧
    (path.map (fun i => (i.src.map Group.blocks).sum)) ++ [t.blocks]=Q4Folds.blocks ∧
    (nextGroups.drop 3).map (fun i => i.vars-1)=Q4Folds.tensor := by
  have w : path.all (fun i => decide (size i=i.dst.live))=true := by decide
  exact ⟨by decide,by decide,by decide,by simpa only [List.all_eq_true,decide_eq_true_eq] using w,
    by decide,by decide,by decide⟩

def ringOK :=
  128≤l.ring ∧
  l.src.all (fun i => decide (i.dim≤l.ring ∧ i.bdim≤l.ring ∧ i.challenge≤l.ring))=true
instance : Decidable (ringOK l) := by unfold ringOK; infer_instance

/--
id: F6699
from: [I0811, F6597, F6695, F6698]
keywords: [Figure 5, relation rows, batching coordinates, ring ceiling]

Count one normalized scalar row and one D row. Each claim
gives a fold row and each A rank or B slice contributes its
own rows. The doubled ring ceiling also covers reduced rows.
-/
theorem relation :
    path.map rows=[36,12,14,13,13,11,7] ∧
    (∀ i ∈ path, ringOK i ∧ 2^(i.rowBits-1)<rows i ∧ rows i≤2^i.rowBits) ∧
    path.map (fun i => 2*i.ring-1)=[4095,511,255,255,255,255,255] ∧
    path.map Fold.rowBits=[6,4,4,4,4,4,3] := by
  have v : path.all (fun i => decide (ringOK i ∧
      2^(i.rowBits-1)<rows i ∧ rows i≤2^i.rowBits))=true := by decide
  exact ⟨by decide,by simpa only [List.all_eq_true,decide_eq_true_eq] using v,by decide,by decide⟩

/--
id: F6700
from: [I0811, F6596, F6694, F6698]
keywords: [tree size, explicit length, two extra checkpoints, polynomial bound]

For the fixed profile and every explicit length above its
model size, even the tree including both application cuts
fits a single polynomial in the explicit length.
-/
theorem tree (N : ℕ) (hn : m.live≤N) :
    4*Q4Folds.tree≤N^2 :=
  le_trans (by decide : 4*Q4Folds.tree≤m.live^2) (Nat.pow_le_pow_left hn 2)

end
end Akita.Q4WitnessShape
