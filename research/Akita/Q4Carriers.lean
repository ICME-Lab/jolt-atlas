import Akita.Q4ProtocolPay

/-! I0811. A numerical interface for a fixed mathematical instance
of Sections 4.4, 4.5 and 5.4 of Akita. There is one claim per
group. Every A source uses one packed coefficient per cell. -/
namespace Akita.Q4Carriers
set_option maxRecDepth 4096
set_option maxHeartbeats 800000
noncomputable section

structure Group where
  vars : ℕ
  live : ℕ
  dim : ℕ
  rank : ℕ
  pos : ℕ
  blocks : ℕ
  challenge : ℕ
  height : ℕ
  bdim : ℕ
  slices : ℕ
  bWidth : ℕ
  response : ℕ
  deriving DecidableEq, Repr

def h : Group := ⟨26,2^26,2048,1,256,128,64,16,128,8,5632,9⟩
def x : Group := ⟨30,2^30,2048,1,1024,512,64,16,128,8,22528,9⟩
def m : Group := ⟨32,2^32,2048,1,4096,512,128,8,256,4,22528,9⟩
def a : Group := ⟨28,156127232,256,3,2048,298,128,1,128,2,19668,4⟩
def b : Group := ⟨24,8878464,128,6,1024,68,64,1,128,1,8976,4⟩
def c : Group := ⟨21,1918848,128,5,512,30,64,1,128,1,3300,4⟩
def d : Group := ⟨20,820352,128,5,512,13,128,0,128,1,1430,4⟩
def e : Group := ⟨19,506368,128,3,256,16,128,0,128,1,1056,4⟩
def f : Group := ⟨19,335872,128,3,256,11,128,0,128,1,726,3⟩
def t : Group := ⟨18,222208,128,3,256,7,128,0,0,0,0,3⟩

def start := [h,x,m]
def nextGroups := [a,b,c,d,e,f,t]
def levels := start :: (nextGroups.take 6).map (fun g => [g])
def full := start ++ nextGroups
def compressed := [h,x,m,a,b,c,d,e]

def power (n : ℕ) := n ∈ ([1,2,4,8,16,32,64,128,256,512,1024,2048,4096] : List ℕ)
instance (n) : Decidable (power n) := by unfold power; infer_instance
variable (g : Group)
def width := g.dim*g.pos
def packed := if g.height=0 then g.dim else 2*g.challenge
def rowWidth := 22*g.rank*g.dim
def outer := g.bdim*g.slices
def partialWidth := g.blocks*packed g*22
def valid :=
  power g.dim ∧ power g.pos ∧ g.rank>0 ∧
  2^(g.vars-1)<g.live ∧ g.live≤2^g.vars ∧
  g.live%g.dim=0 ∧ width g*(g.blocks-1)<g.live ∧
  g.live≤width g*g.blocks ∧ width g*g.blocks≤2^g.vars ∧
  (g.challenge=64 ∨ g.challenge=128) ∧
  (if g.height=0 then g.dim=g.challenge
    else power g.height ∧ g.dim=2*g.height*g.challenge)
instance : Decidable (valid g) := by unfold valid; infer_instance
def sliced :=
  power g.bdim ∧ power g.slices ∧ g.slices≤g.blocks ∧
  g.bdim ∣ g.dim ∧ g.blocks%g.slices=0 ∧
  g.bWidth*outer g=rowWidth g*g.blocks ∧ 128 ∣ packed g
instance : Decidable (sliced g) := by unfold sliced; infer_instance

/--
id: F6693
from: [I0811, F6595, F6596, E05762]
keywords: [packing height, carrier dimension, live blocks, tensor width, successor array]

Positive height is subring packing, with extension degree
two. Height zero indicates evaluation trace, including the
terminal. Account for a partially occupied final block.
-/
theorem geometry : ∀ i ∈ full, valid i := by
  have u : full.all (fun i => decide (valid i))=true := by decide
  simpa only [List.all_eq_true,decide_eq_true_eq] using u

/--
id: F6694
from: [I0811, F6587, F6693]
keywords: [source grid, exact occupancy, three roots, no padding]

Every root block is full. In particular source reading
requires no assumption of honest zero padding.
-/
theorem roots :
    start.map Group.vars=[26,30,32] ∧
    (∀ i ∈ start, i.live=2^i.vars ∧ width i*i.blocks=i.live) ∧
    (start.map Group.blocks).sum=1152 := by
  have u : start.all (fun i => decide (i.live=2^i.vars ∧ width i*i.blocks=i.live))=true := by
    decide
  exact ⟨by decide,by simpa only [List.all_eq_true,decide_eq_true_eq] using u,by decide⟩

def dWidth (s : List Group) := (s.map partialWidth).sum/128

/--
id: F6695
from: [I0811, F6693, F6694]
keywords: [outer slices, shared partial matrix, native views, exact widths]

Every B slice uses an integral number of blocks of its own
group. Each opening uses one shared D of dimension 128,
with the exact sum of the column counts of its groups.
-/
theorem views :
    (∀ i ∈ start ++ nextGroups.take 6, sliced i) ∧
    levels.map dWidth=[36608,13112,1496,660,286,352,242] ∧
    (∀ s ∈ levels, 128*dWidth s=(s.map partialWidth).sum) := by
  have u : (start ++ nextGroups.take 6).all (fun i => decide (sliced i))=true := by decide
  have v : levels.all (fun s => decide (128*dWidth s=(s.map partialWidth).sum))=true := by decide
  exact ⟨by simpa only [List.all_eq_true,decide_eq_true_eq] using u,by decide,
    by simpa only [List.all_eq_true,decide_eq_true_eq] using v⟩

/--
id: F6696
from: [I0811, F6695]
keywords: [binary chain, depth two, shared opening image, compression widths]

All compressed group and shared images use two integral
binary maps, first to 64 and then to 32 coefficients.
-/
theorem chains :
    compressed.map outer=[1024,1024,1024,256,128,128,128,128] ∧
    (∀ i ∈ compressed, 64 ∣ 64*outer i) ∧ 64 ∣ 64*128 ∧ 32 ∣ 64*64 ∧
    f.slices=1 ∧ t.slices=0 := by
  exact ⟨by decide,fun _ _ => dvd_mul_right _ _,by decide,by decide,by decide,by decide⟩

end
end Akita.Q4Carriers
