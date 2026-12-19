import Akita.Q4Linear

/-! I0796. Repeated tiles and the public bias. The two source
profiles of a band can coincide. -/
namespace Akita.Q4Grid
open Q4Field Q4Packing Q4Low Q4Linear Q4Scatter Finset
open scoped Q4Field
noncomputable section

structure Grid where
  time : Pos → E
  lane : Lane → E
  n : ℕ
  plane : Fin n → Plane
  tag : Fin n → Chunk → E

variable (g : Grid)
abbrev Index := Fin g.n × Chunk × Pos × Channel
def cell (i : Index g) : Cell := (g.plane i.1,i.2.2.1,loc i.2.1 i.2.2.2)
def value (i : Index g) :=
  g.time i.2.2.1*g.lane (loc i.2.1 i.2.2.2)*g.tag i.1 i.2.1
def grid : Coef := fill univ (cell g) (value g)
def bias (j : Chunk) := 32768*(∑ i, g.time i)*(∑ k, g.lane (loc j k))
def cost := ∑ i, Q4Linear.dot (bias g) (g.tag i)
def constant : Mask := ⟨fun _ => 1,fun _ => 1,fun _ => 1⟩

variable (u : Mask)
def labels (j : Chunk) := ∑ i, u.plane (g.plane i)*g.tag i j
def part (j : Chunk) := Q4Linear.dot (lanes g.lane j) (lanes u.col j)
def evaluate := Q4Linear.dot g.time u.time*Q4Linear.dot (part g u) (labels g u)

/--
id: F6248
from: [I0796, F5506, F6242]
keywords: [grid, 128 channels, repeated plane, four head tags]

The reader's four partial dot products and its accumulated
plane tags evaluate the full grid coefficient.
-/
theorem contract : pay (mask u) (grid g)=evaluate g u := by
  rw [grid,scatter,Fintype.sum_prod_type]
  refine Eq.trans ?_ (TerminalTiles.contract univ univ univ univ
    (fun i => u.plane (g.plane i)) g.tag (fun i => g.time i*u.time i)
    (fun j k => g.lane (loc j k)*u.col (loc j k)))
  refine sum_congr rfl fun i _ => ?_
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun j _ => ?_
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun t _ => sum_congr rfl fun k _ => ?_
  simp only [value,mask,cell]
  ring

/--
id: F6249
from: [I0796, F6245, F6248]
keywords: [unsigned grid, bias, additive constant, 32768]

For the unsigned subfamily the bias is a coefficient projection
with all three masks equal to one.
-/
theorem mass : cost g=32768*pay (mask constant) (grid g) := by
  rw [contract,cost,evaluate]
  simp only [Q4Linear.dot,part,lanes,labels,constant,mul_one,one_mul,bias]
  rw [sum_comm]
  simp only [mul_assoc,← mul_sum]

/--
id: F6250
from: [I0796, F6249, F6242]
keywords: [unsigned transpose, repeated charges, signed entry]

An unsigned grid moved to the signed source recovers every
intended read, including reads at duplicate addresses.
-/
theorem unsigned (v : Coef) :
    cost g+pay v (grid g)=∑ i, value g i*(v (cell g i)+32768) := by
  rw [mass,grid,scatter,scatter,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by simp only [mask,constant]; ring

structure Band where
  p : Plane
  dst : Chunk
  src : Chunk
  lane : Lane → E
  x : E
  y : E
  i : Pos → E
  j : Pos → E

variable (b : Band)
def read (t : Pos) := b.x*b.i t+b.y*b.j t
def site (i : Pos × Channel) : Cell := (b.p,i.1,loc b.dst i.2)
def charge (i : Pos × Channel) := read b i.1*b.lane (loc b.src i.2)
def band : Coef := fill univ (site b) (charge b)
def shared := b.x*Q4Linear.dot b.i u.time+b.y*Q4Linear.dot b.j u.time
def partialDot := Q4Linear.dot (lanes b.lane b.src) (lanes u.col b.dst)
def product := shared u b*partialDot u b*u.plane b.p

/--
id: F6251
from: [I0796, F6242, F5497]
keywords: [shared profile, attention bands, destination chunk, channel relocation]

Row and column projections of a relocated 128-channel band have
different chunk addresses and two potentially nonzero time profiles.
-/
theorem bands : pay (mask u) (band b)=product u b := by
  have h : shared u b=Q4Linear.dot (read b) u.time := by
    simp only [shared,Q4Linear.dot,read,add_mul,mul_assoc,sum_add_distrib,← mul_sum]
  rw [band,scatter,Fintype.sum_prod_type,product,h,Q4Linear.dot,sum_mul,sum_mul]
  refine sum_congr rfl fun t _ => ?_
  rw [partialDot,Q4Linear.dot,mul_sum,sum_mul]
  exact sum_congr rfl fun _ _ => by simp only [mask,site,lanes,charge]; ring

end
end Akita.Q4Grid
