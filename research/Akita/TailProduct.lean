import Akita.AnchorBlock
import Akita.RankThree

/-! I0776. The block score and the count error are both base scalars.
Work with actual wire coordinates before taking an extension point. -/
namespace Akita.TailProduct
open Finset RoundTie
variable {K I : Type*} [CommRing K]

def charge (t : Finset I) (u : I → K) (m c w : K) :=
  (∑ i ∈ t, u i*(u i-1+m))+2*w-c*(c+3)

def count (m c : K) := m*(m-1+c)

/--
id: F5808
from: [I0776, F5802, E05489]
keywords: [quadratic factor, auxiliary lane, random batching, incidence]

A separate product for the two auxiliary columns is possible
with a degree-two coefficient. This works even at zero.
-/
theorem extra (t : Finset I) (u : I → K) (m c w z : K) :
    z*(z+1)*charge t u m c w+count m c =
      z*(z+1)*((∑ i ∈ t, u i*(u i-1+m))+2*w-3*c)+
        (m-z*c)*(m+(z+1)*c)-m := by
  unfold charge count
  ring

/--
id: F5809
from: [I0776, F5808, E05492]
keywords: [singular quadratic, difference of squares, shared offset, coefficient choice]

Clear the denominator four. Only the two scalar square identities
are needed for factorization in an arbitrary commutative ring.
-/
theorem shared (t : Finset I) (u : I → K) (m c w a s : K)
    (split : a^2+4*a=(t.card:K)) (scale : (t.card:K)*s^2=1) :
    (∑ i ∈ t, (2*u i+m-1-s*(2*c-a*m))*(2*u i+m-1+s*(2*c-a*m)))+
      (2*(t.card:K)-4*a)*m-(t.card:K)-12*c+8*w =
      4*(charge t u m c w+a*count m c) := by
  have e (i : I) :
      (2*u i+m-1-s*(2*c-a*m))*(2*u i+m-1+s*(2*c-a*m)) =
      4*(u i*(u i-1+m))+((m-1)^2-s^2*(2*c-a*m)^2) := by ring
  simp_rw [e]
  rw [sum_add_distrib,← mul_sum,sum_const,nsmul_eq_mul]
  unfold charge count
  linear_combination -(2*c-a*m)^2 * scale - m^2 * split

def pairSum (t : Finset I) (f : I → K × K) (x : K × K) :=
  ((∑ i ∈ t, (f i).1)+x.1,(∑ i ∈ t, (f i).2)+x.2)

def lane8 (l m c u : K) :=
  let v := 4*u+2*(m-1)
  RankThree.old (v+l*m,-(c+m)) (v-l*m,c+m)

def lane4 (m c u : K) :=
  let v := 2*u+m-1
  RankThree.old (v-c-m,m) (v+c+m,-m)

/--
id: F5810
from: [I0776, F5688, F5809, E05493]
keywords: [eight keys, local coordinates, single product, base field]

The imaginary coordinate of a product is the same on every key.
-/
theorem one8 (l m c u : K) (hl : l^2=6) :
    lane8 l m c u =
      (16*(u*(u-1+m))+(4-8*m-4*m^2-4*c*m-2*c^2),2*l*m*(c+m)) := by
  simp only [lane8,RankThree.old,Prod.mk.injEq]
  constructor
  · linear_combination -m^2*hl
  · ring

/--
id: F5811
from: [I0776, F5810, E05493, E05494]
keywords: [eight keys, original basis, two error coordinates, quadratic block]

One product at each key plus three linear reads gives both
base-field errors in triangular form.
-/
theorem eight (t : Finset I) (u : I → K) (l m c w : K)
    (size : t.card=8) (hl : l^2=6) :
    pairSum t (fun i => lane8 l m c (u i)) (16*(2*w-3*c+6*m-2),-16*l*m) =
      (16*(charge t u m c w-2*count m c),16*l*count m c) := by
  simp only [pairSum,fun i => one8 l m c (u i) hl,sum_add_distrib,
    ← mul_sum,sum_const,nsmul_eq_mul,size,Prod.mk.injEq,charge,count]
  push_cast
  constructor <;> ring

/--
id: F5812
from: [I0776, F5688, F5809, F5811, E05493]
keywords: [four keys, original basis, constant-free shift, two errors]

Four keys permit a form with only short public coefficients.
-/
theorem four (t : Finset I) (u : I → K) (m c w : K) (size : t.card=4) :
    pairSum t (fun i => lane4 m c (u i)) (4*(2*w-3*c+4*m-1),-8*m) =
      (4*(charge t u m c w-2*count m c),8*count m c) := by
  have e (i : I) : lane4 m c (u i) =
      (4*(u i*(u i-1+m))+(1-2*m-2*m^2-2*c*m-c^2),2*m*(c+m)) := by
    simp only [lane4,RankThree.old,Prod.mk.injEq]
    constructor <;> ring
  simp only [pairSum,e,sum_add_distrib,← mul_sum,sum_const,nsmul_eq_mul,size,
    Prod.mk.injEq,charge,count]
  push_cast
  constructor <;> ring


abbrev l8 : ZMod P := 3789919121787743779
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

/--
id: F5813
from: [I0776, F0049, F5690, F5811, E05493]
keywords: [extension coordinates, square root of six, original prime]

The selected square root and both real scalings are nonzero.
-/
theorem constants : l8^2=6 ∧ l8≠0 ∧ (16:ZMod P)≠0 ∧
    (4:ZMod P)≠0 ∧ (8:ZMod P)≠0 := by decide

/--
id: F5814
from: [I0776, F5811, F5813, E05494]
keywords: [separation, base-field errors, switched score, wire representation]

A single extension-valued local test enforces both base errors.
Use this implication before projecting over blocks.
-/
theorem split8 (t : Finset I) (u : I → ZMod P) (m c w : ZMod P)
    (size : t.card=8) :
    pairSum t (fun i => lane8 l8 m c (u i)) (16*(2*w-3*c+6*m-2),-16*l8*m) = (0,0)
    ↔ count m c=0 ∧ charge t u m c w=0 := by
  have ⟨root,l,a,_⟩ := constants
  rw [eight t u l8 m c w size root,Prod.mk.injEq]
  constructor
  · rintro ⟨z,v⟩
    have i := (mul_eq_zero.mp v).resolve_left (mul_ne_zero a l)
    exact ⟨i,by simpa [i] using (mul_eq_zero.mp z).resolve_left a⟩
  · rintro ⟨h,k⟩
    simp [h,k]

/--
id: F5815
from: [I0776, F5812, F5813, F5814]
keywords: [four keys, incidence, base coordinates, field separation]

The four-key form separates the same errors without a large
public constant.
-/
theorem split4 (t : Finset I) (u : I → ZMod P) (m c w : ZMod P)
    (size : t.card=4) :
    pairSum t (fun i => lane4 m c (u i)) (4*(2*w-3*c+4*m-1),-8*m) = (0,0)
    ↔ count m c=0 ∧ charge t u m c w=0 := by
  have ⟨_,_,_,a,b⟩ := constants
  rw [four t u m c w size,Prod.mk.injEq]
  constructor
  · rintro ⟨z,v⟩
    have i := (mul_eq_zero.mp v).resolve_left b
    exact ⟨i,by simpa [i] using (mul_eq_zero.mp z).resolve_left a⟩
  · rintro ⟨h,k⟩
    simp [h,k]

/--
id: F5816
from: [I0776, F5802, F5803, F5814]
keywords: [anchored score, shared record fiber, exact substitution, pointwise equivalence]

The concrete products use the true field score minus the scatter
of actual record offsets. They give precisely the two hypotheses
needed by the anchored integer lift.
-/
theorem anchored8 {R : Type*} (s : Finset R) (g : R → I → ℤ) (shift : ZMod P)
    (T c w : ℤ) (t : Finset I) (score : I → ℤ) (size : t.card=8) :
    let m : ZMod P := s.card
    let a : ZMod P := c
    let b : ZMod P := w
    let u (i : I) := shift-score i-T-(∑ r ∈ s, ((g r i : ZMod P)-T))-a
    pairSum t (fun i => lane8 l8 m a (u i)) (16*(2*b-3*a+6*m-2),-16*l8*m) = (0,0)
    ↔ (s.card:ZMod P)*(s.card-1+c)=0 ∧ AnchorBlock.check s g shift T c w t score := by
  dsimp only
  rw [split8 _ _ _ _ _ size]
  simp only [count,charge,sub_eq_zero,AnchorBlock.check]

/--
id: F5817
from: [I0776, F5809, F0810, F3481, E05496]
keywords: [low-key window, shared offset, curvature, endpoint difference]

For one low-axis reduction the incoming sum carries the unknown
square. Both transmitted coefficients depend only on the V column.
-/
theorem low (a b q r : K) :
    2*((a+r*(b-a)-q)*(a+r*(b-a)+q)) =
      ((a-q)*(a+q)+(b-q)*(b+q))+(2*r-1)*(b^2-a^2)+
      2*r*(r-1)*(b-a)^2 := by ring

/--
id: F5818
from: [I0776, F5809, F5817, E05496]
keywords: [explicit hit, affine correction, shared column]

Subtract the fixed hit shift h from q. The change to the
product is affine in q and independent of all key values.
-/
theorem move (v q h : K) :
    (v-q)*(v+q) = (v-(q-h))*(v+(q-h))+h*(h-2*q) := by ring

/--
id: F5819
from: [I0776, F5785, F5803, F5810, E05496]
keywords: [honest witness, signed input, Gram bound, explicit zeros]

Every V in the honest width-eight window fits in signed 19 bits.
The proof does not need to trust this prover-side shortcut.
-/
theorem short (d x c m : ℤ) (hc : 0≤c ∧ c≤56919)
    (branch : (m=0 ∧ x=0 ∧ 0≤d ∧ d≤2*c+1) ∨ (m=1 ∧ d=x ∧ c=0)) :
    |4*(d-x-c)+2*(m-1)|≤227678 ∧ (m=1 → 4*(d-x-c)+2*(m-1)=0) := by
  rw [abs_le]
  omega

end Akita.TailProduct
