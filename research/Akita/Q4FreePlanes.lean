import Akita.Q4ReadPlanes

/-! I0810. Resolve the remaining four ranges of word prices
by their public address laws. Anonymous holes contribute zero. -/
namespace Akita.Q4FreePlanes
open Q4Field Q4Raw Q4State Q4ReadPlanes Q4Payable Q4WordPlane Finset
open Q4Packing (Pos)
open scoped Q4Field Classical
noncomputable section
variable {k : ℕ} (a : Candidate k) (d : Q4Bank.Plan)

inductive Port
  | query (l : Layer) (j : Q4Attention.Q) (t : Pos) (i : Q4Head.J)
  | key (l : Layer) (j : Q4Attention.KV) (t : Pos) (i : Q4Head.J)
  | value (l : Layer) (j : Q4Attention.KV) (t : Pos) (i : Q4Head.J)
  | digit (g : Q4Twist.Head) (t : Pos) (i : Fin 3)
  | output (t : Pos) (i : Q4Screen.Word)
  | bank (u : Q4Sheet.Place) (i : Channel)

def position : Port → Q4Words.Site
  | .query l j t i => Q4Even.qpos l j.val t.val i
  | .key l j t i => Q4Even.qpos l (32+j.val) t.val i
  | .value l j t i => Q4Even.qpos l (40+j.val) t.val i
  | .digit g t i => Q4Twist.addr g t i
  | .output t i => Q4List.address t i
  | .bank u i => Q4Bank.partner (d u) i

def enabled : Port → Prop
  | .output t _ => t ∈ Q4List.active a
  | .bank u _ => Q4Local.bank (d u)
  | _ => True

def value (x : Raw) : Port → E
  | .query l j t i => inc (Q4Even.biased (vary a x) l j.val t.val ((a.m.attention l).query j) i)
  | .key l j t i => inc (Q4Even.biased (vary a x) l (32+j.val) t.val ((a.m.attention l).key j) i)
  | .value l j t i => inc (Q4Even.biased (vary a x) l (40+j.val) t.val ((a.m.attention l).value j) i)
  | .digit g t i => inc (Q4HeadLine.limbs (Q4Twist.line (vary a x) g t) i)
  | .output t i => margin a t i x
  | .bank u i => inc ((Q4Bank.hi x (d u) i+Q4Digits.B-16:ℤ):Base)

def present (j : Q4Words.Site) := ∃ i, enabled a d i ∧ position d i=j
def read (x : Raw) (j : Q4Words.Site) :=
  if h : present a d j then value a d x h.choose else 0

/--
id: F6635
from: [I0810, F6619, F6631, F6632, F6633]
keywords: [public port, total word decoder, signed function, zero holes]

Every valid position chooses an affine read using only the
fixed addresses. Unused slots give the constant function zero.
-/
theorem affine (j : Q4Words.Site) : Fits (fun x => read a d x j) := by
  by_cases h : present a d j
  · simp only [read,dif_pos h]
    cases h.choose with
    | query | key | value => exact remainder _ _ _ _ _ _
    | digit => exact digits _ _ _ _
    | output => exact screen _ _ _
    | bank u i =>
      simp only [value,map_intCast]
      simp only [Int.cast_add,Int.cast_sub,Q4Bank.hi]
      exact (((Q4Affine.reads (1935+Q4Bank.chunk (d u) i) (Q4Bank.slot (d u)).val i.val).2.2.1).plus (basic.1 _)).minus (basic.1 _)
  simp only [read,dif_neg h]
  exact basic.1 _

variable (z : Q4Words.Source)
structure Layout : Prop where
  qkv : Q4Even.QKV a z
  rot : Q4Twist.Agrees a z
  margin : Q4List.Layout a z
  wide : Q4Prior.Placed a d z

/--
id: F6636
from: [I0810, F6152, F6634, F6635]
keywords: [occupied addresses, equality, arbitrary table, multiple sources]

Even if several ports use one position, the layout requires
their actual values to agree. No scan of a private table is
needed to select the port.
-/
theorem exactAt (l : Layout a d z) (j : Q4Words.Site)
    (empty : ¬present a d j → z.word j=0) : inc (z.word j)=read a d a.x j := by
  have p (i : Port) (ok : enabled a d i) : inc (z.word (position d i))=value a d a.x i := by
    cases i with
    | query v b t i => exact congrArg inc ((l.qkv v _ t.isLt).1 b i)
    | key v b t i => exact congrArg inc ((l.qkv v _ t.isLt).2.1 b i)
    | value v b t i => exact congrArg inc ((l.qkv v _ t.isLt).2.2 b i)
    | digit g t i => exact congrArg inc ((l.rot g t).1 i)
    | output t i => exact matchAt a z l.margin t ok i
    | bank u i => exact congrArg inc ((l.wide u i).2.2 ok)
  unfold read
  split
  next h =>
    exact (congrArg (fun s => inc (z.word s)) h.choose_spec.2.symm).trans
      (p h.choose h.choose_spec.1)
  next h => rw [empty h,map_zero]

variable (r : Prices)
def sum (p n : ℕ) (x : Raw) :=
  ∑ i ∈ range n, readAt r (read a d x) (p+i)
def padding (p n : ℕ) := ∀ u<n, ∀ t i,
  ¬present a d (cell (p+u) t i) → z.word (cell (p+u) t i)=0

/--
id: F6637
from: [I0810, F6346, F6348, F6617, F6635, F6636]
keywords: [whole interval, affine price, unused planes, layout, projection]

A complete price on one remaining interval uses its zero
convention only within that interval.
-/
theorem region (p n : ℕ) (l : Layout a d z) (e : padding a d z p n) :
    price r z p n=Q4Remit.part a.x (Q4Affine.sample (sum a d r p n)) := by
  have f : Fits (sum a d r p n) := by
    unfold sum readAt
    exact Q4Payable.total _ _ fun _ => Q4Payable.total univ _ fun _ =>
      Q4Payable.total univ _ fun _ => ((affine a d _).times _).1
  rw [(Q4Affine.recover _).2.mp f]
  unfold price sum row readAt
  refine sum_congr rfl fun i hi => sum_congr rfl fun t _ => sum_congr rfl fun j _ => ?_
  rw [Function.comp_apply,exactAt _ _ _ l _ (e i (mem_range.mp hi) t j)]

end
end Akita.Q4FreePlanes
