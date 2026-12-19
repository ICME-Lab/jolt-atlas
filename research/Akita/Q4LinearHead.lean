import Akita.Q4ScorePay

/-! I0810. The post-product reads of the seven head slots.
All positions, gains, phases, tags and history weights are fixed. -/
namespace Akita.Q4LinearHead
open Q4Field Q4State Q4ReadPlanes Q4Payable Q4Twist Q4Lanes Q4HeadLine Finset
open Q4Packing (Pos)
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096
variable {n : ℕ} (a : Candidate n) (g : Head) (t : Pos)

def terms (v : Q4Raw.Raw → Factors) :=
  Fits (fun x => (v x).flag) ∧ Fits (fun x => (v x).divisor) ∧
  Fits (fun x => (v x).carry) ∧ Fits (fun x => (v x).direct)

/--
id: F6650
from: [I0810, F6080, F6619]
keywords: [restored head input, public phase, signed read, auxiliary column]

A rotation's numerator is a sum of two restored coordinates.
Its signed rotor and unsigned auxiliary use different origins.
-/
theorem inputs (i : J) :
    Fits (fun x => inc (input (vary a x) g t i)) ∧
    Fits (fun x => inc (aux (vary a x) g t i)) ∧
    Fits (fun x => inc (rotor (vary a x) g t i)) ∧
    Fits (fun x => inc (original (vary a x) g t i)) := by
  have y (j : J) : Fits (fun x => (original (vary a x) g t j:E)) :=
    (Q4Affine.reads (730+12*g.1.val+num g.2/4) t.val (128*num g.2+j.val)).2.2.2
  refine ⟨?_,(Q4Affine.reads (1522+stripe g) t.val (offset g i)).2.1,?_,?_⟩
  · simp only [input,map_intCast,Q4Head.numerator,restored,Q4Head.restore,
      Int.cast_add,Int.cast_mul,map_add,map_mul]
    have e (x : Q4Raw.Raw) : proj (vary a x) g=proj a g := rfl
    have d (x : Q4Raw.Raw) : phase (vary a x) g t=phase a g t := rfl
    simp only [e,d]
    exact ((((y i).times ((proj a g).mul:E)).1.times ((phase a g t).g i:E)).1).plus
      ((((y (Q4Head.mate i)).times ((proj a g).mul:E)).1.times ((phase a g t).f i:E)).1)
  · simp only [map_intCast]
    exact (Q4Affine.reads (1162+10*g.1.val+num g.2/4) t.val (128*num g.2+i.val)).2.2.2
  simp only [map_intCast]
  exact y i

variable (w : Weights)
/--
id: F6651
from: [I0810, F6094, F6345, F6346, F6347, F6650]
keywords: [rotary price, four linear factors, flag, divisor, carry]

Use both range weights separately. The affine parts of a
single lane include all half-modulus and radix offsets.
-/
theorem channel (i : J) :
    terms (fun x => lane (vary a x) g t w i) ∧
    Fits (fun x => plain (w.lower i) (w.upper i) (inc (input (vary a x) g t i))
      (inc (aux (vary a x) g t i))) := by
  obtain ⟨v,b,o,_⟩ := inputs a g t i
  have l := (basic.1 Q4Lanes.j).minus o
  simp only [terms,lane,component,plain]
  exact ⟨⟨((((basic.1 _).minus b).times _).1).plus (((v.minus b).times _).1),
    ((l.minus (b.times _).1).times _).1,(b.times _).1,
    ((((b.times _).1.minus (basic.1 _)).times _).1).plus (l.times _).1⟩,
    (((v.minus (basic.1 _)).times _).1).plus (b.times _).1⟩

/--
id: F6652
from: [I0810, F6096, F6348, F6651]
keywords: [rotary row, linear aggregation, 128 channels]

The four factors and the unmultiplied part aggregate with the
same fixed history and the same actual 128-channel placement.
-/
theorem aggregate :
    terms (fun x => factors (vary a x) g t w) ∧
    Fits (fun x => constant (vary a x) g t w) := by
  have h := channel a g t w
  simp only [terms,factors,constant]
  exact ⟨⟨Q4Payable.total univ _ fun i => (h i).1.1,
    Q4Payable.total univ _ fun i => (h i).1.2.1,
    Q4Payable.total univ _ fun i => (h i).1.2.2.1,
    Q4Payable.total univ _ fun i => (h i).1.2.2.2⟩,
    Q4Payable.total univ _ fun i => (h i).2⟩

/--
id: F6653
from: [I0810, F6098, F6630, F6652]
keywords: [seven head slots, signed factors, scalar energy, public weights]

Every one of the fourteen operands remains affine on a
completely unconstrained raw table. No product test is used.
-/
theorem seven (v : Q4Seven.Vec) (i : Fin 7) :
    Fits (fun x => Q4Seven.first (line (vary a x) g t) i) ∧
    Fits (fun x => Q4Seven.second (line (vary a x) g t)
      (factors (vary a x) g t w) v i) := by
  obtain ⟨h,y,e⟩ := header a g t
  obtain ⟨⟨f,l,m,n'⟩,_⟩ := aggregate a g t w
  have u := ((((h 6).times 2).1).plus (basic.1 1)).minus (h 10)
  fin_cases i <;> simp [Q4Seven.first,Q4Seven.second,q,s,d,c,z,V,b,map_intCast]
  · exact ⟨e,(e.times _).1⟩
  · exact ⟨(h 8).plus (basic.1 _),(((h 9).times _).1.minus (u.times _).1).plus
      ((h 10).times _).1⟩
  · exact ⟨h 10,((((f.plus ((((h 10).minus (basic.1 _)).times _).1)).minus
      (basic.1 _)).plus ((h 6).times _).1).minus (e.times _).1).plus (basic.1 _)⟩
  · exact ⟨(e.times _).1.plus (h 7),l.plus (basic.1 _)⟩
  · exact ⟨u,m.plus (basic.1 _)⟩
  · exact ⟨h 11,(n'.plus (basic.1 _)).minus (basic.1 _)⟩
  exact ⟨y.minus (basic.1 _),basic.1 _⟩

end
end Akita.Q4LinearHead
