import Akita.Q4Rotate

/-! I0810. Linear ingredients of the remaining word intervals.
Read the coarse query from the trace, never from an extra public
row. Neither the coarse norm nor a head check has to hold. -/
namespace Akita.Q4ReadPlanes
open Q4Field Q4Payable Q4State Q4Raw Q4Affine Q4HeadLine Finset
open Q4Packing (Pos)
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096
variable {k : ℕ} (a : Candidate k)

def vary (x : Raw) : Candidate k := {a with x}

def scalar (f : Raw → E) (c : E) (h : Fits f) :
    Fits (fun x => c*f x) := (h.times _).1

/--
id: F6630
from: [I0810, F6015, F6084, F6619]
keywords: [head scalar fields, affine limbs, arbitrary unbounded lifts]

Every integer field of the head record has an affine image,
including either of the two-limb parts of H.
-/
theorem header (g : Q4Twist.Head) (t : Pos) :
    (∀ i, Fits (fun x => (Q4Twist.line (vary a x) g t i:E))) ∧
    Fits (fun x => (A (Q4Twist.line (vary a x) g t):E)) ∧
    Fits (fun x => inc (H (Q4Twist.line (vary a x) g t))) := by
  have h (i) : Fits (fun x => (Q4Twist.line (vary a x) g t i:E)) :=
    (Q4Affine.reads (Q4Twist.p g i) t.val (Q4Twist.id g)).2.2.1
  have v (i j) : Fits (fun x => (Q4Twist.line (vary a x) g t i:E)+
      65536*Q4Twist.line (vary a x) g t j) := (h i).plus ((h j).times _).1
  refine ⟨h,?_,?_⟩
  · simp only [A,Int.cast_add,Int.cast_mul,Int.cast_ofNat]
    exact v 0 1
  simp only [H,map_add,map_intCast]
  simp only [A,C,Int.cast_add,Int.cast_mul,Int.cast_ofNat]
  exact (v 0 1).plus (v 2 3)

/--
id: F6631
from: [I0810, F6077, F6347, F6630]
keywords: [three head digits, scalar planes, fixed weights]

All three extra head words are affine before any range assertion.
-/
theorem digits (g : Q4Twist.Head) (t : Pos) (j : Fin 3) :
    Fits (fun x => inc (limbs (Q4Twist.line (vary a x) g t) j)) := by
  obtain ⟨h,_,hh⟩ := header a g t
  have s := (basic.1 1).minus (h 10)
  have b := (h 8).plus (basic.1 1)
  fin_cases j <;> simp [limbs,q,Q4HeadLine.s,r,map_add,map_mul,map_sub,map_intCast]
  · exact (((hh.times _).1.minus ((((b.minus (h 10)).times _).2).plus
      (s.times _).1))).minus ((h 4).times _).1
  · exact (((((b.times _).2.plus (basic.1 1)).minus (h 10)).minus (hh.times _).1)).minus
      ((h 5).times _).1
  exact ((((h 8).times _).1.minus (basic.1 1)).plus (h 10)).minus (h 7)

/--
id: F6632
from: [I0810, F6027, F6619, F6620]
keywords: [biased remainder, QKV, projection matrix, coarse lift]

The virtual remainder uses a public weight vector and a
raw signed quotient. This works for each of the three families.
-/
theorem remainder (l : Layer) (j t : ℕ) (p : Q4Head.Projection) (i : Q4Head.J) :
    Fits (fun x => inc (Q4Even.biased (vary a x) l j t p i)) := by
  simp only [Q4Even.biased,map_sub,map_mul,map_intCast]
  simp only [Int.cast_add,Q4Head.raw,h,vary]
  unfold Q4Raw.y
  exact (((channel a.δ (2*l.val) t 0 (p.weights i)).2).plus (basic.1 _)).minus
    (((Q4Affine.reads (730+12*l.val+j/4) t (128*j+i.val)).2.2.2).times _).1

def margin (t : Pos) (i : Q4Screen.Word) (x : Raw) :=
  let v := Q4List.page a t
  (Q4Screen.margin (a.m.model.embedding i) (Q4List.coarse (vary a x) t)
    v.header.step (a.m.model.radius i) v.header.e
    (Q4Screen.score (v.raw (v.ranked (k-1)))):E) +
      if i ∈ v.ids then 1048576 else 0

/--
id: F6633
from: [I0810, F6061, F6619, F6348]
keywords: [margin check, coarse query, tied score, inclusion marker]

For every vocabulary row the only private value in the margin
is the coarse query. Its coefficient is public at the lead.
-/
theorem screen (t : Pos) (i : Q4Screen.Word) :
    Fits (margin a t i) := by
  unfold margin
  simp only [Q4Screen.margin,Int.cast_sub,HeadCover.dot,Int.cast_sum,Int.cast_mul]
  apply Fits.plus _ (basic.1 _)
  apply Fits.minus (basic.1 _)
  exact Q4Payable.total univ _ fun j => (((Q4Affine.reads (1930+j.val/512) t.val j.val).2.2.2).times _).1

/--
id: F6634
from: [I0810, F6061, F6633]
keywords: [active token, output plane, physical price, shortlist membership]

Equality with the posted margin uses the structural placement
of the page query only, with no tested score relation.
-/
theorem matchAt (z : Q4Words.Source) (l : Q4List.Layout a z)
    (t : Pos) (u : t ∈ Q4List.active a) (i : Q4Screen.Word) :
    inc (z.word (Q4List.address t i))=margin a t i a.x := by
  rw [l.margin t u,Q4List.gap,Q4List.col,l.query t u,map_add,map_intCast]
  unfold margin
  simp only [apply_ite inc,map_zero,map_ofNat,vary]

end
end Akita.Q4ReadPlanes
