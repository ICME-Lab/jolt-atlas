import Akita.Q4HeadBalance

/-! I0810. All numerator weights in the occurrence fraction tree. -/
namespace Akita.Q4InnerPay
open Q4Field Q4Raw Q4State Q4Packing Q4Payable Q4ReadPlanes Q4Coefficients
  Q4Readout Q4Prefix Finset
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096
variable {n : ℕ} (a : Candidate n) (p : Probe) (q : Test)

/--
id: F6658
from: [I0810, F6034, F6619]
keywords: [attention value, restoration gain, previous value, baseline]

Values come from unrotated, signed physical reads, including at
the last position. No attention score is used in their price.
-/
theorem restored (l : Layer) (t : Pos) (c : Q4Attention.Channel) (j : Q4Mass.Time t.val) :
    Fits (fun x => value (vary a x) l t c j) := by
  let u := 40+(Q4Attention.group c.1).val
  simp only [value,Q4State.val,Q4Attention.rawValue,Q4Head.restore,map_mul,map_intCast,Int.cast_mul]
  exact ((Q4Affine.reads (730+12*l.val+u/4) j.val (128*u+c.2.val)).2.2.2.times
    (((a.m.attention l).value (Q4Attention.group c.1)).mul:E)).1

/--
id: F6659
from: [I0810, F6035, F6036, F6658]
keywords: [fixed readout, centered value, registered output, embedding]

The fixed part of the readout includes an affine baseline.
Only the input contribution is constant on raw traces.
-/
theorem centered :
    Fits (fun x => fixed (vary a x) p) ∧
    ∀ g t j, Fits (fun x => difference (vary a x) p g t j) := by
  have b (l : Layer) (t : Pos) (c : Q4Attention.Channel) :
      Fits (fun x => base (vary a x) l t c) :=
    restored a l t c (Q4Mass.last t.val)
  constructor
  · simp only [fixed,baseline]
    refine (basic.1 (input a p)).plus (Q4Payable.total univ _ fun l =>
      Q4Payable.total univ _ fun t => Q4Payable.total univ _ fun c => ?_)
    exact (((b l t c).times 4096).1.times (output a p l t c)).1
  intro g t j
  simp only [difference]
  apply Q4Payable.total
  intro i
  exact (((restored a g.1 t (g.2,i) j).minus (b g.1 t (g.2,i))).times
    (output a p g.1 t (g.2,i))).1

/--
id: F6660
from: [I0810, F6040, F6041, F6620, F6659]
keywords: [site coefficient, numerator, both columns, up product]

All the weights are affine. The gate term uses the output of
the up map before multiplying by the disclosed table value.
-/
theorem column (i : Q4Packing.Site) (j : Fin 2) :
    Fits (fun x => weights (vary a x) p q i j) := by
  rcases i with g|⟨g,t,j'⟩
  · by_cases h : j=0
    · simp only [weights,if_pos h,Q4Readout.gate,up,map_intCast]
      exact ((Q4Affine.channel a.δ (2*g.1.val+1) g.2.1.val 0
        ((a.m.ff g.1).up g.2.2)).2.times (down a p g.1 g.2.1 g.2.2)).1
    simp only [weights,if_neg h]
    exact basic.1 _
  by_cases h : j=0
  · simp only [weights,if_pos h]
    exact ((centered a p).2 g t j').plus (basic.1 _)
  simp only [weights,if_neg h]
  exact basic.1 _

def adjust (x : Raw) := fixed (vary a x) p-Q4Bilinear.mix (target (vary a x)) q

/--
id: F6661
from: [I0810, F6043, F6619, F6659]
keywords: [quadratic coefficient, affine adjustment, mass targets, signs]

The quadratic coefficient minus the posted amount is the
negative of this signed adjustment.
-/
theorem change : Fits (adjust a p q) := by
  apply (centered a p).1.minus
  simp only [Q4Bilinear.mix]
  refine Q4Payable.total univ _ fun i => Q4Payable.total univ _ fun t => ?_
  have s (r : ℕ) : Fits (fun x => inc (Q4Raw.att x i.1 t.val r)) :=
    (Q4Affine.reads (ap i.1 r) t.val (32*i.1.1.val+i.1.2.val)).2.1
  have e : Fits (fun x => target (vary a x) i t) := by
    by_cases h : i.2
    · simp only [target,if_pos h,map_add]
      exact (basic.1 _).plus (s 3)
    simp only [target,if_neg h,map_sub]
    exact (basic.1 _).minus (s 2)
  exact (((e.times _).1).times _).1

end
end Akita.Q4InnerPay
