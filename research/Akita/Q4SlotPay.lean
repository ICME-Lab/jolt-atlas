import Akita.Q4InnerPay

/-! I0810. Prices of keys, labels and histogram slopes. -/
namespace Akita.Q4SlotPay
open Q4Field Q4Raw Q4State Q4Packing Q4Payable Q4ReadPlanes Q4Coefficients
  Q4Labels Q4Histogram Finset Polynomial
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096
variable {n : ℕ} (a : Candidate n) (z : E)

/--
id: F6662
from: [I0810, F5878, F5928, F6619]
keywords: [activation extension, signed origin, key, label, arbitrary duplicate]

The gate key and the label at a particular physical slot are
affine, independently of whether any other label agrees.
-/
theorem slot (i : Q4Early.Slot) :
    Fits (fun x => inc (Q4Early.key (ext x) i)) ∧
    Fits (fun x => inc (Q4Early.label a.m.activation (ext x) i)) := by
  have b (j k) : Fits (fun x => inc (ext x j k)) :=
    (Q4Affine.reads 1945 (32*j.val+k.val/512) k.val).2.1
  have q (k) : Fits (fun x => inc (Q4Early.quotient (ext x) k)) := by
    simp only [Q4Early.quotient,map_add,map_mul]
    exact ((basic.1 _).plus (b 26 k)).plus ((b 27 k).times _).1
  cases i with
  | fixed i =>
    simp only [Q4Early.key,Q4Early.label]
    exact ⟨basic.1 _,basic.1 _⟩
  | neg j i =>
    simp only [Q4Early.key,Q4Early.label,map_sub,map_add,map_mul]
    exact ⟨(basic.1 _).minus ((b (Q4Early.base j) i).plus
      ((b (Q4Early.upper j) i).times _).1),basic.1 _⟩
  | pos i =>
    simp only [Q4Early.key,Q4Early.label,map_sub,map_add,map_mul]
    exact ⟨(((q i).times _).1.plus (b 28 i)).minus (basic.1 _),q i⟩

/--
id: F6663
from: [I0810, F5926, F6662]
keywords: [physical book, gap row, output labels, fixed coefficient]

After fixing the transmitted column projections, the physical
label sum is affine on the unconstrained trace.
-/
theorem physicalRows (u : Lines) :
    (∀ j, Fits (fun x => keys (book (vary a x)) j)) ∧
    Fits (fun x => labels (book (vary a x)) u z) := by
  have b (i : Kind) : Fits (fun x => addr (book (vary a x)) i) ∧
      Fits (fun x => physical (book (vary a x)) z i) := by
    cases i with
    | inl i =>
      simp only [addr,physical,book,vary]
      exact ⟨basic.1 _,basic.1 _⟩
    | inr i =>
      simp only [addr,physical,code,book,vary]
      exact ⟨(slot a i).1.plus (basic.1 _),((slot a i).2.times z).1⟩
  exact ⟨fun j => (b (Q4Labels.unpack j)).1,Q4Payable.total rows _ fun j =>
    ((b (Q4Labels.unpack j)).2.times (u j)).1⟩

variable (p : Q4Prefix.Probe) (q : Test)
def num (x : Raw) :=
  ColumnLookup.weights (weights (vary a x) p q ∘ locate.symm) z

/--
id: F6664
from: [I0810, F1802, F6660]
keywords: [column lookup, numerator polynomial, constant one, shifts]

The constant one and both powers of the column challenge
contribute before any subsequent projection or division.
-/
theorem numerator (i : Occ) : Fits (fun x => num a z p q x i) := by
  simp only [num,ColumnLookup.weights,ColumnLookup.left,eval_add,eval_finset_sum,
    eval_monomial,Function.comp_apply]
  exact (basic.1 _).plus (Q4Payable.total univ _ fun j =>
    ((Q4InnerPay.column a p q (locate.symm i) j).times _).2)

def rawKey : Q4Packing.Site → E
  | .inl (l,t,j) => code false (argument a l t.val j)
  | .inr (g,⟨t,_⟩) => code true
    (att a.x g t.val 0+65536*att a.x g t.val 1-2^31)

/--
id: F6665
from: [I0810, F6022, F6619, F6620]
keywords: [score removed, occurrence key, attention offset, difference]

Keep the attention code and the 31-bit translation. Only the
inner product has been removed from the source.
-/
theorem address (i : Q4Packing.Site) :
    Fits (fun x => rawKey (vary a x) i) := by
  rcases i with ⟨l,t,j⟩|⟨g,t,j⟩
  · simp only [rawKey,code,argument,map_intCast]
    exact (Q4Affine.channel a.δ (2*l.val+1) t.val 0 ((a.m.ff l).gate j)).2.plus (basic.1 _)
  have b (r : ℕ) : Fits (fun x => inc (att x g t.val r)) :=
    (Q4Affine.reads (ap g r) t.val (32*g.1.val+g.2.val)).2.1
  simp only [rawKey,code,map_sub,map_add,map_mul]
  exact (((b 0).plus ((b 1).times _).1).minus (basic.1 _)).plus (basic.1 _)

end
end Akita.Q4SlotPay
