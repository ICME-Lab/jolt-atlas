import Akita.Q4Ledger

/-! I0804. Isolate the scalar used by the label argument.
All definitions precede the range interpretation. -/
namespace Akita.Q4Delta
open Q4Field Q4Early Q4Labels Q4Histogram Finset ColumnLookup
open scoped Q4Field
noncomputable section

def drift (b : Book) : Kind → E
  | .inl _ => 0
  | .inr j => inc (label b.gate b.ext j)-inc (atKey b.gate b.ext (key b.ext j))
def slope (b : Book) (h : Lines) := ∑ j ∈ rows, h j*drift b (unpack j)
def gap (b : Book) (h : Lines) (z : E) := z*slope b h
def keyed (b : Book) (h : Lines) (z : E) :=
  ∑ x ∈ domain b, totals b h x*readAt (values b) z x

/--
id: F6427
from: [I0804, F5928, F5933, F0949]
keywords: [linear error, signed dictionary, aggregate labels, residual]

The scalar discrepancy ignores all marked gaps. Each gate
contributes its label difference times its actual submitted
weight and a single power of the column challenge.
-/
theorem split (b : Book) (h : Lines) (z : E) :
    Q4Histogram.labels b h z=keyed b h z+gap b h z := by
  have cover : ∀ i ∈ rows, keys b i ∈ domain b := fun _ hi => mem_image_of_mem _ hi
  unfold Q4Histogram.labels keyed gap slope totals
  rw [← LateResidues.regroup rows (keys b) h (domain b) cover (readAt (values b) z),
    mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  unfold keys
  rw [Function.comp_apply]
  cases unpack i with
  | inl g =>
    have e : (g.val:Base).val=g.val := ZMod.val_natCast_of_lt (by unfold RoundTie.P; omega)
    rw [addr,(Q4Labels.labels b z _).1,physical,prev,here,e,drift,mul_zero,mul_zero,add_zero]
  | inr j =>
    rw [addr,(Q4Labels.labels b z _).2,physical,drift]
    ring

/--
id: F6428
from: [I0804, F5878, F6427]
keywords: [sufficient condition, zero slope, support of histogram, dictionary weights]

No unused slot matters. Cancellation between nonzero weights
may suffice even if this simple support condition is unavailable.
-/
theorem supported (b : Book) (h : Lines)
    (a : ∀ i ∈ rows, h i≠0 → drift b (unpack i)=0) :
    slope b h=0 := by
  apply sum_eq_zero
  intro i hi
  by_cases e : h i=0
  · rw [e,zero_mul]
  rw [a i hi e,mul_zero]

/--
id: F6429
from: [I0804, F5878, F6428]
keywords: [label consistency, aggregate correction, all late histograms]

The original premise entails a zero aggregate for every histogram.
-/
theorem zero (b : Book) (h : Lines) (e : Stable b.gate b.ext) : slope b h=0 := by
  apply supported
  intro i _ _
  cases unpack i with
  | inl _ => rfl
  | inr j => rw [drift,(stable _ _).mp e,sub_self]

/--
id: F6430
from: [I0804, F5917, F6427, F6428]
keywords: [nonzero discrepancy, contributing slot, same key, selected label]

A nonzero gap needs a nonzero column and an actual contributing
slot whose label differs from the early totalization.
-/
theorem contributing (b : Book) (h : Lines) (z : E) (a : gap b h z≠0) :
    z≠0 ∧ ∃ i ∈ rows, h i≠0 ∧ ∃ j, unpack i=.inr j ∧
      label b.gate b.ext j≠atKey b.gate b.ext (key b.ext j) := by
  refine ⟨fun e => a (by rw [gap,e,zero_mul]),?_⟩
  by_contra! t
  apply a
  rw [gap,supported b h ?_,mul_zero]
  intro i hi e
  cases eq : unpack i with
  | inl _ => rfl
  | inr j => rw [drift,t i hi e j eq,sub_self]

def covered (v : Input) := ∀ i ∈ v.s, v.u i ∈ domain v.b

/--
id: F6431
from: [I0804, F1808, F5932]
keywords: [missing key, supported occurrence, two roots, arbitrary labels]

Three distinct full bin matches force support without any
condition on the physical labels or the label equation.
-/
theorem support (v : Input) (s : Finset E) (many : 2<s.card)
    (a : ∀ z ∈ s, ∃ h, Match v z h) : covered v := by
  intro i hi
  by_contra ne
  apply (not_le.mpr many)
  apply missed v.s v.u v.w (budget v).1 i hi s
  intro z hz
  obtain ⟨h,bin⟩ := a z hz
  rw [bin _ (mem_union_left _ (mem_image_of_mem _ hi)),LateResidues.pad,if_neg ne]

/--
id: F6432
from: [I0804, F1807, F1809, F6427]
keywords: [bin match, aggregate, canonical evaluation, physical column]

After support, the application polynomial is evaluated up to
precisely the aggregate gap. The weights may depend on z.
-/
theorem total (v : Input) (z : E) (h : Lines) (c : covered v) (b : Match v z h) :
    Q4Histogram.labels v.b h z=
      (message v.s v.u v.w (values v.b)).eval z+gap v.b h z := by
  rw [split]
  refine congrArg (·+_) ?_
  by_contra ne
  obtain ⟨x,hx,u⟩ := mismatch v.s v.u v.w (values v.b) (domain v.b) z (totals v.b h)
    (.inr ⟨c,Ne.symm ne⟩)
  exact u (sub_eq_zero.mpr (b x hx))

end
end Akita.Q4Delta
