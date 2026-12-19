import Akita.Q4OpenRead

/-! I0822. Build a public extra charge from a count header and two
posted endpoints alone. The count leaves and bit reconstructions
see no virtual word, even at arbitrary input arrays. -/
namespace Akita.Q4PublicProbe
open Q4Field Q4Words Q4Raw Q4Store Q4LastTag Q4RangeDirect Q4Payable
  Q4Remit Q4ForestCost EntryPrices RowCheck Suffix
open scoped Q4Field
noncomputable section

structure Header where
  ones : Col → ℕ
  capacity : ∀ j, ones j≤1114112
  mass : ∑ j, power j*ones j=2^31

def blank (h : Header) : Source := ⟨0,0,h.ones,h.capacity,h.mass⟩
def publicRows (h : Header) (r : Q4RangeFlow.Out 2) (x : Raw) :=
  Q4RangeDirect.rows (put (blank h) x) (Q4Raw.ext x) r
def increment (h : Header) (r : Q4RangeFlow.Out 2) (z : Fresh) (x : Raw) :=
  AffineBatch.form (fun i => project (publicRows h r x i) z.1) z.2
def write (h : Header) (r : Q4RangeFlow.Out 2) (e : Entry) (z : Fresh) :=
  e+Q4Affine.sample (increment h r z)

variable (h : Header) (r : Q4RangeFlow.Out 2) (e : Entry) (z : Fresh)

/--
id: F6962
from: [I0822, F6351, F6362, F6918]
keywords: [private word erasure, public count header, raw signed cells, active digit lines]

Equality of header counts and raw bit access suffices for all
35 rows. The word function is unrestricted.
-/
theorem independent (v : Source) (x : Raw) (o : v.ones=h.ones) (u : v.bit=get x) :
    publicRows h r x=Q4RangeDirect.rows v (Q4Raw.ext x) r := by
  rcases v with ⟨word,bit,ones,cap,mass⟩
  change ones=h.ones at o
  change bit=get x at u
  subst ones bit
  funext i y
  cases i with
  | inl j =>
    have a : Q4NewLeaf.leaf (put (blank h) x) r.r=
        Q4NewLeaf.leaf ⟨word,get x,h.ones,cap,mass⟩ r.r := by
      funext s
      rcases s with ⟨b,l,v|v⟩ <;> rfl
    rw [publicRows,Q4RangeDirect.rows,Q4RangeDirect.rows,digit,digit,a]
  | inr j =>
    rcases j with l|l <;> rfl

/--
id: F6963
from: [I0822, F6345, F6347, F6349, F6359, F6361, F6962]
keywords: [public probe, one affine row, arbitrary signed array, physical positions]

Every entry is an affine function of the raw signed table.
-/
theorem each (i : Family) (y : Row 14) : Fits (fun x => publicRows h r x i y) := by
  cases i with
  | inl j =>
    exact (basic.1 _).minus (Q4Payable.probe (fun x =>
      Q4NewLeaf.leaf (put (blank h) x) r.r ∘ Q4Inventory.label j ∘ Q4Interval.nat)
      (cx r.c j) (fun _ => Q4Prices.revised _ _ _))
  | inr j => exact Q4Prices.reconstruction _ _ _

/--
id: F6964
from: [I0822, F6349, F6350, F6617, F6963]
keywords: [public increment, basis samples, pure signed coefficient]

A single entry computed without the private candidate evaluates
to the entire projected increment at every signed table.
-/
theorem sampled (x : Raw) :
    part x (Q4Affine.sample (increment h r z))=increment h r z x := by
  apply (Q4Affine.recover _).2.mp _ x
  exact Q4Payable.weighted (fun x i => project (publicRows h r x i) z.1) z.2
    (fun i => Q4Payable.probe (fun x => publicRows h r x i) _ (each h r i))

/--
id: F6965
from: [I0822, F6482, F6918, F6962, F6964]
keywords: [two delayed digits, single charge, arbitrary prior, no table assumptions]

The updated public entry equals the probe test at the selected
array even when all prior virtual-claim interpretations are unused.
-/
theorem exactValue (v : Source) (x : Raw) (o : v.ones=h.ones) (u : v.bit=get x) :
    part x (write h r e z)=endValue v (Q4Raw.ext x) r (part x e) z := by
  rw [write,Q4Charge.plus,sampled,increment,independent h r v x o u]
  rfl

end
end Akita.Q4PublicProbe
