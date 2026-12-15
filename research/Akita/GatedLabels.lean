import Akita.MarkerResidues
import Akita.AffineLookup
import Akita.FiberCover

/-! I0326. Residual-side labels with a sparse direction and one
public marker count use one late affine table. -/
namespace Akita.GatedLabels
open Finset LateResidues AffineLookup MarkerResidues
noncomputable section
variable {I F : Type*} [Field F] {p : ℕ}

def gated (w g : I → F) (i : I) := w i*g i
def unitDir (I F : Type*) [One F] (_ : Unit) (_ : I) : F := 1
def mulWeight (w g : I → F) (r : Unit → F) :=
  DirectBins.column (gated w g) r (unitDir I F)

/--
id: F2303
from: [I0326, E02537]
keywords: [weight direction, gate, affine table, unit mask]

Every occurrence has coefficient one on the fresh affine challenge.
-/
theorem weight (w g : I → F) (r : Unit → F) (i : I) :
    mulWeight w g r i = w i*g i + r () := by
  simp [mulWeight,DirectBins.column,DirectBins.fold,gated,unitDir]

/--
id: F2304
from: [I0326, F2303, E02537]
keywords: [gate, residual endpoint, packed lookup, linear read, virtual key]

Once the two fraction endpoint coefficients are fixed, the address
side needs only the combined offset and the gate under new weights.
-/
theorem terminal (A B D start κ tag w g r : F) :
    A*(D-start+κ*tag)+B*(w*g+r) =
      A*D+B*r + A*(κ*tag-start) + (B*w)*g := by ring

variable [DecidableEq F]

def columns (m : F) (e : F → F) (label : Bool) (x : F) : F :=
  if label then e x else if x=m then 1 else 0

/--
id: F2305
from: [I0326, F2303, E02537, E02538]
keywords: [zero plateau, unweighted count, histogram, signed digit]

For a suppressed residual bin use just its unweighted multiplicity.
It may be bound before the affine projection.
-/
theorem counts (s : Finset I) (k w g : I → F) (r : Unit → F) (x : F)
    (off : ∀ i ∈ s, k i=x → g i=0) :
    bins s k (mulWeight w g r) x = r () * mass s k x := by
  calc
    _ = ∑ _ ∈ fiber s k x, r () := by
      apply sum_congr rfl
      intro i hi
      obtain ⟨hi,hk⟩ := mem_filter.mp hi
      simp [weight,off i hi hk]
    _ = _ := by simp [mass,mul_comm]

/--
id: F2306
from: [I0326, F2299, E02537]
keywords: [marker count, indicator, unit weight, integer lift]

The indicator column under the unit direction counts all marker
keys as an integer strictly below the characteristic.
-/
theorem marked [CharP F p] (s : Finset I) (k : I → F) (m : F) (e : F → F)
    (H : ℕ) (small : s.card < p) (sh : H < p)
    (eq : (H:F)=read s k (unitDir I F ()) (columns m e false)) :
    (fiber s k m).card = H := by
  have h : ((fiber s k m).card:F) = H := by
    simpa [AffineLookup.read,DirectBins.dot,columns,unitDir,fiber] using eq.symm
  exact CharP.natCast_injOn_Iio F p (lt_of_le_of_lt (card_filter_le _ _) small) sh h

/--
id: F2307
from: [I0326, E02537]
keywords: [gated weight, nonlinear label, exact suppression, projected sum]

On correctly typed keys, removing weights on cells with zero
label leaves the required application expression unchanged.
-/
theorem keep (s : Finset I) (k w g y : I → F) (m : F) (e : F → F)
    (ok : ∀ i ∈ s, g i*e (k i) = y i) :
    read s k (gated w g) (columns m e true) = ∑ i ∈ s, w i*y i := by
  apply sum_congr rfl
  intro i hi
  rw [← ok i hi]
  change e (k i)*(w i*g i) = _
  ring

/--
id: F2308
from: [I0326, F1967, F2302, F2306, F2307, E02537]
keywords: [gated residual, marker, two poles, adaptive histogram, projected output]

An incorrect membership, marker mass or weighted output is detected
with the same affine and two-pole loss. The output may be justified
only after the membership and count are known.
-/
theorem risk [CharP F p] [Fintype F] (s : Finset I) (D : Finset F) (k w g y : I → F)
    (m : F) (e : F → F) (H : ℕ) (small : s.card < p) (sh : H < p)
    (correct : admitted s k D m H → ∀ i ∈ s, g i*e (k i) = y i)
    (v : Bool → F) (u : Bool → Unit → F) (known : u false ()=H)
    (bad : ¬(admitted s k D m H ∧ v true = ∑ i ∈ s, w i*y i))
    (c : (Unit → F) → F → F) (a : Finset ((Unit → F) × F × F))
    (table : ∀ z ∈ a, ∀ j, DirectBins.fold z.1 (v j) (u j) =
      DirectBins.dot D (c z.1) (columns m e j))
    (poles : ∀ z ∈ a,
       ColumnLookup.passes s k (mulWeight w g z.1) D (c z.1) z.2.1 ∧
       ColumnLookup.passes s k (mulWeight w g z.1) D (c z.1) z.2.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F)
      (Suffix.Q F + (s.card+D.card-1)*(s.card+D.card-1)) a := by
  refine AffineLookup.risk s D k (gated w g) (unitDir I F) () (by intros; rfl)
    small (columns m e) v u ?_ c a table poles
  by_contra! h
  have eq := (h.2 false).2 ()
  rw [known] at eq
  have ok : admitted s k D m H := ⟨h.1,marked s k m e H small sh eq⟩
  exact bad ⟨ok,(h.2 true).1.trans (keep _ _ _ _ _ _ _ (correct ok))⟩

end
end Akita.GatedLabels
