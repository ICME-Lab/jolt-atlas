import Akita.Q4SheetPrice

/-! I0806. The last three posted row values select two signed
height charges and one unsigned low digit at the same point. -/
namespace Akita.Q4ChannelPrice
open Q4Field Q4Packing Q4Linear Q4Low Q4Charge Q4Sheet
  Q4SheetPrice Q4Remit Q4Cubic Q4Formula Finset
open Q4WordPlane (Prices k)
open Q4Height (Five H channel)
open scoped Q4Field
noncomputable section
variable (r : Prices) (p : Q4Prefix.Probe) (q : Point) (w : Words) (s : Stage)
  (δ : Q4Raw.Edits)

def scale (j : Five) := Q4WordPlane.plane r (3069+(5*s.val+j.val))+
  Q4WordPlane.plane r (3434+(5*s.val+j.val))
def hi (i : H) := Q4Pairing.high (Q4Wide.reads r) (s,0) i
def combined (i : H) := w 29*p.coord i+w 30*hi r s i
def factor (a : E) (j : Five) := a*layer q s*scale r s j
def low (j : Five) : Plane := ⟨365+(5*s.val+j.val),by omega⟩

def direct (j : Five) :=
  Q4Axes.flat (n:=1) (fun _ => Q4Height.plane s j) (time q)
    (fun i => p.coord (channel (j,i))) (fun _ => w 29*layer q s)
def shared := Q4Axes.flat (Q4Height.plane s) (time q) (k r true) (factor r q s (w 30))
def lower := Q4Axes.flat (low s) (time q) (k r true) (factor r q s (w 31))
def upper := (∑ j, Q4Grid.grid (direct p q w s j))+Q4Grid.grid (shared r q w s)
def edits := ∑ i, ∑ j, combined r p w s j*layer q s*time q i*(δ s.val i.val j:E)
def entry : Entry :=
  (-edits r p q w s δ,upper r p q w s)+unsigned (lower r q w s)

/--
id: F6493
from: [I0806, F6477, F6479]
keywords: [scale plane, two word charges, 512 channels, lane mask]

The two charges on a channel share the same low mask,
including when the scale coefficient itself vanishes.
-/
theorem tile (j : Five) (l : Lane) :
    hi r s (channel (j,l))=scale r s j*k r true l := by
  obtain ⟨_,_,e,f⟩ := Q4Wide.address 3069 s j 0 l
  simp only [hi,Q4Pairing.high,Q4Wide.reads,Q4Wide.profile,e,f,scale]
  ring

variable (x : Q4Raw.Raw)
/--
id: F6494
from: [I0806, F6015, F6259, F6477]
keywords: [low digit, unsigned, channel address, same raw trace]

The low digit uses plane 365 plus the stage and channel offset.
-/
theorem digit (i : Pos) (j : Five) (l : Lane) :
    Q4Direct.atWord x (low s j).val i l=
      (Q4Bank.lo x (s,i) (channel (j,l)):E) := by
  obtain ⟨_,_,e,f⟩ := Q4Wide.address 3069 s j 0 l
  have b := congrArg inc (Q4Raw.rep x (low s j).val i.val (channel (j,l)).val).1
  rw [map_intCast] at b
  have g : Q4Raw.idx l.val=l := Fin.ext (Nat.mod_eq_of_lt l.isLt)
  rw [Q4Bank.lo,Q4Bank.block,f]
  refine Eq.trans ?_ b.symm
  simp only [Q4Direct.atWord,Q4Raw.word,Q4Raw.signed,e,g]

/--
id: F6495
from: [I0806, F6246, F6247, F6375, F6493]
keywords: [two grid profiles, 2560 channels, dual read, signed height]

Before adding edits the five individual masks and the one
shared mask contract against a single combined height price.
-/
theorem signedRead :
    pay (source x) (upper r p q w s)=∑ i, ∑ j, weight q (s,i)*
      combined r p w s j*source x (Q4Height.cell s i j) := by
  rw [upper,Q4Linear.append,collect]
  simp only [direct,shared,Q4Axes.uniform,Fin.sum_univ_one,← sum_add_distrib]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [← Equiv.sum_comp channel,Fintype.sum_prod_type]
  refine sum_congr rfl fun j _ => sum_congr rfl fun l _ => ?_
  simp only [combined,tile,Q4Height.cell,Equiv.symm_apply_apply,weight,factor]
  ring

/--
id: F6496
from: [I0806, F6487, F6493, F6494]
keywords: [unsigned low grid, row channel, actual tag 31, bias]

The unsigned grid contributes the low digit with the
same scale pair as the second height price.
-/
theorem lowRead :
    part x (unsigned (lower r q w s))= -(∑ i, ∑ j, weight q (s,i)*
      (w 31*hi r s j)*(Q4Bank.lo x (s,i) j:E)) := by
  rw [lower,gridRead,sum_comm]
  refine congrArg Neg.neg (sum_congr rfl fun i _ => ?_)
  rw [← Equiv.sum_comp channel,Fintype.sum_prod_type]
  refine sum_congr rfl fun j _ => sum_congr rfl fun l _ => ?_
  rw [digit,tile,weight,factor]
  ring

/--
id: F6497
from: [I0806, F6259, F6261, F6483, F6495, F6496]
keywords: [all three channel tags, sparse height edits, one stage, low word]

Each edit is applied to the combined height coefficient only.
The low word is unaffected.
-/
theorem stage :
    part x (entry r p q w s δ)= -(∑ i, weight q (s,i)*Q4Unpack.tail w
      (∑ j, p.coord j*(Q4Raw.height x δ s.val i.val j:E))
      (∑ j, hi r s j*(Q4Raw.height x δ s.val i.val j:E))
      (∑ j, hi r s j*(Q4Bank.lo x (s,i) j:E))) := by
  rw [entry,plus,lowRead,part,Q4Payable.due]
  simp only [edits,signedRead,Q4Unpack.tail,mul_sum]
  rw [show ∀ a b c : E, -a-b+ -c= -(a+b+c) from fun _ _ _ => by ring]
  refine congrArg Neg.neg ?_
  simp only [← sum_add_distrib,mul_sum]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  rw [Q4Height.entry,combined,weight]
  ring

end
end Akita.Q4ChannelPrice
