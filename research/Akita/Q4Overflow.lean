import Akita.Q4Physical
import Akita.Q4Aux

/-! I0798. A change of count representation, independent of the
old reader. The first 25 columns keep their original meaning. -/
namespace Akita.Q4Overflow
open Q4Words Q4Field Q4Early Finset BitColumns
open scoped Q4Field
noncomputable section

abbrev SlotId := Fin 64
def below := planes.filter fun j => j.val<25
def above := planes.filter fun j => ¬j.val<25
def times (j : Col) := 2^(j.val-25)
def ordinary (s : Source) := ∑ j ∈ below, power j*s.ones j
def count (s : Source) := ∑ j ∈ above, times j*s.ones j
def live (s : Source) := univ.filter fun i : SlotId => i.val<count s
def chunk : ℕ := 2^25

/--
id: F6282
from: [I0798, F5920, F6276, E05634]
keywords: [frequency, total mass, upper seven columns, binary weight]

The header has a uniquely determined number of high chunks.
This accounts for the full contribution of all upper columns.
-/
theorem mass (s : Source) : ordinary s+chunk*count s=2^31 := by
  rw [ordinary,count,mul_sum,← s.mass]
  refine Eq.trans ?_ (sum_filter_add_sum_filter_not planes
    (fun j => j.val<25) (fun j => power j*s.ones j))
  refine congrArg (_ + ·) (sum_congr rfl fun j hj => ?_)
  have t := (mem_filter.mp hj).2
  rw [← mul_assoc,chunk,times,← pow_add,show 25+(j.val-25)=j.val by omega,power]

/--
id: F6283
from: [I0798, F6282]
keywords: [64 high slots, arbitrary multiplicity, saturated key, height]

The layout includes all 64 slots at the extreme. It also works
when the high product is empty.
-/
theorem fits (s : Source) : count s≤64 ∧ (live s).card=count s := by
  have q := mass s
  have t : count s≤64 := by unfold chunk at q; omega
  refine ⟨t,card_eq_of_equiv_fin ?_⟩
  exact ⟨fun i => ⟨i.val.val,(mem_filter.mp i.property).2⟩,
    fun i => ⟨⟨i.val,i.isLt.trans_le t⟩,mem_filter.mpr ⟨mem_univ _,i.isLt⟩⟩,
    fun _ => rfl,fun _ => rfl⟩

def allHigh (s : Source) (a : Addr → E) :=
  active above allCells a (bits s) power
def chunks (s : Source) (a : Addr → E) :=
  active above allCells a (bits s) times

/--
id: F6284
from: [I0798, F5547, F6282]
keywords: [exact compression, scaled multiset, high bit contributions, multiplicity]

The old high multiset is precisely 2^25 copies of a smaller
multiset, even before assuming the digits are Boolean.
-/
theorem compress (s : Source) (a : Addr → E) :
    allHigh s a=chunk • chunks s a := by
  rw [allHigh,chunks,active,active,smul_sum]
  apply sum_congr rfl
  intro j h
  have t := (mem_filter.mp h).2
  rw [smul_smul,chunk,times,← pow_add,show 25+(j.val-25)=j.val by omega,power]

/--
id: F6285
from: [I0798, F5547, F5922, F6283, F6284]
keywords: [exact active keys, overflow, complete signed source, typed addresses]

For every formally correct old histogram the high list fits,
with repeated keys allowed. No empirical distribution is used.
-/
theorem lossless (s : Source) (h : agree s) :
    (chunks s cell).card=count s ∧ count s≤64 ∧
    bag s=active below allCells cell (bits s) power+chunk • chunks s cell := by
  refine ⟨(BitColumns.join above allCells cell (bits s) times s.ones
    (fun j hj => h.1 j (mem_filter.mp hj).1) 0).1,(fits s).1,?_⟩
  rw [h.2,← compress,allHigh,active,active,active,below,above,sum_filter_add_sum_filter_not]

/--
id: F6286
from: [I0798, F5889, F6276, F6283]
keywords: [occupied columns, auxiliary capacity, linear product, zero byte overhead]

The wide part fits exactly. The last limb fits four upper narrow
columns. The extra 25 header bits per key fit one narrow column,
and the product uses at most 64 of the 65536 positions.
-/
theorem size :
    28*16*16384=7*1048576 ∧ 16*16384=4*65536 ∧
    64*25≤65536 ∧ 64≤65536 ∧ 25+7=32 ∧ 28*16*16384+10*16384=7503872 ∧
    25+1+1+1+4=32 ∧ 2*1048576≤2^31 := by decide

end
end Akita.Q4Overflow
