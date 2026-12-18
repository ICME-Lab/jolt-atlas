import Akita.DenseProfile

/-! I0712. Concrete endpoint witnesses and dense controls. -/
namespace Akita.DenseExamples
open DenseProfile RatioBracket KeepPrice CeilingEnergy

/--
id: F5294
from: [I0712, F5292, O0373, E05033]
keywords: [dense correction, unique positive predecessor, 1024 changes]

The lower-scale control has a unique positive direction requiring
all 1024 changes.
-/
theorem low : hard 17072574 1024 := by
  apply expand ![255,3,766] ![4344970148,4362042722,4379115296]
    ![254,255,256] ![255,256,257]
  decide +kernel

/--
id: F5295
from: [I0712, F5292, O0373, E05076]
keywords: [high divisor, unique predecessor, 1023 changes]

In the old high band even a single retained position can be the limit.
-/
theorem high : hard 800000000 1023 := by
  apply expand ![512,510,1,1] ![204400000001,205200000001,205200000003,205199998973]
    ![255,256,256,256] ![256,257,257,256]
  decide +kernel

/--
id: F5296
from: [I0712, F5288, F5292, E05079]
keywords: [odd predecessor, upward tie, all changes, sharp example]

At the upper bound for odd predecessors, use negative inputs at
the lower boundary of each current cell.
-/
theorem odd : hard 67240189 1024 := by
  apply expand ![255,3,766] ![-17112628355,-17179868545,-17247108735]
    ![-254,-255,-256] ![-255,-256,-257]
  decide +kernel

/--
id: F5297
from: [I0712, F5288, F5292, E05079]
keywords: [even predecessor, positive inputs, all changes, sharp example]

For even predecessors the maximum is smaller and is attained
using the same multiplicities.
-/
theorem even : hard 67108860 1024 := by
  apply expand ![255,3,766] ![17079205124,17146313985,17213422846]
    ![254,255,256] ![255,256,257]
  decide +kernel

def possible (a : ℤ) :=
  0<a ∧ ∃ x h k : Row, (∀ i, |x i|≤2^62) ∧ test x h k 8192 a (a+1) ∧ forced x h 8192 a

/--
id: F5298
from: [I0712, F5288, F5293, F5296, F5297, E05079, E05085]
keywords: [greatest predecessor, parity threshold, forced changes, exact endpoints]

These are the largest positive predecessor scales at which every
entry can be forced to change, overall and with even parity.
-/
theorem endpoints :
    IsGreatest {a | possible a} 67240189 ∧
    IsGreatest {a | possible a ∧ a%2=0} 67108860 := by
  constructor
  · refine ⟨⟨by decide,full _ odd⟩,?_⟩
    rintro a ⟨ha,x,h,k,_,t,n⟩
    exact (ForcedBudget.necessary _ _ _ _ ha t n).1
  · refine ⟨⟨⟨by decide,full _ even⟩,by decide⟩,?_⟩
    rintro a ⟨⟨ha,x,h,k,_,t,n⟩,e⟩
    exact (ForcedBudget.necessary _ _ _ _ ha t n).2 e

end Akita.DenseExamples
