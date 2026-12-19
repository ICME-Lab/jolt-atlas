import Akita.Q4PairWork
import Akita.Q4System

/-! I0803. Audit both uses of the tree prices. A schedule sum
does not identify the address that owns each failure. -/
namespace Akita.Q4Ledger
open Q4System Q4Trees

def roots := max (price 1 29) (max (price 6 16+5) (price 6 20+5))+
  max (fee 28) (max (fee 27) (fee 25))
def trees := 2*price 1 29+(price 6 16+5)+(price 6 20+5)+3*fee 28+fee 27+fee 25
def plain (v : Mode) := 1+(19+29*2+1)+(5+22*2+1)+(2+3)+(1+18*2)+1+
  (2+2+28*2+1)+(27+20+1+42+1)+(18+51+1)+60+8+
  match v with | .head => 0 | .revised => 14+1
def completion (v : Mode) := 128+232+trees+plain v

/--
id: F6425
from: [I0803, F5909, F6201, F6240, F6342, F6401]
keywords: [first disputed root, nine trees, cost ledger, application numerator]

Taking the maximum inside each family and using the successful
guard numerators gives exactly the costs used by Q4System.
-/
theorem application (v : Mode) :
    roots=1657 ∧ trees=6522 ∧ loss v=2^31+971571199+roots+plain v := by
  obtain ⟨a,b,c,d,e,f⟩ := depths
  unfold roots trees
  rw [a,b,c,d,e,f]
  cases v <;> decide

/--
id: F6426
from: [I0803, F6410, F6415, F6416, F6417, F6425]
keywords: [all descents, guarded completion, verifier debit, local attribution]

Counting every tree separately and using the two local ceilings
fits the completion allowance in either mode. This arithmetic
requires separate attribution before use as a probability bound.
-/
theorem debit (v : Mode) :
    completion .head=7344 ∧ completion .revised=7359 ∧ completion v≤7359 := by
  unfold completion
  rw [(application v).2.1]
  cases v <;> decide

end Akita.Q4Ledger
