import Akita.Q4Grid
import Mathlib.Data.Nat.Bitwise

/-! I0796. Transpose both phases onto physical source channels.
The sign in the reader refers to the source half. -/
namespace Akita.Q4Partner
open Q4Field Q4Packing Q4Linear Q4Head Finset
open scoped Q4Field
noncomputable section

/--
id: F6252
from: [I0796, F5496, F5864]
keywords: [partner, rotary, half channel, XOR, physical chunks]

Toggling bit six preserves the enclosing tile and selects
the partner channel of the integer specification.
-/
theorem address (b : Chunk) (k : Channel) :
    (loc b k).val ^^^ 64=(loc b (mate k)).val := by
  let x := (loc b k).val
  have lo : (x ^^^ 64)%64=x%64 := by
    change (x ^^^ 64)%2^6=_
    rw [Nat.xor_mod_two_pow,show 64%2^6=0 by decide,Nat.xor_zero]
  have hi : (x ^^^ 64)/128=x/128 := by
    change (x ^^^ 64)/2^7=_
    rw [Nat.xor_div_two_pow,show 64/2^7=0 by decide,Nat.xor_zero]
  have md : (x ^^^ 64)/64%2=(x/64+1)%2 := by
    change (x ^^^ 64)/2^6%2=_
    rw [Nat.xor_div_two_pow,Nat.xor_mod_two_eq]
  change x ^^^ 64=128*b.val+(k.val+64)%128
  have e : x=128*b.val+k.val := rfl
  omega

/--
id: F6253
from: [I0796, F6252, F5864]
keywords: [rotation, source sign, paired channels, involution]

Changing to the opposite output reverses the half and
preserves the registered phase index.
-/
theorem swap (k : Channel) :
    mate (mate k)=k ∧ index (mate k)=index k ∧
    ((mate k).val<64 ↔ ¬k.val<64) := by
  unfold mate index
  exact ⟨Fin.ext (by dsimp; omega),Fin.ext (by dsimp; omega),by dsimp; omega⟩

def exchange : Channel ≃ Channel := ⟨mate,mate,fun i => (swap i).1,fun i => (swap i).1⟩
def side (k : Channel) : E := if k.val<64 then 1 else -1
def weight (r : Phase) (w : Channel → E) (k : Channel) :=
  (r.gain k:E)*(w k*(r.cosine (index k):E)+side k*w (mate k)*(r.sine (index k):E))

/--
id: F6254
from: [I0796, F5496, F5864, F6253]
keywords: [transpose, phase projection, integer rotation, source gain]

The registered gain on the input channel multiplies both
terms. The source coefficient uses plus below 64 and minus
above, including when the two gains differ.
-/
theorem transpose (r : Phase) (x : Q4Head.Head) (w : Channel → E) :
    (∑ i, w i*(numerator r x i:E))=∑ i, weight r w i*(x i:E) := by
  simp only [numerator,Int.cast_add,Int.cast_mul,mul_add,sum_add_distrib]
  rw [← Equiv.sum_comp exchange (fun i => w i*((r.f i:E)*(x (mate i):E))),← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  change w i*((r.g i:E)*(x i:E))+w (mate i)*((r.f (mate i):E)*(x (mate (mate i)):E))=_
  obtain ⟨a,b,h⟩ := swap i
  rw [Phase.g,Phase.f,a,b]
  by_cases t : i.val<64
  · simp only [h,t,not_true_eq_false,if_false,if_true,weight,side,Int.cast_mul,Int.cast_one]
    ring
  simp only [h,t,not_false_eq_true,if_true,if_false,weight,side,Int.cast_mul,
    Int.cast_neg,Int.cast_one]
  ring

end
end Akita.Q4Partner
