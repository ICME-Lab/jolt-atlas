import Akita.Q4Bits

/-! I0792. The prefix product cube skips three of eight channel
blocks and 55 of 128 stages. -/
namespace Akita.Q4Index
open Q4Scatter Q4Sheet Q4Raw Q4Field Q4Pairing Q4Bits Q4Prefix RowCheck Suffix
open scoped Q4Field
noncomputable section

abbrev Point := V E 29
abbrev Cell := Place × Channel
def serial (t : Cell) :=
  2^9*(2^10*(2^3*t.1.1.val+t.2.val/512)+t.1.2.val)+t.2.val%512
def pos (t : Cell) : Row 29 := bits 29 (serial t)
def lane (x : Point) := head 9 20 x
def time (x : Point) := head 10 10 (tail 9 20 x)
def upper (x : Point) := head 3 7 (tail 10 10 (tail 9 20 x))
def stage (x : Point) := tail 3 7 (tail 10 10 (tail 9 20 x))
def channel (x : Point) : V E 12 := Fin.append (lane x) (upper x)
def probe (x : Point) : Probe :=
  ⟨fun t => wt (time x) t.val,fun i => wt (channel x) i.val,wt (stage x)⟩

/--
id: F6164
from: [I0792, F6050, F6160]
keywords: [prefix product, low lane, split channel, injection, padding]

All 73 times 1024 times 2560 positions have unique locations
within a 29-bit address. This only concerns logical coordinates.
-/
theorem injective : Function.Injective pos := by
  intro a b eq
  have h (x : Cell) : serial x<2^29 := by unfold serial; norm_num; omega
  have e := distinguish _ _ (h a) (h b) (congrFun eq)
  unfold serial at e
  norm_num at e
  exact Prod.ext (Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))) (Fin.ext (by omega))

/--
id: F6165
from: [I0792, F6160, F6163]
keywords: [channel splitting, 512 lanes, five planes, concatenation]

The two pieces of channel indices remain in their original
order when the time coordinates are omitted.
-/
theorem coord (x : Point) (i : Channel) :
    wt (channel x) i.val=wt (lane x) (i.val%512)*wt (upper x) (i.val/512) := by
  have lo : head 9 3 (channel x)=lane x := by funext j; exact Fin.append_left _ _ _
  have hi : tail 9 3 (channel x)=upper x := by funext j; exact Fin.append_right _ _ _
  have eq := Q4Bits.cut (n:=9) (m:=3) (channel x) (i.val/512) (i.val%512)
    (by norm_num; omega)
  rwa [lo,hi,show 2^9*(i.val/512)+i.val%512=i.val by norm_num; omega] at eq

/--
id: F6166
from: [I0792, F6155, F6160, F6165]
keywords: [29-round prefix, virtual channel, equality weights, 9 plus 10 plus 3 plus 7]

The exact order in prefix.rs yields the read coefficient
which enters the three deferred row terms.
-/
theorem weight (x : Point) (u : Place) (i : Channel) :
    eqWeight x (pos (u,i))=Q4Pairing.read (probe x) u i := by
  change wt x (2^9*(2^10*(2^3*u.1.val+i.val/512)+u.2.val)+i.val%512)=_
  rw [Q4Bits.cut (n:=9) (m:=20) _ _ _ (by norm_num; omega),
    Q4Bits.cut (n:=10) (m:=10) _ _ _ u.2.isLt,
    Q4Bits.cut (n:=3) (m:=7) _ _ _ (by norm_num; omega)]
  simp only [Q4Pairing.read,axis,probe,coord,lane,time,upper,stage]
  ring

/--
id: F6167
from: [I0792, F6143, F6160]
keywords: [row probe, seed, selector axis, 10 plus 7]

Both 17-coordinate points use the time index in the low bits.
-/
theorem row (x : Q4Cubic.Point) (u : Place) :
    eqWeight x (Q4Stage.position u)=wt (head 10 7 x) u.2.val*wt (tail 10 7 x) u.1.val :=
  Q4Bits.cut (n:=10) (m:=7) x u.1.val u.2.val u.2.isLt

end
end Akita.Q4Index
