import Akita.SharedHistogram
import Akita.AttentionRows

/-! I0338. Transpose the two global direct-gap endpoints on physical
key and value heads. The head map retains the slot. -/
namespace Akita.UnionTerminal
open Finset PhysicalKeys Readback
noncomputable section
variable {F H G I D : Type*} [Field F] [Fintype I]

def term (a b m score shift flag base beta rho A U P S o V : F) :=
  a*(m-score-shift) + b*(base+beta*flag+rho*AttentionRows.w A U P S o V)

def tailPart (a b shift flag : I → F) (m base beta rho A U P S o : F) :=
  (∑ j, a j)*m + (∑ j, b j)*(base+rho*(S*(A*(1-2*o)+U)+P)) +
    ∑ j, (-a j*shift j + b j*beta*flag j)

/--
id: F2371
from: [I0338, F1957, E02585]
keywords: [shared occurrence, terminal coefficients, direct gap, private scale]

Extract the slot-weighted physical value term without distributing
the row scale through an interpolation. All displacements stay explicit.
-/
theorem row (a b shift flag score V : I → F) (m base beta rho A U P S o : F) :
    (∑ j, term (a j) (b j) m (score j) (shift j) (flag j) base beta rho A U P S o (V j)) =
    (∑ j, -a j*score j) + (∑ j, b j*(rho*(2*A*S))*V j) +
      tailPart a b shift flag m base beta rho A U P S o := by
  unfold tailPart
  simp only [sum_mul,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by unfold term AttentionRows.w; ring

variable [Fintype H] [Fintype G] [DecidableEq G]

def mixV (g : H → G) (b : H → I → I → F) (r : H → I → F) (z : G) (j : I) :=
  column g b (fun h i (_ : Unit) => r h i) z j ()

/--
id: F2372
from: [I0338, F1942, E02585]
keywords: [GQA, physical value, joint slot, compressed head, transpose]

One projected value per physical head and position suffices
when the value vector is shared by the contributing heads.
-/
theorem values (g : H → G) (b : H → I → I → F) (r : H → I → F) (V : G → I → F) :
    (∑ h, ∑ i, ∑ j, b h i j*r h i*V (g h) j) =
    ∑ z, ∑ j, mixV g b r z j * V z j := by
  simpa [Readback.dot,mixV,mul_assoc] using physical g b
    (fun h i (_ : Unit) => r h i) (fun z j _ => V z j)

/--
id: F2373
from: [I0338, F1943, F2372, E02585]
keywords: [physical value endpoint, row scale, linear read, slot axis]

At the joint value endpoint a single linear read of the row
factor suffices, regardless of the number of slots.
-/
theorem back (g : H → G) (b : H → I → I → F) (r : H → I → F) (u : G → F) (v : I → F) :
    (∑ z, ∑ j, mixV g b r z j*(u z*v j)) =
    ∑ h, ∑ i, u (g h)*(∑ j, b h i j*v j)*r h i := by
  simpa [Readback.dot,mixV] using endpoint g b
    (fun h i (_ : Unit) => r h i) u v (fun _ => 1)

variable [Fintype D]

/--
id: F2374
from: [I0338, F1942, F2371, F2372, E02585]
keywords: [global histogram, authenticated terminal, shared slot axis, physical contractions]

The common endpoint reduces to a physical QK contraction, a projected
V contraction and a row expression. Weights, masks and positions
are the actual Boolean coefficients, including all slot factors.
-/
theorem unionRead (g : H → G) (a b shift flag : H → I → I → F)
    (m base rho A U P S o : H → I → F) (beta : F)
    (Q : H → I → D → F) (K : G → I → D → F) (V : G → I → F) :
    (∑ h, ∑ i, ∑ j, term (a h i j) (b h i j) (m h i) (dot (Q h i) (K (g h) j))
      (shift h i j) (flag h i j) (base h i) beta (rho h i) (A h i) (U h i)
      (P h i) (S h i) (o h i) (V (g h) j)) =
    (∑ z, ∑ j, ∑ c, column g (fun h i j => -a h i j) Q z j c*K z j c) +
    (∑ z, ∑ j, mixV g b (fun h i => rho h i*(2*A h i*S h i)) z j*V z j) +
    ∑ h, ∑ i, tailPart (a h i) (b h i) (shift h i) (flag h i) (m h i)
      (base h i) beta (rho h i) (A h i) (U h i) (P h i) (S h i) (o h i) := by
  rw [← physical,← values]
  rw [← sum_add_distrib,← sum_add_distrib]
  refine sum_congr rfl fun h _ => ?_
  rw [← sum_add_distrib,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  exact row _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

end
end Akita.UnionTerminal
