import Akita.PowerRows
import Akita.UnionTerminal
import Akita.Quotient

/-! I0349. Discharge parity before the digit reduction, then
mix the high-digit and channel inputs into one exponential weight. -/
namespace Akita.PowerTerminal
open Finset PowerRound Suffix
noncomputable section
variable {F I J C H G D : Type*} [Field F] [Fintype I] [Fintype J] [Fintype C]

def weight (A M P o v : F) := A*(M+2*(v-o))+P
def tailRow (W d : ℕ) (x t : F) := x*d-t*(1+d)/(W:F)

/--
id: F2435
from: [I0349, F2422, F2426, F2427, F2433, E02616]
keywords: [signed rounding, arbitrary channel mass, parity correction, virtual high digit]

A prebound parity scalar converts the twice-key projection to
centered numerators. A later high-digit read needs no more parity. -/
theorem correct (A z x t y : F) (W d : ℕ) (b n o : C → F) :
    (∑ c, A*b c*twice (n c) z (o c) d) + A*(∑ c, b c)*(bit d:F) +
      y*(x*d+t*upper W z d) =
    ((A*(∑ c, b c)+y*t/(W:F))*z + ∑ c, (2*A)*b c*(n c-o c*z)) +
      y*tailRow W d x t := by
  have h : (∑ c, A*b c*twice (n c) z (o c) d) + A*(∑ c, b c)*(bit d:F) =
      A*(∑ c, b c)*z + ∑ c, (2*A)*b c*(n c-o c*z) := by
    simp only [twice,mul_sum,sum_mul,← sum_add_distrib]
    exact sum_congr rfl fun c _ => by ring
  rw [h,upper,tailRow]
  ring

/--
id: F2436
from: [I0349, F0652, F2435, E02616]
keywords: [shared denominator, private scale elimination, value projection, attention output]

Project along the same channel point for V and output.
The earlier value lemma handles every causal mask via E. -/
theorem transfer (E : I → J → F) (V : J → C → F) (o : I → C → F)
    (b : C → F) (A x t : I → F) (d : I → ℕ) (W : ℕ) (y : F) :
    (∑ i, ∑ c, A i*b c*twice (∑ j, E i j*V j c) (∑ j, E i j) (o i c) (d i)) +
      (∑ i, A i*(∑ c, b c)*(bit (d i):F)) +
      y*(∑ i, (x i*d i+t i*upper W (∑ j, E i j) (d i))) =
    (∑ i, ∑ j, E i j*weight (A i) (∑ c, b c) (y*t i/(W:F))
      (∑ c, b c*o i c) (∑ c, b c*V j c)) + y*∑ i, tailRow W (d i) (x i) (t i) := by
  rw [← sum_add_distrib,mul_sum,← sum_add_distrib]
  simp_rw [correct]
  rw [sum_add_distrib,← mul_sum,Quotient.values E V o (fun i => 2*A i)
    (fun i => A i*(∑ c, b c)+y*t i/(W:F)) b]
  congr 1
  exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by unfold weight; ring

/--
id: F2437
from: [I0349, F1227, F2436, E02616]
keywords: [two claims, affine test, independent mixing, conditional loss]

A false corrected channel scalar or digit scalar cannot be
masked by the other at more than one fresh coefficient. -/
theorem risk [Fintype F] [DecidableEq F] (a b u v : F) (bad : a≠u ∨ b≠v)
    (s : Finset F) (ok : ∀ y ∈ s, a+y*b=u+y*v) : bound (Q F) 1 s := by
  refine EndpointRisk.project (a-u,b-v) ?_ s ?_
  · intro e
    exact bad.elim (fun k => k (sub_eq_zero.mp (congrArg Prod.fst e)))
      (fun k => k (sub_eq_zero.mp (congrArg Prod.snd e)))
  intro y hy
  simp only [TreeEndpoints.proj]
  linear_combination ok y hy

/--
id: F2438
from: [I0349, F1957, F2371, F2436, E02616]
keywords: [unit scale, linear attention, public output coefficient, value axis]

With the unit scale, the old projected value weight acts
linearly on V and o. Channel weights need not sum to one. -/
theorem unit (A M P o v : F) :
    weight A M P o v = AttentionRows.w A (A*(M-1)) P 1 o v ∧
    weight A M P o v = (A*M+P)+2*A*v-2*A*o := by
  unfold weight AttentionRows.w
  constructor <;> ring

variable [Fintype H] [Fintype G] [DecidableEq G] [Fintype D]

/--
id: F2439
from: [I0349, F1942, F2372, F2374, F2438, E02616]
keywords: [physical attention, public value mask, linear output read, QK contraction, disjoint slot]

At the common lookup endpoint only the physical query-key
term is a product of private factors when the stated masks are public.
All shifts, flags and the row reference stay as explicit reads. -/
theorem physical (g : H → G) (a b shift flag : H → I → I → F)
    (m base rho A M P o : H → I → F) (beta : F)
    (Q : H → I → D → F) (K : G → I → D → F) (V : G → I → F) :
    (∑ h, ∑ i, ∑ j, (a h i j*(m h i-Readback.dot (Q h i) (K (g h) j)-shift h i j) +
      b h i j*(base h i+beta*flag h i j+rho h i*
        weight (A h i) (M h i) (P h i) (o h i) (V (g h) j)))) =
    (∑ z, ∑ j, ∑ c, PhysicalKeys.column g (fun h i j => -a h i j) Q z j c*K z j c) +
    (∑ z, ∑ j, UnionTerminal.mixV g b (fun h i => rho h i*(2*A h i)) z j*V z j) +
    ∑ h, ∑ i, ((∑ j, a h i j)*m h i +
      (∑ j, b h i j)*(base h i+rho h i*(A h i*M h i+P h i-2*A h i*o h i)) +
      ∑ j, (-a h i j*shift h i j + b h i j*beta*flag h i j)) := by
  have k := UnionTerminal.unionRead g a b shift flag m base rho A
    (fun h i => A h i*(M h i-1)) P (fun _ _ => 1) o beta Q K V
  simp only [UnionTerminal.term,UnionTerminal.tailPart,mul_one,one_mul] at k
  simp_rw [fun A M P o v : F => (unit A M P o v).1]
  rw [k]
  congr 1
  exact sum_congr rfl fun h _ => sum_congr rfl fun i _ => by ring

end
end Akita.PowerTerminal
