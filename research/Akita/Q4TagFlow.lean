import Akita.Q4ForestCost

/-! I0820. Fixed blocks of tags are single responses. -/
namespace Akita.Q4TagFlow
open Q4Field Q4Program Q4Question Q4LocalTests Q4Bilinear Suffix RowCheck
open scoped Q4Field
noncomputable section

variable {W A I J : Type} {b : Book} {w : W} {n d : ℕ}
def single [Fintype A] (d : ℕ) (c : W → Prop) (p : W → A → Prop) :
    Flow W A [draw A d] := ask d c p .stop

/--
id: F6899
from: [I0820, F6875, F6877]
keywords: [complete response, one question, retained coordinate]

A one-move readout is the same response as the book entry.
-/
theorem read [Fintype A] {c : W → Prop} {p : W → A → Prop} {x : A}
    (r : Gives b w (single d c p) x) : Seen b d (c w) (p w) x := by
  obtain ⟨a,t,q⟩ := asked r
  change x=a at q
  exact q.symm ▸ t

def tags (g : W → E) (v : W → V E n) :=
  single 1 (fun w => g w=0 ∧ v w=0) (fun w a => g w+AffineBatch.form (v w) a=0)

/--
id: F6900
from: [I0820, F6510, F6899]
keywords: [affine batch, incoming scalar, vector response]

Each label applies to one already fixed difference.
-/
theorem affine {g : W → E} {v : W → V E n} {x : V E n}
    (r : Gives b w (tags g v) x) :
    Seen b 1 (g w=0 ∧ v w=0) (fun a => g w+AffineBatch.form (v w) a=0) x :=
  read r

def quad (a d e : W → E) :=
  single 2 (fun w => a w=0 ∧ d w=0 ∧ e w=0) (fun w t => a w+t*(d w+t*e w)=0)

/--
id: F6901
from: [I0820, F6542, F6899]
keywords: [quadratic residual, scalar question, chronological prefix]

The three quadratic coefficients are fixed at the draw.
-/
theorem quadratic {a d e : W → E} {x : E} (r : Gives b w (quad a d e) x) :
    Quad b (a w) (d w) (e w) x := read r

variable [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J]
def rectangle (g : W → E) (e : W → I → J → E) :=
  single 2 (fun w => g w=0 ∧ ∀ i j, e w i j=0) (fun w a => g w+mix (e w) a=0)

/--
id: F6902
from: [I0820, F6540, F6899]
keywords: [rectangle, two vectors, joint question]

Both vectors are part of the same reply at this stage.
-/
theorem rect {g : W → E} {e : W → I → J → E} {x : Coins I J E}
    (r : Gives b w (rectangle g e) x) : Rectangle b (g w) (e w) x := read r

abbrev Answer (I : Type) (n : ℕ) := V E n × (I → E)
def probe (g : W → E) (e : W → I → Row n → E) :=
  single (n+1) (fun w => g w=0 ∧ ∀ i j, e w i j=0)
    (fun w (a : Answer I n) => Q4Projection.mix (fun _ => g w) (e w) a.1 a.2=0)

/--
id: F6903
from: [I0820, F6541, F6899]
keywords: [common probe, multilinear coordinates, joint question]

The labels and point are sampled after the offset and tables.
-/
theorem joint {g : W → E} {e : W → I → Row n → E} {x : Answer I n}
    (r : Gives b w (probe g e) x) : Probe b (g w) (e w) x := read r

end
end Akita.Q4TagFlow
