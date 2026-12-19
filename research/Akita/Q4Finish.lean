import Akita.Q4Height

/-! I0796. Merge the terminal grids, unstructured plane terms and
rotary families. Upstream producers still determine their parameters. -/
namespace Akita.Q4Finish
open Q4Field Q4Linear Q4Low Q4Grid Q4Signed Q4Tape Finset Suffix EntryPrices
open scoped Q4Field
noncomputable section

structure PlaneData where
  nr : ℕ
  ns : ℕ
  nb : ℕ
  r : Fin nr → Rank
  s : Fin ns → Cell × E
  b : Fin nb → Band

structure File where
  tiles : Fin 2048 → PlaneData
  n : ℕ
  g : Fin n → Grid
  y : Q4Phases.Table

variable (d : PlaneData) (u : Mask)
def localWeight : Coef :=
  (∑ i, rank (d.r i))+(∑ i, sparse (d.s i).1 (d.s i).2)+(∑ i, band (d.b i))
def sparseAt (i : Cell) (a : E) := u.time i.2.1*u.col i.2.2*a
def bracket :=
  (∑ i, Q4Linear.dot (d.r i).t u.time*Q4Linear.dot (d.r i).c u.col)+
  (∑ i, sparseAt u (d.s i).1 (d.s i).2)+
  (∑ i, shared u (d.b i)*partialDot u (d.b i))
def located (p : Plane) :=
  (∀ i, (d.r i).p=p) ∧ (∀ i, (d.s i).1.1=p) ∧ (∀ i, (d.b i).p=p)

/--
id: F6263
from: [I0796, F6243, F6244, F6246, F6247, F6251]
keywords: [rank terms, sparse terms, bands, plane tag, linear.rs]

The common plane coefficient can be applied after summing all
three lists. The destination address is used for a band.
-/
theorem plane (p : Plane) (h : located d p) :
    pay (mask u) (localWeight d)=bracket d u*u.plane p := by
  obtain ⟨a,b,c⟩ := h
  simp only [localWeight,Q4Linear.append,collect,ranks,spot,bands,ranked,
    mask,Q4Grid.product,a,b,c,bracket,add_mul,sum_mul,sparseAt]
  congr 2
  exact sum_congr rfl fun _ _ => by ring

variable (f : File)
def arranged := ∀ i, located (f.tiles i) i
def coefs : Coef :=
  (∑ i, localWeight (f.tiles i))+(∑ j, grid (f.g j))+Q4Phases.actual f.y
def finish :=
  (∑ i, bracket (f.tiles i) u*u.plane i)+(∑ j, evaluate (f.g j) u)+Q4Phases.evaluate f.y u

/--
id: F6264
from: [I0796, F6241, F6248, F6258, F6263]
keywords: [signed check, all terms, full plane mask, coefficient evaluator]

For arbitrary factored inputs and every challenge, the final
arithmetic of the reader gives the true multilinear evaluation.
-/
theorem correct (x : V E 30) (h : arranged f) :
    finish (sample x) f=project (vector (coefs f)) x := by
  rw [point,coefs,Q4Linear.append,Q4Linear.append,collect,collect,Q4Phases.total]
  have q (i) := plane (f.tiles i) (sample x) i (h i)
  simp only [finish,q,contract]

variable {k : ℕ} {Ω : Type*} {a : Ω → Q4State.Candidate k} (s : Tape a)

def uses (w : Ω) :=
  arranged f ∧ s.coef w=coefs f ∧ s.atPoint w=finish (sample (s.x w)) f

/--
id: F6265
from: [I0796, F6232, F6240, F6264]
keywords: [terminal implementation, signed trace, layout obligation, common coefficient]

In the one-lane theorem the evaluator obligation needs only the
file of authored linear calls with their actual destinations.
-/
theorem evaluation (w : Ω) (h : uses f s w) : evaluator s w := by
  rw [evaluator,h.2.1,h.2.2,correct _ _ h.1]

end
end Akita.Q4Finish
