import Akita.Q4Partner

/-! I0796. Four time contractions shared by both families and all
layers. Each gain is attached to its physical source channel. -/
namespace Akita.Q4Phases
open Q4Field Q4Packing Q4Linear Q4Scatter Q4Partner Q4Low Finset
open Q4Head (index mate)
open scoped Q4Field
noncomputable section

abbrev Family := Q4Raw.Layer × Bool
abbrev Tile := Fin 10
abbrev Block (f : Family) := Fin (if f.2 then 2 else 8)
def tile (f : Family) (i : Block f) : Tile :=
  ⟨(if f.2 then 8 else 0)+i.val,by
    have h := i.isLt
    split <;> split at h <;> omega⟩
def plane (f : Family) (i : Block f) : Plane :=
  ⟨730+12*f.1.val+(tile f i).val,by omega⟩
structure Table where
  time : Bool → Pos → E
  lane : Bool → Lane → E
  gain : Family → Channel → E
  tag : Q4Raw.Layer → Tile → Bool → Chunk → E
  phase : Bool → Pos → Fin 64 → E

variable (r : Table) (u : Mask)
def wave (a b : Bool) (j : Fin 64) :=
  ∑ t, (r.time a t*u.time t)*r.phase b t j
def cross (a : Bool) (c : Chunk) (k : Channel) :=
  side k*r.lane a (loc c (mate k))
def rotate (a : Bool) (c : Chunk) (k : Channel) (t : Pos) :=
  r.lane a (loc c k)*r.phase false t (index k)+cross r a c k*r.phase true t (index k)
def phase (a : Bool) (c : Chunk) (k : Channel) :=
  r.lane a (loc c k)*wave r u a false (index k)+cross r a c k*wave r u a true (index k)

/--
id: F6255
from: [I0796, F5499, F6254]
keywords: [phase reuse, two profiles, four projections, integer coefficients]

Only the chosen profile and the trigonometric component determine
each 64-entry time projection. No dependence on the gains remains.
-/
theorem shared (a : Bool) (c : Chunk) (k : Channel) :
    (∑ t, r.time a t*u.time t*rotate r a c k t)=phase r u a c k := by
  have q := ReaderAxes.shared (H:=Unit)
    (fun t b => r.phase b t (index k)) (fun t => r.time a t*u.time t)
    (fun _ b => if b then cross r a c k else r.lane a (loc c k)) (fun _ => 1)
  simp only [Fintype.sum_unique,Fintype.sum_bool,if_true,Bool.false_eq_true,if_false,one_mul] at q
  simp only [rotate,phase,wave]
  simpa only [add_comm] using q

variable (f : Family)
abbrev Place := Chunk × Channel × Bool × Block f × Pos
def site (i : Place f) : Cell := (plane f i.2.2.2.1,i.2.2.2.2,loc i.1 i.2.1)
def entry (c : Chunk) (k : Channel) (a : Bool) (j : Block f) (t : Pos) :=
  r.gain f k*r.tag f.1 (tile f j) a c*r.time a t*rotate r a c k t
def value (i : Place f) := entry r f i.1 i.2.1 i.2.2.1 i.2.2.2.1 i.2.2.2.2
def charge : Coef := fill univ (site f) (value r f)
def label (a : Bool) (c : Chunk) :=
  ∑ j, r.tag f.1 (tile f j) a c*u.plane (plane f j)
def project :=
  ∑ c, ∑ k, u.col (loc c k)*(∑ a, label r u f a c*phase r u a c k)*r.gain f k

/--
id: F6256
from: [I0796, F6242, F6255]
keywords: [QK split, 8 tiles, 2 tiles, phase, inner channel]

Collect all plane tags for one channel and one time profile.
The layer and head family are kept distinct even with identical phases.
-/
theorem group (c : Chunk) (k : Channel) (a : Bool) :
    (∑ j, ∑ t, entry r f c k a j t*mask u (plane f j,t,loc c k))=
    u.col (loc c k)*(label r u f a c*phase r u a c k)*r.gain f k := by
  rw [label,← shared,sum_mul,mul_sum,sum_mul]
  refine sum_congr rfl fun j _ => ?_
  rw [mul_sum,mul_sum,sum_mul]
  exact sum_congr rfl fun t _ => by simp only [entry,mask]; ring

/--
id: F6257
from: [I0796, F6242, F6256]
keywords: [rotary tag, Q and K, four chunks, physical coefficient]

Recover the same family contribution as a single pass over all
512 channels with gain indexed modulo 128.
-/
theorem family : pay (mask u) (charge r f)=project r u f := by
  rw [charge,scatter,project]
  simp only [Place,Fintype.sum_prod_type,value,site,group]
  refine sum_congr rfl fun c _ => sum_congr rfl fun k _ => ?_
  rw [mul_sum,sum_mul]

def actual : Coef := ∑ i, charge r i
def evaluate := ∑ i, project r u i

/--
id: F6258
from: [I0796, F6247, F6257]
keywords: [rotary, 36 layers, 72 gain profiles, terminal evaluation]

Adding all source families commutes with the single terminal
projection. The register may supply independent gains per layer.
-/
theorem total : pay (mask u) (actual r)=evaluate r u := by
  rw [actual,collect,evaluate]
  exact sum_congr rfl fun i _ => family r u i

end
end Akita.Q4Phases
