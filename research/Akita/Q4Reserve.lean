import Akita.Q4Encode

/-! I0798. Physical placement in the old count shape. Lower bit
columns are never overwritten. -/
namespace Akita.Q4Reserve
open Q4Words Q4Field Q4Overflow Q4Bucket Q4Early Finset
open Q4Aux (Bit)
open scoped Q4Field
noncomputable section

abbrev Limb := Fin 29
abbrev Place := Col × Addr
abbrev Need := (Limb × Cell × Bit) ⊕ (SlotId × BitId)

def loc (j : Limb) (x : Cell) (t : Bit) : Place :=
  if h : j.val<28 then
    (⟨25+j.val/4,by omega⟩,.inr ⟨262144*(j.val%4)+16384*t.val+x.val,by omega⟩)
  else
    (⟨28+t.val/4,by omega⟩,.inl ⟨16384*(t.val%4)+x.val,by omega⟩)
def idAt (i : SlotId) (t : BitId) : Place :=
  (26,.inl ⟨64*t.val+i.val,by omega⟩)
def dest : Need → Place
  | .inl (j,x,t) => loc j x t
  | .inr (i,t) => idAt i t
def reserved : Place → Prop
  | (j,.inl _) => 26≤j.val
  | (j,.inr _) => 25≤j.val

/--
id: F6293
from: [I0798, F6286]
keywords: [count column reuse, placement, high keys, bit planes]

The destinations avoid both the old low bits and the first
upper narrow column that computes the high product.
-/
theorem inside (i : Need) : reserved (dest i) := by
  rcases i with ⟨j,x,t⟩|⟨q,t⟩
  · rw [dest,loc]
    split <;> simp only [reserved] <;> omega
  change 26≤(26:Col).val
  decide

/--
id: F6294
from: [I0798, F6293]
keywords: [nonoverlapping allocation, 28 limbs, 16 bit planes, 64 codes]

All requested positions have distinct destinations, including
the overallocated six bits of the ten-bit word.
-/
theorem disjoint : Function.Injective dest := by
  rintro (⟨j,x,t⟩|⟨i,b⟩) (⟨k,y,u⟩|⟨m,c⟩) h
  · simp only [dest,loc] at h
    split at h <;> split at h <;>
      simp only [Prod.mk.injEq,Sum.inr.injEq,Sum.inl.injEq,Fin.mk.injEq,
        reduceCtorEq,and_false] at h
    all_goals
      exact congrArg Sum.inl (Prod.ext (Fin.ext (by dsimp; omega))
        (Prod.ext (Fin.ext (by dsimp; omega)) (Fin.ext (by dsimp; omega))))
  · simp only [dest,loc,idAt] at h
    split at h
    · simp at h
    have z := congrArg (fun p : Place => p.1.val) h
    norm_num at z
    omega
  · simp only [dest,loc,idAt] at h
    split at h
    · simp at h
    have z := congrArg (fun p : Place => p.1.val) h
    norm_num at z
    omega
  simp only [dest,idAt,Prod.mk.injEq,Sum.inl.injEq,Fin.mk.injEq] at h
  exact congrArg Sum.inr (Prod.ext (Fin.ext (by dsimp; omega)) (Fin.ext (by dsimp; omega)))

variable (s : Source)
def read (i : Need) := s.bit (dest i).1 (dest i).2
def digits : Q4Aux.Bits := fun j x t =>
  if h : j.val<29 then read s (.inl (⟨j.val,h⟩,x,t)) else 0
def row (i : SlotId) : Key := fun t => read s (.inr (i,t))
def binary := ∀ j i, reserved (j,i) → bit (s.bit j i)

open scoped Classical in
def patch (v : Need → Base) (p : Place) : Base :=
  @dite _ (∃ i, dest i=p) (Classical.propDecidable _)
    (fun h => v h.choose) (fun _ => if p.1.val<25 then s.bit p.1 p.2 else 0)
def store (v : Need → Base) : Source :=
  ⟨s.word,fun j i => patch s v (j,i),s.ones,s.capacity,s.mass⟩

/--
id: F6295
from: [I0798, F6293, F6294]
keywords: [write, readback, arbitrary reserved data, low counts]

All auxiliary digits survive storing them together, and every
low count is unchanged. The header and words are also unchanged.
-/
theorem stored (v : Need → Base) :
    read (store s v)=v ∧ (∀ j ∈ below, (store s v).bit j=s.bit j) ∧
    (store s v).word=s.word ∧ (store s v).ones=s.ones := by
  refine ⟨?_,?_,rfl,rfl⟩
  · funext i
    have h : ∃ k, dest k=dest i := ⟨i,rfl⟩
    change patch s v (dest i)=_
    unfold patch
    split
    · rename_i t
      exact congrArg v (disjoint t.choose_spec)
    contradiction
  intro j hj
  have l := (mem_filter.mp hj).2
  funext i
  have no : ¬∃ k, dest k=(j,i) := by
    rintro ⟨k,e⟩
    have r := inside k
    rw [e] at r
    cases i <;> simp only [reserved] at r <;> omega
  change patch s v (j,i)=_
  simp only [patch,dif_neg no,if_pos l]

/--
id: F6296
from: [I0798, F6293, F6295]
keywords: [binary padding, reconstruction, spare columns, write completeness]

Zero filling all other high addresses gives Booleanity even on
the unused rows. The low bits need no premise.
-/
theorem padded (v : Need → Base) (t : ∀ i, bit (v i)) : binary (store s v) := by
  intro j i h
  have no : ¬j.val<25 := by cases i <;> simp only [reserved] at h <;> omega
  change bit (patch s v (j,i))
  unfold patch
  split
  · apply t
  exact .inl rfl

end
end Akita.Q4Reserve
