import Akita.WordRow

/-! I0720. Four virtual range positions per seven explicit words. -/
namespace Akita.EdgeTranspose
open WordRow EdgeSpill CeilingEnergy EdgeCell EdgePacket
open EdgeAddress (band high step)
open RoundTie (P)
open SharedDivisor (low)
open TernaryCell (word)
noncomputable section
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

def check (x : Row) (d : ℤ) (a : Sites) (f : Plane) (t : Table) (s v w : ℤ) :=
  fits t ∧ (∀ i, ∃ l : ℤ, word l ∧ (l : ZMod P)=tail x d t i) ∧
  word s ∧ word v ∧ word w ∧ (∀ i ∈ a, step (select upper t i)=0) ∧
  heights t=f ∧ EdgePacket.compare x d f (select upper t) s v w

/--
id: F5461
from: [I0715, I0719, I0720, F5357, F5457, F5458, F5460, E05166, E05167]
keywords: [full comparison, eleven words, virtual tail, prescribed retention]

The same two comparisons, using seven explicit words and four virtual
range positions per block, characterize the valid output at fixed divisor.
-/
theorem exact_check (x : Row) (d : ℤ) (a : Sites) (f : Plane)
    (hd : band d) (src : ∀ i, |x i|≤2^62) :
    valid x d a f ↔ ∃ t : Table, ∃ s v w, check x d a f t s v w := by
  rw [exact_packet x d a f hd src]
  constructor
  · rintro ⟨u,l,s,v,w,⟨hu,hs,hv,hw,k⟩,eq,c,bound⟩
    unfold based at bound
    choose b hb eb using bound
    obtain ⟨t,ht,tu,tb⟩ := pack u b (fun i => (hu i).1) hb
    have read : heights t=f := by
      funext i
      rw [heights,tu,tb]
      exact (eb i).symm
    have same : current x d (select upper t) l=heights t := by rw [tu,eq,read]
    refine ⟨t,s,v,w,ht,fun i => ⟨l i,(hu i).2,congrFun ((row _ _ _ _ hd).mp same) i⟩,
      hs,hv,hw,?_,read,?_⟩
    · rwa [tu]
    · rwa [tu]
  · rintro ⟨t,s,v,w,ht,hlo,hs,hv,hw,k,read,c⟩
    choose l hl el using hlo
    have same := (row x d t l hd).mpr (funext el)
    refine ⟨select upper t,l,s,v,w,
      ⟨fun i => ⟨(bounds t ht i).1,hl i⟩,hs,hv,hw,k⟩,same.trans read,c,?_⟩
    exact fun i => ⟨select base t i,(bounds t ht i).2,congrFun read.symm i⟩

/--
id: F5462
from: [I0715, I0719, I0720, F5342, F5350, F5459, E05166]
keywords: [integer decode, signed source, fixed divisor, virtual low word]

On the stated bounds the field read determines the actual integer source.
-/
theorem source (x d b u l : ℤ) (hd : band d) (src : |x|≤2^62)
    (hb : low 16384 b) (hu : low 16384 u) (hl : word l) :
    (l : ZMod P)=(x : ZMod P)-(stem d b u : ZMod P) ↔ x=stem d b u+l := by
  have cap : |height b u|≤134217726 := by
    have p := ((EdgeAddress.bits u).1 hu).1
    unfold low at hb p
    unfold height
    rw [abs_le]
    omega
  rw [← cancel x d b u l hd,EdgeCell.lift x d u l _ hd ⟨hu,hl⟩ src cap]
  have eq : d*height b u+EdgeAddress.rem d u l=stem d b u+l := by
    unfold height stem EdgeAddress.rem EdgeAddress.offset
    ring
  rw [eq]

abbrev Block := (Fin 7 → Fin 65536) × (Fin 4 → Fin 65536)
def decode (d : ℤ) (z : Block) : Four :=
  let w : Seven := fun i => (z.1 i).val
  fun j => stem d (base w j) (upper w j)+(z.2 j).val
def addr (z : ℤ) (p : word z) : Fin 65536 := ⟨z.toNat,by unfold word low at p; omega⟩

/--
id: F5463
from: [I0715, I0719, I0720, F5357, F5452, F5456, F5459, F5462, E05166]
keywords: [cover, arbitrary sites, eleven words, source recovery]

Even for arbitrary injections of four sites, the fixed
reconstruction from the local block covers every accepted source.
-/
theorem covers (e : Fin 4 ↪ Fin 1024) (d : ℤ) (hd : band d) (s : Sites) :
    SourceVolume.covers e d s (decode d) := by
  intro x src h
  obtain ⟨u,l,_,_,_,⟨hu,_⟩,eq,_,bound⟩ :=
    (exact_packet x d s _ hd src).mp ⟨rfl,h⟩
  unfold based at bound
  choose b hb eb using bound
  obtain ⟨w,hw,pu,pb⟩ := EdgeSpill.encode (u ∘ e) (b ∘ e)
    (fun j => (hu (e j)).1) (fun _ => hb _)
  have read (z : ℤ) (p : word z) : ((addr z p).val : ℤ)=z := Int.toNat_of_nonneg p.1
  refine ⟨(fun i => addr _ (hw i),fun j => addr _ (hu (e j)).2),?_⟩
  funext j
  simp only [decode,read,pu,pb,Function.comp_apply]
  symm
  exact (source _ _ _ _ _ hd (src _) (hb _) (hu _).1 (hu _).2).mp
    ((cancel _ _ _ _ _ hd).mp ((congrFun eq _).trans (eb _)))

/--
id: F5464
from: [I0719, I0720, F5452, F5463, E05166]
keywords: [minimum ordinary words, eleven, arbitrary local decoder, source cover]

Eleven ordinary words per block suffice and ten cannot cover a
four-site projection anywhere in the band.
-/
theorem minimum (e : Fin 4 ↪ Fin 1024) (i : Fin 1024) (spare : ∀ j, e j≠i)
    (d : ℤ) (hd : band d) (s : Sites) :
    SourceVolume.covers e d s (decode d) ∧ Fintype.card Block=65536^11 ∧
    ∀ z : (Fin 10 → Fin 65536) → Four, ¬SourceVolume.covers e d s z := by
  refine ⟨covers e d hd s,by simp [Block],fun z hz => ?_⟩
  unfold band at hd
  have h := SourceBits.four e i spare d (by omega) (by omega) s z hz
  simp at h

end
end Akita.EdgeTranspose
