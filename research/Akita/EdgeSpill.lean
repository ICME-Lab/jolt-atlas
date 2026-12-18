import Akita.SourceBits
import Akita.PivotPack

/-! I0720. Eight 14-bit addresses in seven ordinary words. -/
namespace Akita.EdgeSpill
open Finset
open SharedDivisor (low)

abbrev Four := Fin 4 → ℤ
abbrev Seven := Fin 7 → ℤ
abbrev Pairs := Fin 7 → Fin 4
def ordinary (w : Seven) := ∀ i, low 65536 (w i)
def short (v : Four) := ∀ i, low 16384 (v i)
def digit (x : ℤ) : Fin 4 := ⟨(x%4).toNat,by omega⟩
def radix (p : Pairs) : Fin 16384 :=
  ⟨PivotPack.radix p,PivotPack.size p⟩
def spill (w : Seven) : ℤ := (radix (digit ∘ w)).val
def upper (w : Seven) (j : Fin 4) := w (Fin.castAdd 3 j)/4
def base (w : Seven) : Four := Fin.cons (spill w) (fun j : Fin 3 => w (Fin.natAdd 4 j)/4)

/--
id: F5453
from: [I0658, I0701, I0720, F2210, F2211, E05167]
keywords: [radix bijection, four-valued digits, seven positions, 14-bit base]

Seven pairs of bits give exactly one complete 14-bit word.
-/
theorem bijective : Function.Bijective radix := by
  apply (Fintype.bijective_iff_injective_and_card _).mpr
  constructor
  · intro x y e
    exact PivotPack.digits (by decide) (congrArg Fin.val e)
  · simp [Pairs]

/--
id: F5454
from: [I0701, I0720, F2210, F3460, F5054, F5453, E05167]
keywords: [linear spill, radix reconstruction, quotient read, ordinary word]

The extra base is a linear function of raw words and their quotients.
-/
theorem linear (w : Seven) :
    spill w=∑ i, (4:ℤ)^i.val*(w i-4*(w i/4)) := by
  unfold spill radix PivotPack.radix
  push_cast
  apply sum_congr rfl
  intro i _
  simp only [Function.comp_apply,digit]
  congr 1
  omega

/--
id: F5455
from: [I0713, I0720, F5453, E05106, E05167]
keywords: [all addresses, transposed bounds, 16-bit words]

Every seven-word input produces eight valid 14-bit fields.
-/
theorem safe (w : Seven) (h : ordinary w) : short (upper w) ∧ short (base w) := by
  have cut (i) : low 16384 (w i/4) := by
    have p := h i
    unfold low at *
    omega
  refine ⟨fun j => cut (Fin.castAdd 3 j),?_⟩
  intro i
  refine Fin.cases ?_ (fun j => ?_) i
  · rw [base,Fin.cons_zero]
    unfold low spill
    have := (radix (digit ∘ w)).isLt
    omega
  · rw [base,Fin.cons_succ]
    exact cut _

/--
id: F5456
from: [I0713, I0720, F5453, F5455, E05106, E05167]
keywords: [all preimages, 14-bit packing, seven words, transposition]

Every upper-address and base tuple in range has a seven-word preimage.
-/
theorem encode (u b : Four) (hu : short u) (hb : short b) :
    ∃ w : Seven, ordinary w ∧ upper w=u ∧ base w=b := by
  have first := hb 0
  unfold low at first
  obtain ⟨p,hp⟩ := bijective.surjective ⟨(b 0).toNat,by omega⟩
  let main : Seven := Fin.append u (fun j : Fin 3 => b j.succ)
  have left (j : Fin 4) : main (Fin.castAdd 3 j)=u j := Fin.append_left _ _ _
  have right (j : Fin 3) : main (Fin.natAdd 4 j)=b j.succ := Fin.append_right _ _ _
  have small (i : Fin 7) : low 16384 (main i) := by
    refine Fin.addCases (m:=4) (n:=3) (fun j => ?_) (fun j => ?_) i
    · rw [left]; exact hu j
    · rw [right]; exact hb _
  let w : Seven := fun i => 4*main i+(p i).val
  have div (i) : w i/4=main i := by
    unfold w
    have := (p i).isLt
    omega
  have parts : digit ∘ w=p := by
    funext i
    apply Fin.ext
    simp only [Function.comp_apply,digit,w]
    have := (p i).isLt
    omega
  refine ⟨w,fun i => ?_,funext fun j => (div _).trans (left j),?_⟩
  · have h := small i
    have := (p i).isLt
    unfold low at h ⊢
    unfold w
    omega
  · funext i
    refine Fin.cases ?_ (fun j => ?_) i
    · rw [base,Fin.cons_zero,spill,parts,hp]
      simp [first.1]
    · rw [base,Fin.cons_succ,div,right]

end Akita.EdgeSpill
