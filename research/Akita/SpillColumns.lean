import Akita.EdgeTranspose
import Akita.ProbeForms

/-! I0720. Separate the seven axes, including the mixed base. -/
namespace Akita.SpillColumns
open Finset EdgeSpill WordRow
open EdgeAddress (high step)
open AffineProbes ProbeForms

def axis (i : Fin 7) (x : ℤ) : Seven := fun j => if j=i then x else 0
def H (w : Seven) (j : Fin 4) := height (base w j) (upper w j)
def K (w : Seven) (j : Fin 4) := H w j+step (upper w j)
def X (d : ℤ) (w : Seven) (j : Fin 4) := stem d (base w j) (upper w j)
def separated (f : Seven → ℤ) :=
  ∀ w, f w=f 0+∑ i, (f (axis i (w i))-f 0)

/--
id: F5465
from: [I0702, I0720, F5454, E05168, E05175]
keywords: [single axis, radix coefficient, spill formula]

An isolated word contributes just the corresponding pair of low bits.
-/
theorem digit (i : Fin 7) (x : ℤ) :
    spill (axis i x)=4^i.val*(x-4*(x/4)) := by
  rw [linear,sum_eq_single i]
  · simp [axis]
  · intro j _ ne
    simp [axis,ne]
  · simp

/--
id: F5466
from: [I0702, I0720, F5454, F5465, E05175]
keywords: [separable function, base addition, upper address, all words]

The mixed base, and every function of one upper address,
separate over the seven axes.
-/
theorem split (j : Fin 4) (g : ℤ → ℤ) :
    separated (fun w => base w j) ∧ separated (fun w => g (upper w j)) := by
  have uni (a : Fin 7) (f : ℤ → ℤ) : separated (fun w => f (w a)) := by
    intro w
    dsimp only
    rw [sum_eq_single a]
    · simp [axis]
    · intro b _ ne
      simp [axis,Ne.symm ne]
    · simp
  refine ⟨?_,uni (Fin.castAdd 3 j) (fun x => g (x/4))⟩
  refine Fin.cases ?_ (fun k => ?_) j
  · intro w
    simp only [base,Fin.cons_zero,digit]
    have nil : spill 0=0 := by rw [linear]; simp
    simp only [nil,sub_zero,zero_add]
    exact linear w
  · simp only [base,Fin.cons_succ]
    exact uni _ (fun x => x/4)

/--
id: F5467
from: [I0702, I0720, F5466, E05170, E05175]
keywords: [axis reconstruction, all outputs, integral coefficients, bias]

The seven restrictions and a bias recover all three reads exactly.
-/
theorem outputs (d : ℤ) (j : Fin 4) :
    separated (fun w => H w j) ∧ separated (fun w => K w j) ∧
    separated (fun w => X d w j) := by
  have e := (split j id).1
  have u : separated (fun w => upper w j) := (split j id).2
  have a := (split j high).2
  have s := (split j step).2
  unfold separated at *
  refine ⟨fun w => ?_,fun w => ?_,fun w => ?_⟩ <;>
    specialize e w <;> specialize u w <;> specialize a w <;> specialize s w <;>
    simp only [K,H,X,height,stem,sum_sub_distrib,sum_add_distrib,← mul_sum] at *
  · linear_combination e - a
  · linear_combination e - a + s
  · linear_combination d*e + 65536*(u - s - 16382*a)

variable {S F : Type} [Fintype S] [Field F]

def supply (T : S → ℤ → F) (d : ℤ) (i : Fin 7) := ∀ j,
  reads 65536 T (fun x => H (axis i x) j) ∧
  reads 65536 T (fun x => K (axis i x) j) ∧
  reads 65536 T (fun x => X d (axis i x) j)

def q (x : ℤ) := x/4
def a (x : ℤ) := high (q x)
def s (x : ℤ) := step (q x)
def needed (T : S → ℤ → F) (i : Fin 7) :=
  reads 65536 T q ∧ (i.val<4 → reads 65536 T a ∧ reads 65536 T s)

/--
id: F5468
from: [I0702, I0720, F5063, F5075, F5077, F5079, F5465, E05175]
keywords: [all bases, word restriction, free address, quotient]

The base of any site uses only the raw word and its quotient.
-/
theorem bases {T : S → ℤ → F} (r : reads 65536 T q) (i : Fin 7) (j : Fin 4) :
    reads 65536 T (fun x => base (axis i x) j) := by
  refine Fin.cases ?_ (fun k => ?_) j
  · simp only [base,Fin.cons_zero,digit]
    exact scale _ (minus (address _ _) (scale 4 r))
  · simp only [base,Fin.cons_succ,axis]
    by_cases h : Fin.natAdd 4 k=i
    · simp only [h,if_true]
      exact r
    · simp only [if_neg h]
      exact fixed _

/--
id: F5469
from: [I0702, I0720, F5075, F5077, F5078, F5079, F5467, F5468, E05175]
keywords: [sufficient dictionary, quotient, upper bit, step, virtual tail]

The first four words can use three functions and the last three only one.
-/
theorem sufficient {T : S → ℤ → F} (d : ℤ) (i : Fin 7) (r : needed T i) :
    supply T d i := by
  intro j
  have b := bases r.1 i j
  have get (g : ℤ → ℤ) (p : i.val<4 → reads 65536 T (fun x => g (q x))) :
      reads 65536 T (fun x => g (upper (axis i x) j)) := by
    unfold upper axis
    by_cases h : Fin.castAdd 3 j=i
    · simp only [h,if_true]
      exact p (by rw [← h]; exact j.isLt)
    · simp only [if_neg h]
      exact fixed _
  have u := get id (fun _ => r.1)
  have bit := get high (fun h => (r.2 h).1)
  have move := get step (fun h => (r.2 h).2)
  have m := minus b (fixed 8191)
  have out := minus m bit
  exact ⟨out,plus out move,minus (plus (scale d m) (scale 65536
    (minus (minus (minus u (fixed 1)) move) (scale 16382 bit)))) (fixed (d/2))⟩

end Akita.SpillColumns
