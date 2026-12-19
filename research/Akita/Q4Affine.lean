import Akita.Q4Threshold
import Akita.Q4RowPrice

/-! I0810. A semantic coefficient rule prior to any choice of
transpose algorithm. The probes are over arbitrary signed arrays. -/
namespace Akita.Q4Affine
open Q4Raw Q4Field Q4Payable Q4Linear Q4Low Q4Remit Finset
open scoped Q4Field Classical
noncomputable section

def sample (f : Raw → E) : Entry := (f 0,fun i => f 0-f (spike i))

/--
id: F6617
from: [I0810, F6343, F6482, E05748]
keywords: [zero table, unit table, public coefficient, sign, complete charge]

No value of the private array is used to select the coefficient.
At an arbitrary public functional, the signed expression also
agrees with its affine interpolant at zero and each unit table.
-/
theorem recover (f : Raw → E) :
    (part 0 (sample f)=f 0 ∧ ∀ i, part (spike i) (sample f)=f (spike i)) ∧
    (Fits f ↔ ∀ x, part x (sample f)=f x) := by
  have a : part 0 (sample f)=f 0 := by simp [part,sample,due,pay,source]
  have b (i : Cell) : part (spike i) (sample f)=f (spike i) := by
    simp [part,sample,due,pay,source,spike,apply_ite inc,mul_ite]
  refine ⟨⟨a,b⟩,?_,fun h => ⟨_,_,fun x => (h x).symm⟩⟩
  rintro ⟨g,t,h⟩ x
  have z := Q4Payable.unique (sample f).1 g (sample f).2 t (a.trans (h 0))
    (fun i => (b i).trans (h _))
  rw [part,z.1,z.2,h]

/--
id: F6618
from: [I0810, F6344, F6347, F6348, F6051]
keywords: [fixed selectors, sparse values, affine read, scatter]

The positions in this rule depend only on public information.
Multiple terms can land at one destination.
-/
theorem scatter {I J : Type} [DecidableEq J] (s : Finset I) (e : I → J)
    (a : Raw → I → E) (j : J) (h : ∀ i, Fits (fun x => a x i)) :
    Fits (fun x => Q4Scatter.fill s e (a x) j) := by
  apply Q4Payable.total s (fun x i => if j=e i then a x i else 0)
  intro i
  by_cases k : j=e i
  · simp only [if_pos k]
    exact h i
  simp only [if_neg k]
  exact basic.1 _

/--
id: F6619
from: [I0810, F6015, F6344, F6345]
keywords: [signed cell, unsigned word, integer cast, affine input]

Integer lifts are used here only through their field images.
No upper bound on a decoded cell enters the calculation.
-/
theorem reads (p t j : ℕ) :
    Fits (fun x => inc (signed x p t j)) ∧ Fits (fun x => inc (word x p t j)) ∧
    Fits (fun x => (byte x p t j:E)) ∧ Fits (fun x => (small x p t j:E)) := by
  have s : Fits (fun x => inc (signed x p t j)) := basic.2 (idx p,idx t,idx j)
  have u : Fits (fun x => inc (word x p t j)) := by
    simp only [word,map_add]
    exact s.plus (basic.1 _)
  have b (x : Raw) : (byte x p t j:E)=inc (word x p t j) :=
    (map_intCast inc _).symm.trans (congrArg inc (rep x p t j).1)
  have c (x : Raw) : (small x p t j:E)=inc (signed x p t j) :=
    (map_intCast inc _).symm.trans (congrArg inc (rep x p t j).2)
  exact ⟨s,u,by simp only [b];exact u,by simp only [c];exact s⟩

/--
id: F6620
from: [I0810, F6346, F6348, F6619]
keywords: [edited height, public matrix, integer inner product, fixed gain]

The gain and all height edits are fixed in the prefix.
The exact same expression also works for the biased QKV reads.
-/
theorem channel (d : Edits) (s t : ℕ) (i : Q4Raw.Channel) (w : Q4Digits.Row) :
    Fits (fun x => (height x d s t i:E)) ∧
    Fits (fun x => (SquaredRadius.dot (height x d s t) w:E)) := by
  have a (j : Q4Raw.Channel) : Fits (fun x => (height x d s t j:E)) := by
    simp only [height,Int.cast_add]
    exact (reads _ _ _).2.2.2.plus (basic.1 _)
  refine ⟨a i,?_⟩
  simp only [SquaredRadius.dot,Int.cast_sum,Int.cast_mul]
  exact Q4Payable.total univ _ fun j => ((a j).times _).2

end
end Akita.Q4Affine
