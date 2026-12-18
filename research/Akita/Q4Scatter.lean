import Akita.Q4Joined

/-! I0790. Sparse tables on the reader's low-bit-first cubes. -/
namespace Akita.Q4Scatter
open Finset RowCheck EntryPrices Suffix
noncomputable section
variable {n : ℕ}

/--
id: F6050
from: [I0790, F4431, E05576]
keywords: [little endian, bit encoding, injective, row index]

Low n bits distinguish all indices within the target cube.
-/
theorem distinguish (i j : ℕ) (a : i<2^n) (b : j<2^n)
    (e : ∀ k : Fin n, i.testBit k.val=j.testBit k.val) : i=j := by
  apply Nat.eq_of_testBit_eq
  intro k
  by_cases c : k<n
  · exact e ⟨k,c⟩
  have le := Nat.pow_le_pow_right (by decide : 0<(2:ℕ)) (show n≤k by omega)
  rw [Nat.testBit_lt_two_pow (a.trans_le le),Nat.testBit_lt_two_pow (b.trans_le le)]

def bits (n i : ℕ) : Row n := fun k => i.testBit k.val

variable {I J F : Type} [DecidableEq J] [Field F]
def fill (s : Finset I) (e : I → J) (f : I → F) (j : J) :=
  ∑ i ∈ s, if j=e i then f i else 0

/--
id: F6051
from: [I0790, E05576]
keywords: [sparse extension, injection, entry, recovery]

Distinct active sites preserve each posted value at its own address.
-/
theorem atSite (s : Finset I) (e : I → J) (f : I → F)
    (inj : Set.InjOn e s) {i : I} (h : i ∈ s) : fill s e f (e i)=f i := by
  rw [fill,sum_eq_single_of_mem i h]
  · exact if_pos rfl
  intro j hj ne
  exact if_neg fun u => ne (inj hj h u.symm)

/--
id: F6052
from: [I0790, E05576]
keywords: [finite scatter, transpose, sparse table, linear evaluation]

Transpose a dense test onto a sparse source. This holds with repeated
addresses because all contributions at one address are added.
-/
theorem linear [Fintype J] (s : Finset I) (e : I → J) (f : I → F) (g : J → F) :
    (∑ j, fill s e f j*g j)=∑ i ∈ s, f i*g (e i) := by
  simp only [fill,sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => by simp [ite_mul]

/--
id: F6053
from: [I0790, F6051, F6052]
keywords: [padded inner product, active entries, injective address]

The unused cells have zero contribution to the entire inner product.
-/
theorem product [Fintype J] (s : Finset I) (e : I → J) (f g : I → F)
    (inj : Set.InjOn e s) :
    (∑ j, fill s e f j*fill s e g j)=∑ i ∈ s, f i*g i := by
  rw [linear]
  exact sum_congr rfl fun _ h => by rw [atSite _ _ _ inj h]

/--
id: F6054
from: [I0790, F6052, F5955]
keywords: [multilinear point, scattered entries, terminal weights]

At the terminal point only the original sites appear. The bits
feed the same equality weights that are used by both operands.
-/
theorem atPoint (s : Finset I) (e : I → Row n) (f : I → F) (x : V F n) :
    project (fill s e f) x=∑ i ∈ s, f i*eqWeight x (e i) :=
  linear _ _ _ _

end
end Akita.Q4Scatter
