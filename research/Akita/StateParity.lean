import Akita.DuplexWork

/-! I0594. Project the 32 threads onto 25 state words. The other threads
participate in warp instructions but their values need not coincide.
Take M to be 64 bits with coordinatewise addition modulo two for XOR. -/
namespace Akita.StateParity
variable {M : Type*} [AddCommMonoid M]

def pos (x y : Fin 5) := x.val + 5*y.val
def agree (u v : ℕ → M) : Prop := ∀ i, i < 25 → u i = v i
def band (v : ℕ → M) (i : ℕ) := ∑ y : Fin 5, v (i%5 + 5*y.val)
def pair (v : ℕ → M) (i : ℕ) := v i + v ((i + 5) % 25)
def cyclic (v : ℕ → M) (i : ℕ) :=
  pair v i + pair v ((i+10)%25) + v ((i+20)%25)

/--
id: F3974
from: [I0594]
keywords: [Keccak, cyclic offset, lane index, wraparound]

The three physical addresses in one column rotate the row by one,
two and four respectively. -/
theorem offsets (x y : Fin 5) :
    (pos x y + 5)%25 = pos x (y+1) ∧
    (pos x y + 10)%25 = pos x (y+2) ∧
    (pos x y + 20)%25 = pos x (y+4) := by
  revert x y
  decide

/--
id: F3975
from: [I0594, F1344, F3974]
keywords: [Keccak, column parity, full warp shuffle, active projection]

The three shuffles give the five-word column reduction on every live
lane. No restrictions on the seven remaining inputs are needed. -/
theorem column {u v : ℕ → M} (h : agree u v) :
    agree (cyclic u) (band v) := by
  intro i hi
  let x : Fin 5 := ⟨i%5, by omega⟩
  let y : Fin 5 := ⟨i/5, by omega⟩
  have hp : i = pos x y := by unfold pos; dsimp [x,y]; omega
  unfold band
  rw [hp, show pos x y % 5 = x.val by unfold pos; omega]
  unfold cyclic pair
  rw [(offsets x y).2.1, (offsets x y).1, (offsets x (y+2)).1, (offsets x y).2.2]
  refine (DuplexWork.parity (fun a => u (pos x a)) y).trans ?_
  refine Finset.sum_congr rfl fun a _ => h (pos x a) ?_
  unfold pos
  omega

def src (i : ℕ) := (i%5 + 3*(i/5))%5 + 5*(i%5)
def adj (i d : ℕ) := (i%5+d)%5 + 5*(i/5)

/--
id: F3976
from: [I0594]
keywords: [Keccak, rho, pi, chi, shuffle, inactive lanes]

A live output, its two row neighbors and their rotated preimages all
have source addresses inside the 25-word state. -/
theorem closed (i d : ℕ) (hi : i < 25) :
    adj i d < 25 ∧ src (adj i d) < 25 ∧ src i < 25 := by
  unfold adj src
  omega

-- Mix includes theta and the rotation of the selected preimage.
-- Finish includes chi and the round-dependent iota constant.
structure Step (M : Type*) where
  mix : ℕ → M → M → M → M
  finish : ℕ → M → M → M → M

def rotate (scan : (ℕ → M) → ℕ → M) (r : Step M) (v : ℕ → M) (i : ℕ) :=
  let j := src i
  r.mix j (v j) (scan v ((j%5+4)%5)) (scan v ((j%5+1)%5))

def roundFn (scan : (ℕ → M) → ℕ → M) (v : ℕ → M) (r : Step M) (i : ℕ) :=
  let b := rotate scan r v
  r.finish i (b i) (b (adj i 1)) (b (adj i 2))

/--
id: F3977
from: [I0594, F3975, F3976]
keywords: [Keccak, projected state, rotation, chi, round equivalence]

All live outputs agree after one round for arbitrary common mixing
and final functions using the specified shuffle inputs. -/
theorem step {u v : ℕ → M} (h : agree u v) (r : Step M) :
    agree (roundFn cyclic u r) (roundFn band v r) := by
  have hb : agree (rotate cyclic r u) (rotate band r v) := by
    intro i hi
    unfold rotate
    dsimp only
    rw [h _ (closed i 0 hi).2.2, column h _ (by omega), column h _ (by omega)]
  intro i hi
  unfold roundFn
  dsimp only
  rw [hb _ hi, hb _ (closed i 1 hi).1, hb _ (closed i 2 hi).1]

/--
id: F3978
from: [I0594, F3977]
keywords: [Keccak, varying round constants, iteration, projection]

Agreement survives a schedule of arbitrary length with potentially
different constants in each round. Only the live inputs must agree. -/
theorem schedule {u v : ℕ → M} (h : agree u v) (rs : List (Step M)) :
    agree (rs.foldl (roundFn cyclic) u) (rs.foldl (roundFn band) v) := by
  induction rs generalizing u v with
  | nil => exact h
  | cons r rs ih => exact ih (step h r)

end Akita.StateParity
