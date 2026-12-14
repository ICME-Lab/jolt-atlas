import Akita.Lanes

/-! A subring monomial moves the short digit plane in just one axis.
The source need not be permuted before computing the response. -/

namespace Akita.PackedResponse
open Finset

def natural (S H P b r i k : ℕ) := (b*S + i)*(P*H) + H*r + k
def physical (S H P b r i k : ℕ) := ((b*P + r)*S + i)*H + k
def target (S H i x : ℕ) := ((x/H)*S+i)*H + x%H

/--
id: F0381
from: [I0114, F0366]
keywords: [packed response, negacyclic convolution, mixed radix]

Reading the physical mixed-radix address recovers all four indices.
-/
theorem packed (S H P b r i k : ℕ) (hi : i < S) (hk : k < H) (hr : r < P) :
    let y := physical S H P b r i k
    (y%H, y/H%S, y/H/S%P, y/H/S/P) = (k,i,r,b) := by
  dsimp [physical]
  have strip (a m n : ℕ) (h : n < m) :
      (a*m+n)/m = a ∧ (a*m+n)%m = n := by
    rw [Nat.mul_comm a m, Nat.mul_add_div (by omega : m > 0), Nat.mul_add_mod,
        Nat.mod_eq_of_lt h, Nat.div_eq_of_lt h, add_zero]
    exact ⟨rfl,rfl⟩
  rw [(strip _ _ _ hk).2, (strip _ _ _ hk).1,
      (strip _ _ _ hi).2, (strip _ _ _ hi).1,
      (strip _ _ _ hr).2, (strip _ _ _ hr).1]

/--
id: F0382
from: [I0114, F0381]
keywords: [packed response, negacyclic convolution, natural address]

One preserved coordinate gives both the natural input address and canonical output address.
-/
theorem placement (S H P b r i k : ℕ) (hk : k < H) :
    let x := H*r + k
    natural S H P b r i k = (b*S+i)*(P*H)+x ∧
    target S H i x = physical S H P 0 r i k := by
  dsimp [natural, target, physical]
  rw [Nat.mul_add_div (by omega : H>0), Nat.mul_add_mod, Nat.mod_eq_of_lt hk,
    Nat.div_eq_of_lt hk, add_zero]
  simp [Nat.add_assoc]

/--
id: F0383
from: [I0114, F0382]
keywords: [packed response, negacyclic convolution, exclusive writes]

Different lane and position pairs never write the same output.
-/
theorem exclusive (S H i j x y : ℕ) (hi : i < S) (hj : j < S) (hh : 0 < H)
    (e : target S H i x = target S H j y) : i = j ∧ x = y := by
  have p (k z : ℕ) (hk : k < S) :
      (target S H k z % H, target S H k z / H % S, target S H k z / H / S) =
      (z%H, k, z/H) := by
    have hz := Nat.mod_lt z hh
    unfold target
    rw [Nat.mul_comm _ H, Nat.mul_add_div hh, Nat.mul_add_mod,
        Nat.mod_eq_of_lt hz, Nat.div_eq_of_lt hz, add_zero, Nat.mul_comm (z/H) S,
        Nat.mul_add_mod, Nat.mul_add_div (by omega : S>0), Nat.div_eq_of_lt hk,
        Nat.mod_eq_of_lt hk, add_zero]
  have h := p i x hi
  rw [e, p j y hj] at h
  simp only [Prod.mk.injEq] at h
  refine ⟨h.2.1.symm, ?_⟩
  calc
    x = H*(x/H)+x%H := (Nat.div_add_mod x H).symm
    _ = H*(y/H)+y%H := by rw [h.1, h.2.2]
    _ = y := Nat.div_add_mod y H

def src (S i j : ℕ) := (i+S-j)%S
def index (S i j : ℕ) (neg : Bool) := (i+((if neg then S else 2*S)-j))%(2*S)

/--
id: F0384
from: [I0114, F0371]
keywords: [packed response, negacyclic convolution, subring displacement]

In the two deployed subrings a signed displacement fits in two windows and selects the right half.
-/
theorem double (S i j : ℕ) (neg : Bool) (hs : S=64 ∨ S=128)
    (hi : i<S) (hj : j<S) :
    let n := index S i j neg
    n%S = src S i j ∧ n < 2*S ∧ (S ≤ n ↔ (i < j ↔ neg = false)) := by
  rcases hs with rfl | rfl <;> cases neg <;> simp [index,src] <;> omega

def window (S : ℕ) (w : ℕ → ℤ) (n : ℕ) :=
  if S ≤ n then -w (n%S) else w (n%S)

def shifted (S : ℕ) (w : ℕ → ℤ) (i j : ℕ) (neg : Bool) :=
  (if neg then -1 else 1) * (if i < j then -w (src S i j) else w (src S i j))

/--
id: F0385
from: [I0114, F0384]
keywords: [packed response, negacyclic convolution, signed carry]

A signed read includes the exact negacyclic carry.
-/
theorem read (S i j : ℕ) (neg : Bool) (w : ℕ → ℤ)
    (hs : S=64 ∨ S=128) (hi : i<S) (hj : j<S) :
    window S w (index S i j neg) = shifted S w i j neg := by
  have e := double S i j neg hs hi hj
  unfold window shifted
  rw [e.1, if_congr e.2.2 rfl rfl]
  cases neg <;> by_cases h : i < j <;> simp [h]

/--
id: F0386
from: [I0114, F0382, F0385]
keywords: [packed response, negacyclic convolution, fused read]

Reading directly in natural order preserves the sparse sum, including nonunit magnitudes.
-/
theorem fused (S H P b r i k : ℕ) (w : ℕ → ℤ)
    (hs : S=64 ∨ S=128) (hi : i<S)
    (J : Finset ℕ) (ok : ∀ j ∈ J, j<S) (sign : ℕ → Bool) (mag : ℕ → ℤ) :
    (∑ j ∈ J, mag j * window S (fun t => w ((b*S+t)*(P*H) + (H*r+k)))
       (index S i j (sign j))) =
    ∑ j ∈ J, mag j * shifted S (fun t => w (natural S H P b r t k)) i j (sign j) := by
  refine sum_congr rfl fun j hj => ?_
  rw [read S i j (sign j) _ hs hi (ok j hj)]
  simp only [natural, Nat.add_assoc]

/--
id: F0387
from: [I0114, F0127]
keywords: [packed response, negacyclic convolution, challenge mass]

The absolute mass of each challenge bounds its action on any ordered octal digit vector.
-/
theorem perBlock {T : Type*} (s : Finset T) (x c : T → ℤ)
    (hx : ∀ j ∈ s, -4 ≤ x j ∧ x j ≤ 3)
    (m : ℤ) (h : ∑ j ∈ s, |c j| ≤ m) :
    |∑ j ∈ s, c j * x j| ≤ m * 4 := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  apply le_trans _ (mul_le_mul_of_nonneg_right h (by norm_num : (0:ℤ) ≤ 4))
  rw [sum_mul]
  refine sum_le_sum fun j hj => ?_
  rw [abs_mul]
  have := hx j hj
  exact mul_le_mul_of_nonneg_left (by rw [abs_le]; omega) (abs_nonneg _)

/--
id: F0388
from: [I0114, F0387]
keywords: [packed response, negacyclic convolution, column bound]

All seven columns, including both signs of doubled coefficients, fit within a short accumulator.
-/
theorem allColumns {B : Type*} (s : Finset B) (xs : B → ℤ) (hcard : s.card ≤ 112)
    (h : ∀ i ∈ s, |xs i| ≤ (31+2*11)*4) :
    |∑ i ∈ s, xs i| ≤ 23744 := by
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum h).trans ?_)
  rw [sum_const, nsmul_eq_mul]
  omega

/--
id: F0389
from: [I0114, F0388]
keywords: [packed response, negacyclic convolution, layout extent]

Three code paths have the same input extent and a 64-coordinate tile needs at most 16 KiB of signed bytes.
-/
theorem layouts :
    (64*16*1024:ℕ) = 2^20 ∧ (128*8*1024:ℕ) = 2^20 ∧
    (128*2*4096:ℕ) = 2^20 ∧ (112*31*4:ℕ) = 13888 ∧
    (7*2^24*3:ℕ) = 42*2^20*8 ∧ (2*128*64:ℕ) = 16384 := by decide

def join (x y : ℤ) := x + 65536*y
def second (z : ℤ) := (z+32768)/65536
def first (z : ℤ) := z - 65536*second z

/--
id: F0390
from: [I0114, F0126, F0388]
keywords: [packed response, negacyclic convolution, base 65536]

Base 65536 recovers both centered coordinates and every partial sum has headroom in signed 32 bits.
-/
theorem lanes (x y : ℤ) (a : |x| ≤ 23744) (b : |y| ≤ 23744) :
    |join x y| ≤ 1556110528 ∧ first (join x y) = x ∧ second (join x y) = y := by
  unfold first second join
  rw [abs_le] at a b
  rw [abs_le]
  omega

/--
id: F0391
from: [I0114, F0388, F0390]
keywords: [packed response, negacyclic convolution, octal pair sum]

A single signed addition handles two octal responses across all 112 blocks.
-/
theorem pairSum {B : Type*} (T : Finset B) (cap : T.card ≤ 112)
    (x y : B → ℤ) (hx : ∀ b ∈ T, |x b| ≤ (31+2*11)*4)
    (hy : ∀ b ∈ T, |y b| ≤ (31+2*11)*4) :
    let z := ∑ b ∈ T, join (x b) (y b)
    |z| ≤ 1556110528 ∧ first z = ∑ b ∈ T, x b ∧ second z = ∑ b ∈ T, y b := by
  have h := lanes _ _ (allColumns T x cap hx) (allColumns T y cap hy)
  simpa only [join, sum_add_distrib, ← mul_sum] using h

/--
id: F0392
from: [I0114, F0370]
keywords: [packed response, negacyclic convolution, adjacent words]

For all three strides a pair of consecutive words moves and wraps together.
-/
theorem sameSign (H S i k j : ℕ) (h : H=2 ∨ H=8 ∨ H=16)
    (s : S=64 ∨ S=128) (hk : 2*k < H) (hi : i<S) (hj : j<S) :
    2*k+1 < H ∧ (H*i+2*k < H*j ↔ H*i+2*k+1 < H*j) ∧
    (H*i+2*k+1+H*S-H*j)%(H*S) = (H*i+2*k+H*S-H*j)%(H*S)+1 := by
  rcases h with rfl | rfl | rfl <;> rcases s with rfl | rfl <;> omega

/--
id: F0393
from: [I0114, F0392]
keywords: [packed response, negacyclic convolution, signed multiplication]

The sign or doubling factor acts on a packed pair by integer multiplication.
-/
theorem signedJoin (x y a : ℤ) : join (a*x) (a*y) = a * join x y := by
  unfold join
  ring
end Akita.PackedResponse
