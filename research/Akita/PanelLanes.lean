import Akita.BlockWeights

/-! Storage maps for rectangular attention and the transient tree. -/
namespace Akita.PanelLanes

def encode (h t k : ℕ) : Bool × ℕ × ℕ :=
  if h ≤ t then (false, t-h, k)
  else if t = k then (true, t, 0)
  else (false, h-1-t, 2*h-1-k)

def decode (h : ℕ) (s : Bool × ℕ × ℕ) : ℕ × ℕ :=
  if s.1 then (s.2.1, s.2.1)
  else if h+s.2.1 < s.2.2 then (h-1-s.2.1, 2*h-1-s.2.2)
  else (h+s.2.1, s.2.2)

/--
id: F5527
from: [I0738, F4353, F2984]
keywords: [causal attention, reflected triangle, half diagonal, storage address]

All causal pairs have a valid address and are recovered by the reader.
-/
theorem recover (h t k : ℕ) (ht : t < 2*h) (hk : k ≤ t) :
    (encode h t k).2.1 < h ∧ (encode h t k).2.2 < 2*h ∧
    decode h (encode h t k) = (t,k) := by
  unfold encode
  split
  · simp [decode, show ¬h + (t-h) < k by omega]
    omega
  · split
    · simp [decode]
      omega
    · simp [decode, show h + (h-1-t) < 2*h-1-k by omega]
      omega

/--
id: F5528
from: [I0738, F5527]
keywords: [GPU warp, reflection, bit mask, lane number]

For a full warp the reflected position has the reversed word index
and reversed bit index. This includes a partial live mask.
-/
theorem reverse (n w i : ℕ) (hw : w < n) (hi : i < 32) :
    32*n-1-(32*w+i) = 32*(n-1-w) + (31-i) ∧
    (32*n-1-(32*w+i))/32 = n-1-w ∧
    (32*n-1-(32*w+i))%32 = 31-i := by
  omega

def stripe (q h a i : ℕ) := (h*q+i)*8+a
def dense (q h a i : ℕ) := (h*8+a)*q+i

/--
id: F5529
from: [I0738, F5513]
keywords: [GPU prover, memory coalescing, stripe, lane permutation, inverse address]

Read the three coordinates from the physical position. All lanes
remain in the same block of 8q logical records.
-/
theorem inverse (q h a i : ℕ) (ha : a < 8) (hi : i < q) :
    let k := stripe q h a i
    k % 8 = a ∧ k/8%q = i ∧ k/8/q = h ∧
    dense q (k/8/q) (k%8) (k/8%q) = dense q h a i := by
  dsimp only [stripe]
  have r : ((h*q+i)*8+a)/8 = h*q+i := by omega
  have b : ((h*q+i)*8+a)%8 = a := by omega
  have d : (h*q+i)/q = h := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega : 0 < q),
        Nat.div_eq_of_lt hi, zero_add]
  have m : (h*q+i)%q = i := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]
  simp only [b, r, d, m, and_self]

/--
id: F5530
from: [I0738, F5529]
keywords: [sumcheck, grouped store, interleaved records, component, aligned tile]

Each low group of k rows expands in place on the same physical lane.
An interleaved read of k times w components uses the same address as
a width w read of the corresponding expanded logical row.
-/
theorem expand (q h a i k b w j : ℕ) (ha : a < 8) (hi : i < q)
    (hb : b < k) (hj : j < w) :
    let x := stripe q h a i
    let y := stripe (q*k) h a (i*k+b)
    i*k+b < q*k ∧ b*w+j < k*w ∧
    dense (q*k) h a (i*k+b) = dense q h a i*k+b ∧
    x/8*(k*w*8)+(b*w+j)*8+x%8 = y/8*(w*8)+j*8+y%8 := by
  have u : i*k+b < q*k := by nlinarith
  have v : b*w+j < k*w := by nlinarith
  dsimp only [stripe, dense]
  refine ⟨u,v,by ring,?_⟩
  have r (z : ℕ) : (z*8+a)/8 = z := by omega
  have s (z : ℕ) : (z*8+a)%8 = a := by omega
  simp only [r,s]
  ring

end Akita.PanelLanes
