import Akita.HistogramColumn

/-! I0653. Use the same high word throughout each aligned negative page.
The only positive label in the one-pair decoder is the Q8 code. -/
namespace Akita.SharedHigh
open Finset Exterior
def scale (l h : ℤ) := 4100+pair l h
def rightKey (l h e : ℤ) := 1024*scale l h+e-512
def good (l h e : ℤ) := word l ∧ word h ∧ word e ∧ word (1023-e)

/--
id: F4475
from: [I0653, F4400, F4401]
keywords: [zero plateau, shared high word, lower extension, negative key]

Every slot stays in the registered zero region, including arbitrary
unused slots. Conversely any needed negative key has such digits.
-/
theorem left (d x : ℤ) (offset : 2224128 ≤ d ∧ d ≤ 4194304)
    (low : -(2^30) ≤ x) :
    (x < -d ↔ ∃ l h, word l ∧ word h ∧ x= -d-1-pair l h) ∧
    (∀ l h, word l → word h → -(2^33) ≤ -d-1-pair l h ∧ -d-1-pair l h < -2224128) := by
  unfold pair word
  constructor
  · constructor
    · intro below
      refine ⟨(-d-1-x)%65536,(-d-1-x)/65536,?_⟩
      omega
    · rintro ⟨l,h,a,b,e⟩
      omega
  · intros; omega

/--
id: F4476
from: [I0653, F4402, F4406]
keywords: [affine branch, Q8 label, virtual complement, Gate]

Even the first half bin is above the specified affine threshold.
The largest legal pair still satisfies the existing key lift.
-/
theorem right (l h e : ℤ) (v : good l h e) :
    4197888 ≤ rightKey l h e ∧ rightKey l h e < 2^46 ∧
    (rightKey l h e+512)/1024=scale l h := by
  unfold good word at v
  unfold rightKey scale pair
  omega

/--
id: F4477
from: [I0653, F4403]
keywords: [exterior coverage, positive Gate, single label, 4B]

Every positive exterior key through the independent input cap is covered.
-/
theorem positive (x : ℤ) (hx : 4198400 ≤ x ∧ x ≤ 2^30) :
    ∃ l h e, good l h e ∧ rightKey l h e=x := by
  let v := (x+512)/1024-4100
  refine ⟨v%65536,v/65536,(x+512)%1024,?_⟩
  unfold good word rightKey scale pair v
  omega

/--
id: F4478
from: [I0653, F0058, F4405]
keywords: [range complement, prime field, modular lift]

One committed word and a virtual complement prove that the last
quantity is a ten-bit remainder.
-/
theorem ten (e z : ℤ) (he : word e) (hz : word z)
    (eq : ((1023-e:ℤ) : ZMod RoundTie.P)=(z : ZMod RoundTie.P)) :
    z=1023-e ∧ 0 ≤ e ∧ e ≤ 1023 := by
  unfold word at *
  have a := Parity.no_wrap (M:=65536) (a:=1023-e) (b:=z)
    (by rw [abs_le];omega) (by rw [abs_le];omega) (by decide) eq
  omega

/--
id: F4479
from: [I0653, E04656]
keywords: [page size, quotient groups, padding overhead, early trace]

A nonempty quotient group needs at most s−1 extra slots. The
formula also gives zero actual cost on an empty group.
-/
theorem waste (s n : ℕ) (hs : 1 ≤ s) :
    n ≤ s*((n+s-1)/s) ∧ s*((n+s-1)/s) ≤ n+(s-1) := by
  have a := Nat.mod_add_div (n+s-1) s
  have b := Nat.mod_lt (n+s-1) hs
  omega

/--
id: F4480
from: [I0653, F4479]
keywords: [occupancy, global page capacity, worst case, high words]

The sum of rounded occupancies admits a bound using just the number
of nonempty groups and distinct keys.
-/
theorem total {I : Type} (u : Finset I) (a : I → ℕ) (s : ℕ) (hs : 1 ≤ s) :
    (∑ i ∈ u, s*((a i+s-1)/s)) ≤ (∑ i ∈ u, a i)+u.card*(s-1) := by
  have t := sum_le_sum (s:=u) (fun i _ => (waste s (a i) hs).2)
  simpa only [sum_add_distrib,sum_const,nsmul_eq_mul] using t

/--
id: F4481
from: [I0653, F0784, F4417, E04656]
keywords: [shared high, little-endian order, suffix fold, page address, multilinear evaluation]

The high word of a whole aligned page is constant throughout the
low coordinate folds. There is no separate low-coordinate weight
at the remaining high-word read.
-/
theorem suffixFold {F : Type} [Field F] (rs : List F) (l h : ℕ → F) (a b : F) :
    QuotientReads.bind rs (fun j => a-l j-b*h (j/2^rs.length)) =
      fun i => a-QuotientReads.bind rs l i-b*h i := by
  induction rs generalizing l with
  | nil => simp [QuotientReads.bind]
  | cons r rs ih =>
    rw [QuotientReads.bind]
    have e :
        (fun i : ℕ => LowProjection.mix r
          (a-l (2*i)-b*h (2*i/2^(r::rs).length))
          (a-l (2*i+1)-b*h ((2*i+1)/2^(r::rs).length))) =
        fun i => a-LowProjection.mix r (l (2*i)) (l (2*i+1))-b*h (i/2^rs.length) := by
      funext i
      rw [List.length_cons,pow_succ',← Nat.div_div_eq_div_mul,← Nat.div_div_eq_div_mul,
        show 2*i/2=i by omega,show (2*i+1)/2=i by omega]
      unfold LowProjection.mix
      ring
    rw [e]
    exact ih _

/--
id: F4482
from: [I0653, F4409, E04660]
keywords: [histogram, degree, triangle, 4B, two poles]

For one occurrence per live Gate and causal pair the old 29-bit
count bound grows to 30 bits. This excludes the separate ranges.
-/
theorem degree (n d : ℕ) (ht : n ≤ 1024) (hd : d ≤ 32*2^18) :
    36*9728*n + 1152*(n*(n+1)/2) + d ≤ 971571200 ∧
      36*9728*n + 1152*(n*(n+1)/2) + d < 2^30 := by
  have h : n*(n+1) ≤ 1024*1025 := Nat.mul_le_mul ht (by omega)
  omega

/--
id: F4483
from: [I0653, E04660]
keywords: [mixed slabs, reflected triangle, rational probes, reserved cells]

The long shape includes the diagonals and all dictionary probes.
The last five blocks are unused after rounding the diagonal end up.
-/
theorem space :
    36*9728*1024 + 1152*(1024*1024/2) = (3672:ℕ)*2^18 ∧
    1152*(1024/2) = (9:ℕ)*2^16 ∧
    2^29+2^28+2^27+2^25 = ((3675+32+5:ℕ)*2^18) := by decide

end Akita.SharedHigh
