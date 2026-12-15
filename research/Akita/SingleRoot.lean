import Akita.ScaleScreen
import Akita.Aligned
import Akita.PackedResponse

/-! The same polynomial point can serve singleton inputs with varying local
tags and families of output pieces with one common input per family. -/

namespace Akita.SingleRoot
open Finset Suffix Tagged Transcript ScaleScreen
noncomputable section
variable {F S C U V I B J : Type*} [Field F]

/--
id: F1562
from: [I0230, F1553]
keywords: [Maverick, shared input, heterogeneous banks, tag combination]

Families may contain different numbers of output pieces. A singleton
family can move its destination tag into the arbitrary local input.
-/
theorem families [Fintype C] [Fintype U] [Fintype I]
    (M : C → Type*) [∀ c, Fintype (M c)]
    (w : (c : C) → M c → I → U → F) (a : I → F)
    (tag : (c : C) → M c → F) (x : S → C → U → F) (s : S) :
    (∑ c, ∑ m, tag c m * ∑ u, (∑ i, a i * w c m i u) * x s c u) =
    ∑ u, ∑ c, (∑ m, tag c m * ∑ i, a i * w c m i u) * x s c u := by
  rw [sum_comm (s := (univ : Finset U))]
  refine sum_congr rfl fun c _ => ?_
  simpa only [one_mul] using bank (fun _ : M c => I) (w c)
    (fun _ => a) (tag c) (fun _ => 1) (fun s u => x s c u) s

/--
id: F1563
from: [I0230, F1554]
keywords: [model opening, terminal evaluation, shared contraction]

One common point supplies every individual read before the terminal
sum for a client is formed. No variable tag passes through this map.
-/
theorem endpoints [Fintype C] [Fintype U]
    (M : C → Type*) [∀ c, Fintype (M c)]
    (rows : (c : C) → U → M c → F) (tag : (c : C) → M c → F)
    (point : U → F) (localRead : S → C → F) (s : S) :
    (∑ c, (∑ u, point u * ∑ m, tag c m * rows c u m) * localRead s c) =
    ∑ c, (∑ m, tag c m * ∑ u, point u * rows c u m) * localRead s c := by
  exact sum_congr rfl fun c _ => congrArg (· * localRead s c) (terminal (tag c) (rows c) point)

/--
id: F1564
from: [I0230, I0103]
keywords: [Akita, packed partial, row projection, column split, common point]

A row contraction followed by the first two groups of column bits
gives the packing partial indexed by the block and the subring coefficient.
-/
theorem partials [Fintype I] [Fintype V] [Fintype U]
    (w : B → V → I → J → U → F) (a : I → F) (p : V → F) (q : U → F)
    (b : B) (j : J) :
    Aligned.partialAt (fun b j (r : V × I) u => w b r.1 r.2 j u)
      (fun r => p r.1 * a r.2) q b j =
    ∑ v, p v * ∑ u, q u * ∑ i, a i * w b v i j u := by
  simp only [Aligned.partialAt, Fintype.sum_prod_type, mul_sum]
  refine sum_congr rfl fun v _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F1565
from: [I0230, F1564, F0289]
keywords: [extension partial, rearranged opening, physical ring order]

Contracting the two remaining axes of the saved partials agrees with
a direct opening in block, position and ring order.
-/
theorem finish [Fintype B] [Fintype J] [Fintype I] [Fintype V] [Fintype U]
    (w : B → V → I → J → U → F) (a : I → F) (p : V → F) (q : U → F)
    (d : B → F) (h : J → F) :
    (∑ b, d b * ∑ j, h j * ∑ v, p v * ∑ u, q u * ∑ i, a i * w b v i j u) =
    ∑ b, ∑ r : V × I, ∑ j, ∑ u, d b * (p r.1 * a r.2) * h j * q u * w b r.1 r.2 j u := by
  simp_rw [← partials w a p q]
  exact Aligned.consume _ _ _ d h

/--
id: F1566
from: [I0230, F0381]
keywords: [GGUF, physical ring, source address, contiguous columns]

A ring consists of the 1024 consecutive columns of one row in one
slab. Its packed position encodes the row and the low slab bits.
-/
theorem address (b v i j u : ℕ) (hb : b < 32) (hv : v < 32) (hi : i < 1024)
    (hj : j < 128) (hu : u < 8) :
    let y := PackedResponse.physical 128 8 32768 b (1024*v+i) j u
    let x := 1024*(32*b+v)+8*j+u
    y < 2^30 ∧ x < 2^20 ∧ y = (x/1024*1024+i)*1024+x%1024 ∧
    (y%8,y/8%128,y/8/128%32768,y/8/128/32768) = (u,j,1024*v+i,b) := by
  refine ⟨?_,?_,?_,PackedResponse.packed _ _ _ _ _ _ _ hj hu (by omega)⟩ <;>
    dsimp [PackedResponse.physical] <;> omega

/--
id: F1567
from: [I0230, E01932]
keywords: [physical address, column permutation, dyadic cut]

Every column has a unique source decomposition recovered by
the four consecutive challenge groups in column order.
-/
theorem reorder (x : ℕ) (hx : x < 2^20) :
    let b := x/32768
    let v := x/1024%32
    let j := x/8%128
    let u := x%8
    let z := u+8*v+256*j+32768*b
    b < 32 ∧ v < 32 ∧ j < 128 ∧ u < 8 ∧ x = 1024*(32*b+v)+8*j+u ∧
    z < 2^20 ∧ z%8=u ∧ z/8%32=v ∧ z/256%128=j ∧ z/32768=b := by
  have c : x/8/128 = x/1024 := Nat.div_div_eq_div_mul x 8 128
  have g : x/1024/32 = x/32768 := Nat.div_div_eq_div_mul x 1024 32
  have recover (u v j b : ℕ) (hu : u < 8) (hv : v < 32) (hj : j < 128) :
      let z := u+8*v+256*j+32768*b
      z%8=u ∧ z/8%32=v ∧ z/256%128=j ∧ z/32768=b := by
    let z := u+8*v+256*j+32768*b
    have q : z/256 = j+128*b := by unfold z; omega
    have r : z/8 = v+32*(j+128*b) := by unfold z; omega
    change z%8=u ∧ z/8%32=v ∧ z/256%128=j ∧ z/32768=b
    rw [q, r, Nat.add_mul_mod_self_left, Nat.add_mul_mod_self_left,
      Nat.mod_eq_of_lt hv, Nat.mod_eq_of_lt hj]
    unfold z
    omega
  dsimp
  exact ⟨by omega, by omega, by omega, by omega, by omega, by omega,
    recover _ _ _ _ (by omega) (by omega) (by omega)⟩

/--
id: F1568
from: [I0230, I0112]
keywords: [sparse challenge, signed integer, accumulator, Fold response]

This applies to any subset of at most 31 signed contributions per
block across 373 polynomials of 32 blocks each.
-/
theorem narrow {K : Type*} (s : Finset K) (x : K → ℤ)
    (count : s.card ≤ 373 * 32 * 31) (small : ∀ i ∈ s, |x i| ≤ 4095) :
    |∑ i ∈ s, x i| ≤ 1515215520 ∧ 1515215520 < (2:ℤ)^31 := by
  refine ⟨(abs_sum_le_sum_abs _ _).trans ((sum_le_sum small).trans ?_), by norm_num⟩
  rw [sum_const, nsmul_eq_mul]
  omega

/--
id: F1569
from: [I0230, E01933]
keywords: [expert bank, zero padding, projection count, GGUF, Maverick]

The two routed blocks and a concatenation of the other pieces fit
the proposed point. Size the padded router and last vocabulary piece.
-/
theorem sizes :
    24*128*5120 = 15*(2:ℕ)^20 ∧ 24*128*8192 = 24*(2:ℕ)^20 ∧
    16*15+5*24+13 = (373:ℕ) ∧ 15+24+13 = (52:ℕ) ∧
    399676866560-386547056640+24*5120*(1024-128)+5120*(1024-320) =
      (13*(2:ℕ)^20 - 698368)*1024 ∧
    373*32*128*16 = (24444928:ℕ) ∧ 24*52*2^20*16 = (20937965568:ℕ) := by
  norm_num

/--
id: F1570
from: [I0230, F1559]
keywords: [slot verification, interactive error, shared challenges, terminal authentication]

Conditional on initial error tables of arity at most 26 and authentic
endpoints, twenty quadratic rounds cost a fixed false client at most
67 over the challenge field size including the initial check.
-/
theorem slot [Fintype F] [DecidableEq F] {m n : ℕ} (h : Good F 1) (s : S)
    (t : Fin m → Table n F) (small : ∀ i, (t i).arity ≤ 26) (bad : Entry.wrong t)
    (tree : Suffix.V F (m+n) → Batch F S 20) (init : Suffix.V F (m+n) → S → F)
    (start : ∀ x, init x s = Entry.mix t x)
    (a : Finset (Tape F m n 20))
    (pass : ∀ xy ∈ a, follow (tree xy.1) (init xy.1) xy.2 s = 0) :
    bound (Q F) 67 a :=
  risk h s t small bad tree init start a pass

end
end Akita.SingleRoot
