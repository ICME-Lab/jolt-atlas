import Akita.NormLattice
import Akita.GuardedPair

/-! I0481. One output rounding for both value projections. -/
namespace Akita.VirtualValue
open Finset Readback NormLattice
variable {I J C H : Type*} [Fintype I] [Fintype J] [Fintype C] [Fintype H]

/--
id: F3286
from: [I0481, F3264, E03403]
keywords: [dual lattice, modular inner product, norm polarization, weight quantization]

Divisibility of three squared lengths yields one cross divisibility.
-/
theorem polar (x y : C → ℤ) (d : ℤ) (hx : 2*d ∣ len x) (hy : 2*d ∣ len y)
    (ha : 2*d ∣ len (x+y)) : d ∣ dot x y := by
  have e : len (x+y)-len x-len y=2*dot x y := by
    simp only [len,Pi.add_apply,dot,← sum_sub_distrib,mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  obtain ⟨u,hu⟩ := dvd_sub (dvd_sub ha hx) hy
  exact ⟨u,by linarith⟩

/--
id: F3287
from: [I0481, F2962, F3273, E03401, E03402]
keywords: [virtual value, grouped query attention, contracted weight, terminal read]

The two matrix reads compose without a rounded value source.
The row and the value matrix may vary across heads.
-/
theorem project {R : Type*} [CommRing R] (o : H → C → R) (w : H → I → C → R)
    (a : H → J → R) (x : J → I → R) :
    (∑ h, ∑ c, o h c * ∑ j, a h j * ∑ i, w h i c * x j i) =
      ∑ h, ∑ j, a h j * ∑ i, dot (o h) (w h i)*x j i := by
  apply sum_congr rfl
  intro h _
  simp only [dot,mul_sum,sum_mul]
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F3288
from: [I0481, F3286, F3287, E03403]
keywords: [model registration, virtual value, integer divisibility, shared key groups]

An entrywise check on the registered matrix products suffices for
every input and any integer attention weights.
-/
theorem divisible (o : H → C → ℤ) (w : H → I → C → ℤ)
    (a : H → J → ℤ) (x : J → I → ℤ) (d : ℤ)
    (test : ∀ h i, d ∣ dot (o h) (w h i)) :
    d ∣ ∑ h, ∑ c, o h c * ∑ j, a h j * ∑ i, w h i c * x j i := by
  rw [project]
  exact dvd_sum fun h _ => dvd_sum fun _ _ =>
    dvd_mul_of_dvd_right (dvd_sum fun i _ => dvd_mul_of_dvd_left (test h i) _) _

/--
id: F3289
from: [I0481, F3265, F3277, F3288, E03403, E03419]
keywords: [residual update, exact rounding, bilinear divisor, field cancellation]

Apply the signed budget only to the reduced integer numerator.
The larger raw value need not admit a unique lift.
-/
theorem update {p : ℕ} [Fact p.Prime] (q : ℕ) (d n r x y a b k B : ℤ)
    (nz : (d:ZMod p) ≠ 0) (dv : d ∣ n) (hq : 0 < q)
    (hx : -32768 ≤ x ∧ x < 32768) (hy : -32768 ≤ y ∧ y < 32768)
    (hd : |b-a| ≤ k) (hr : 0 ≤ r ∧ r < q) (hn : |n/d| ≤ B)
    (room : B+(q:ℤ)/2+(q:ℤ)*(65536*k+65535) < p)
    (eqn : (n:ZMod p) = (d:ZMod p) *
        ((q:ZMod p) * ((y+65536*b-(x+65536*a) : ℤ):ZMod p) + r - (((q:ℤ)/2:ℤ):ZMod p))) :
    y+65536*b-(x+65536*a) = (n/d+(q:ℤ)/2)/(q:ℤ) := by
  have e : ((n:ℤ):ZMod p) = (d:ZMod p)*((n/d:ℤ):ZMod p) := by
    rw [← Int.cast_mul,Int.mul_ediv_cancel' dv]
  apply ValueDirection.update q _ r x y a b k B hq hx hy hd hr hn room (P:=p)
  rw [Int.cast_sub,Int.cast_add,mul_left_cancel₀ nz (e.symm.trans eqn)]
  ring

end Akita.VirtualValue
