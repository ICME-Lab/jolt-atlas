import Akita.FoldedTwist
import Mathlib.Data.ZMod.Basic

/-! I0768. All lazy inputs are strictly below the machine radix.
Only the canonical output crosses the matrix-product boundary. -/
namespace Akita.LazyTwiddle

def table (B p w : ℕ) := w*B/p
def product (B p w x : ℕ) := x*w - x*table B p w/B*p
def trim (p x : ℕ) := if p ≤ x then x-p else x

/--
id: F5721
from: [I0768, E05430]
keywords: [Shoup multiplier, lazy multiplication, high word, quotient]

The quotient estimate is never high. Its remainder is below twice
the modulus, even if the input is close to the machine radix.
-/
theorem estimate (B p w x : ℕ) (hp : 0 < p) (hw : w < p) (hx : x < B) :
    table B p w < B ∧ x*table B p w/B*p ≤ x*w ∧ product B p w x < 2*p := by
  have pos : 0 < B := by omega
  let t := table B p w
  let q := x*t/B
  have ta : t*p ≤ w*B := Nat.div_mul_le_self _ _
  have tb : w*B < (t+1)*p := (Nat.div_lt_iff_lt_mul hp).mp (Nat.lt_succ_self _)
  have qa : q*B ≤ x*t := Nat.div_mul_le_self _ _
  have qb : x*t < (q+1)*B := (Nat.div_lt_iff_lt_mul pos).mp (Nat.lt_succ_self _)
  have a : q*p ≤ x*w := by
    apply Nat.le_of_mul_le_mul_right _ pos
    calc
      q*p*B = q*B*p := by ring
      _ ≤ x*t*p := Nat.mul_le_mul_right _ qa
      _ = x*(t*p) := mul_assoc _ _ _
      _ ≤ x*(w*B) := Nat.mul_le_mul_left _ ta
      _ = x*w*B := by ring
  have b : x*w < q*p + 2*p := by
    apply Nat.lt_of_mul_lt_mul_right (a:=B)
    calc
      x*w*B = x*(w*B) := mul_assoc _ _ _
      _ ≤ x*((t+1)*p) := Nat.mul_le_mul_left _ tb.le
      _ = (x*t+x)*p := by ring
      _ < ((q+1)*B+B)*p := Nat.mul_lt_mul_of_pos_right (Nat.add_lt_add qb hx) hp
      _ = (q*p+2*p)*B := by ring
  refine ⟨(Nat.div_lt_iff_lt_mul hp).mpr ?_,a,?_⟩
  · rw [mul_comm B p]
    exact Nat.mul_lt_mul_of_pos_right hw pos
  · change x*w-q*p < 2*p
    omega

/--
id: F5722
from: [I0768, F5721]
keywords: [low word, subtraction, canonical residue, lazy bound]

The wrapped low-word difference is the actual nonnegative product
remainder. This holds independently of the high words dropped.
-/
theorem low (B p w x : ℕ) (hp : 0 < p) (fit : 2*p ≤ B)
    (hw : w < p) (hx : x < B) :
    let q := x*table B p w/B
    (((x*w:ℕ):ℤ)%B - ((q*p:ℕ):ℤ)%B)%B = (product B p w x:ℤ) ∧
    (product B p w x : ZMod p) = (x:ZMod p)*w := by
  obtain ⟨_,h,s⟩ := estimate B p w x hp hw hx
  dsimp only
  constructor
  · rw [← Int.sub_emod,← Nat.cast_sub h]
    exact Int.emod_eq_of_lt (by omega) (by unfold product at s; omega)
  · rw [product,Nat.cast_sub h]
    simp

/--
id: F5723
from: [I0768, E05430]
keywords: [range reduction, conditional subtraction, lazy residue]

A single comparison and subtraction halves a double interval.
A multiple of the modulus preserves the field element.
-/
theorem halve (p m x : ℕ) (hx : x < 2*(m*p)) :
    trim (m*p) x < m*p ∧ (trim (m*p) x : ZMod p) = x := by
  unfold trim
  split
  · next h =>
      refine ⟨by omega,?_⟩
      rw [Nat.cast_sub h]
      simp
  · exact ⟨by omega,rfl⟩

/--
id: F5724
from: [I0768, F5721, F5722, F5723, F5718]
keywords: [butterfly, negacyclic transform, four residues, unsigned bias]

Both biased butterfly outputs remain representable and congruent
to the two field branches. The bias addition itself fits as well.
-/
theorem fly (B p w x y : ℕ) (hp : 0 < p) (fit : 4*p ≤ B)
    (hw : w < p) (hx : x < 4*p) (hy : y < 4*p) :
    let a := trim (2*p) x
    let b := product B p w y
    a+2*p < B ∧ b ≤ a+2*p ∧ a+b < 4*p ∧ a+2*p-b < 4*p ∧
      ((a+b:ℕ):ZMod p) = (x:ZMod p)+y*w ∧
      ((a+2*p-b:ℕ):ZMod p) = (x:ZMod p)-y*w := by
  obtain ⟨ha,va⟩ := halve p 2 x (by omega)
  have hb := (estimate B p w y hp hw (by omega)).2.2
  have vb := (low B p w y hp (by omega) hw (by omega)).2
  dsimp only
  refine ⟨by omega,by omega,by omega,by omega,?_,?_⟩
  · rw [Nat.cast_add,va,vb]
  · rw [Nat.cast_sub (by omega),Nat.cast_add,va,vb]
    simp

/--
id: F5725
from: [I0768, F5723, F5724]
keywords: [final canonicalization, matrix product input, twelve-bit and thirty-bit primes]

The final pair of subtractions restores the canonical word required
by the existing matrix-product accumulator.
-/
theorem finish (p x : ℕ) (hx : x < 4*p) :
    trim p (trim (2*p) x) < p ∧ (trim p (trim (2*p) x):ZMod p) = x := by
  obtain ⟨h,v⟩ := halve p 2 x (by omega)
  have t := halve p 1 (trim (2*p) x) (by omega)
  simpa only [one_mul,v] using t

end Akita.LazyTwiddle
