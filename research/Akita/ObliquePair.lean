import Akita.WeakPairs

/-! I0528. A determinant-65437 coupled pair with a fixed dictionary.
The quotient is recovered through two integer lifts on each separate word. -/
namespace Akita.ObliquePair
open WeakCheckpoint Finset
noncomputable section
variable {d : ℕ}
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩
local instance : Fact (Nat.Prime 65437) := ⟨SmallNorm.prime⟩

def div (a : ℤ) := (a+32718)/65437
def rem (a : ℤ) := a - 65437*div a
def mid (m n : ℤ) := rem (m+14570*n)
def first (m n : ℤ) := 256*div (m+14570*n) - 57*n
def second (m n : ℤ) := 9*div (m+14570*n) - 2*n
def Code (m n x y z u v : ℤ) : Prop :=
  |x| ≤ 32718 ∧ |y| ≤ 32718 ∧ |z| ≤ 32718 ∧
  m = x + 256*(y+65437*u) - 11*(z+65437*v) ∧
  n = -9*(y+65437*u) + 256*(z+65437*v)

/--
id: F3550
from: [I0528, F3013, E03708]
keywords: [oblique lattice, centered remainder, coupled rounding, determinant, odd modulus]

A simultaneous code exists for every integer input, including negative inputs.
-/
theorem make (m n : ℤ) :
    Code m n (mid m n) (rem (first m n)) (rem (second m n))
      (div (first m n)) (div (second m n)) := by
  have r (a) : |rem a| ≤ 32718 := by
    unfold rem div
    rw [abs_le]
    omega
  refine ⟨r _,r _,r _,?_,?_⟩ <;> dsimp [mid,rem,first,second] <;> ring

/--
id: F3551
from: [I0528, F3550, E03708]
keywords: [unique residue, lattice coset, coupled rounding, complete decoder]

Every valid code gives precisely the same three digits and both outputs.
-/
theorem unique (m n x y z u v : ℤ) (code : Code m n x y z u v) :
    x = mid m n ∧ y = rem (first m n) ∧ z = rem (second m n) ∧
    u = div (first m n) ∧ v = div (second m n) := by
  rcases code with ⟨hx,hy,hz,h,k⟩
  rw [abs_le] at hx hy hz
  have e : div (m+14570*n) = -2*(y+65437*u)+57*(z+65437*v) := by
    unfold div
    omega
  have a : first m n = y+65437*u := by unfold first; rw [e,k]; ring
  have b : second m n = z+65437*v := by unfold second; rw [e,k]; ring
  rw [a,b]
  unfold mid rem div
  omega

/--
id: F3552
from: [I0528, F3550, E03708, E03709]
keywords: [adjugate, determinant, virtual low word, squared prime, inverse equation]

Two scalar adjugate equations suffice for the original integer pair.
-/
theorem invert (m n x y z u v : ℤ) (hx : |x| ≤ 32718)
    (hy : |y| ≤ 32718) (hz : |z| ≤ 32718)
    (a : 256*(m-x)+11*n-65437*y = 4282000969*u)
    (b : 9*(m-x)+256*n-65437*z = 4282000969*v) :
    Code m n x y z u v := by
  exact ⟨hx,hy,hz,by linarith,by linarith⟩

/--
id: F3553
from: [I0528, F3015, F3550, E03708]
keywords: [nearest rounding, signed error, determinant, head pair, oblique lattice]

The two absolute error limits are in units of the squared prime.
-/
theorem error (m n x y z u v : ℤ) (code : Code m n x y z u v) :
    |256*m+11*n-4282000969*u| ≤ 2149343574 ∧
    |9*m+256*n-4282000969*v| ≤ 2141262228 := by
  rcases code with ⟨hx,hy,hz,h,k⟩
  rw [abs_le] at hx hy hz
  rw [h,k,abs_le,abs_le]
  omega

/--
id: F3554
from: [I0528, F3552, E03709]
keywords: [adjugate, integer numerator, headroom, squared prime]

The adjusted numerator bounds use no prior estimate of a field quotient.
-/
theorem before (m n x y z : ℤ) (hm : |m| ≤ 2^47) (hn : |n| ≤ 2^47)
    (hx : |x| ≤ 32718) (hy : |y| ≤ 32718) (hz : |z| ≤ 32718) :
    |256*(m-x)+11*n-65437*y| ≤ 2^56 ∧ |9*(m-x)+256*n-65437*z| ≤ 2^56 := by
  rw [abs_le] at hm hn hx hy hz
  rw [abs_le,abs_le]
  omega

private theorem times (z : Fin (size d) → ℤ) :
    WeakDivision.image P (fun i => 65437*z i) = 65437 * WeakDivision.image P z := by
  let u : Fin (size d) → F := fun i => (z i:F)
  have e := WeakCheckpoint.scalar u (fun i => 65437*z i) (by intro i; simp [u])
  rw [WeakTags.repack u z (by intro i; rfl)] at e
  exact e.symm

/--
id: F3555
from: [I0528, F0049, F3222, F3223, F3240, F3245, F3524, E03709]
keywords: [Akita, weak opening, prime power, two lifts, coefficient packing, integer quotient]

For the concrete short product, lift a q² equation by clearing q twice.
The same multiplier can serve both steps on the original carrier.
-/
theorem square (v : Fin (size d) → F) (b : Fin (size d) → ℤ)
    (root : Short v) (hb : ∀ i, |b i| ≤ 2^56)
    (eq : ∀ i, (b i:F) = 4282000969 * v i) :
    ∀ i, ∃ u : ℤ, b i = 4282000969*u ∧ v i = (u:F) := by
  obtain ⟨a,z,ne,ha,hz,weak⟩ := root
  let w := fun i => 65437*v i
  have rep : pack w = 65437 * pack v := by
    rw [WeakTags.repack w (fun i => 65437*WeakCheckpoint.repr v i)
      (by intro i; simp [w,WeakCheckpoint.repr]),times]
    rfl
  have firstScale := WeakCheckpoint.scalar w b (by intro i; rw [eq]; unfold w; ring)
  have firstProduct : WeakDivision.image P a * pack w =
      WeakDivision.image P (fun i => 65437*z i) := by
    rw [rep,times,←weak]
    ring
  have hn : ¬65437 ∣ (2:ℕ)^(d+3) := fun h =>
    (by decide : ¬65437 ∣ (2:ℕ)) (SmallNorm.prime.dvd_of_dvd_pow h)
  have h : ∀ i, (65437:ℤ) ∣ b i := by
    have cle := PackedDivision.clear (P:=P) (q:=65437) d a b (fun i => 65437*z i)
      (pack w) 102 (2^56) (65437*1108343775) (by decide)
      ⟨8179,by decide⟩ hn 572 SmallNorm.widths.1 ne ha hb
      (by intro i; have hh := abs_le.mp (hz i); change |65437*z i| ≤ _; rw [abs_le]; omega)
      (by decide) (by decide) firstProduct (by norm_num; exact firstScale)
    simpa only [Nat.cast_ofNat] using cle
  choose t ht using h
  have bound (i) : |t i| ≤ 2^41 := by
    have h1 := abs_le.mp (hb i)
    have h2 := ht i
    rw [abs_le]
    omega
  have field (i) : (t i:F) = 65437*v i := by
    have e := eq i
    rw [ht] at e
    push_cast at e
    apply mul_left_cancel₀ (by decide : (65437:F) ≠ 0)
    rw [e]
    ring
  have h2 : ∀ i, (65437:ℤ) ∣ t i := by
    have cle := PackedDivision.clear (P:=P) (q:=65437) d a t z
      (pack v) 102 (2^41) 1108343775 (by decide)
      ⟨8179,by decide⟩ hn 572 SmallNorm.widths.1 ne ha bound hz
      (by decide) (by decide) weak (by norm_num; exact WeakCheckpoint.scalar v t field)
    simpa only [Nat.cast_ofNat] using cle
  intro i
  obtain ⟨u,hu⟩ := h2 i
  refine ⟨u,by rw [ht,hu]; ring,?_⟩
  have e := field i
  rw [hu] at e
  push_cast at e
  exact mul_left_cancel₀ (by decide : (65437:F) ≠ 0) e.symm

/--
id: F3556
from: [I0528, F3016, F3552, E03708, E03709]
keywords: [linear projection, two virtual digits, shared source, paired rotation]

One endpoint on both virtual lows has a linear transpose to the
numerators, the two outputs and the shared digit over any field.
-/
theorem terminal {K : Type*} [CommRing K] (m n x y z u v p r : K)
    (a : 256*(m-x)+11*n-65437*y = 4282000969*u)
    (b : 9*(m-x)+256*n-65437*z = 4282000969*v) :
    65437*(p*y+r*z) = (256*p+9*r)*(m-x)+(11*p+256*r)*n-4282000969*(p*u+r*v) := by
  linear_combination -p*a -r*b

end
end Akita.ObliquePair
