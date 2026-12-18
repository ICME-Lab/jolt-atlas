import Akita.TileTags
import Akita.AxisTransfer

/-! I0773. A binary word has no other pair of binary words
with the same midpoint. Use the ordinary two-table result
on the space of bounded sums, including equal summands. -/
namespace Akita.HeadMidpoint
open Finset TileTags
noncomputable section
variable {T J F : Type*} [Field F] {n : ℕ}
variable (a : T → Fin n → ℕ) (small : ∀ h i, a h i ≤ 1)
variable (inj : Function.Injective a)

/--
id: F5768
from: [I0773, F5642, E05469]
keywords: [binary head, three-way equality, midpoint, complementary tags]

Two binary coordinates with average zero or one must both
equal that average. Apply this to an injective owner code.
-/
theorem binary (g h p : T) (tiny : ∀ v i, a v i ≤ 1) (faithful : Function.Injective a) :
    (∀ i, 2*a g i = a h i + a p i) ↔ g=h ∧ g=p := by
  constructor
  · intro hit
    have eq (i : Fin n) : a g i = a h i ∧ a g i = a p i := by
      have x := hit i
      have y := tiny g i
      have z := tiny h i
      have w := tiny p i
      omega
    exact ⟨faithful (funext fun i => (eq i).1),faithful (funext fun i => (eq i).2)⟩
  · rintro ⟨rfl,rfl⟩ i
    omega

abbrev Codes (a : T → Fin n → ℕ) :=
  {v : Fin n → ℕ // ∃ g h, v = fun i => a g i + a h i}
def pair (g h : T) : Codes a := ⟨fun i => a g i+a h i,g,h,rfl⟩
def digits (c : Codes a) : Fin n → ℕ := c.val

include small in
/--
id: F5769
from: [I0773, F5768]
keywords: [pair codes, exponent cap, product grid, bounded sums]

Every valid sum has coordinates between zero and two.
The representation may have several ordered preimages.
-/
theorem cap (k : Codes a) (i : Fin n) : digits a k i ≤ 2 := by
  obtain ⟨v,g,h,rfl⟩ := k
  exact Nat.add_le_add (small g i) (small h i)

include small inj in
/--
id: F5770
from: [I0773, F5768, F5769]
keywords: [pair image, midpoint-free set, exact diagonal]

Testing two derived codewords suffices for the three identities.
-/
theorem equal (g h p : T) : pair a g g=pair a h p ↔ g=h ∧ g=p := by
  rw [← binary a g h p small inj,Subtype.ext_iff,funext_iff]
  simp only [pair,two_mul]

variable (s : Finset J) (g h p : J → T) (v : J → F) (t : F)
def watch (r : Fin n → F) :=
  (∑ j ∈ s, v j * (value r (a (g j)))^2 *
    (value r (fun i => 1-a (h j) i) * value r (fun i => 1-a (p j) i))) -
    t * (value r (fun _ => 1))^2

include small in
/--
id: F5771
from: [I0773, F5644, F5769]
keywords: [tag factorization, paired powers, zero evaluation, three heads]

The two key-side complements are multiplicative. There is no
inverse, including on the zero coordinates of the challenge.
-/
theorem factor (r : Fin n → F) :
    watch a s g h p v t r =
    check (fun _ => 2) (digits a) s (fun j => pair a (g j) (g j))
      (fun j => pair a (h j) (p j)) v t r := by
  have self (u : Fin n → ℕ) :
      value r (fun i => u i+u i) = value r u ^2 := by
    simp [value,pow_add,prod_mul_distrib,sq]
  have other (x y : T) :
      value r (fun i => 2-(a x i + a y i)) =
        value r (fun i => 1-a x i) * value r (fun i => 1-a y i) := by
    have eq (i : Fin n) : 2-(a x i+a y i)=1-a x i+(1-a y i) := by
      have hx := small x i
      have hy := small y i
      omega
    simp [value,eq,pow_add,prod_mul_distrib]
  have two : value r (fun _ => 2) = value r (fun _ => 1)^2 := self fun _ => 1
  simp only [check,watch,digits,pair,two,other,self]

include small inj in
/--
id: F5772
from: [I0773, F5645, F5770, F5771, E05468]
keywords: [honest support, fixed owner, diagonal test, completeness]

The full polynomial agrees with the single advertised monomial
when every nonzero term is correctly owned.
-/
theorem complete (good : ∀ j ∈ s, v j ≠ 0 → g j=h j ∧ g j=p j) (r : Fin n → F) :
    watch a s g h p v (∑ j ∈ s, v j) r = 0 := by
  rw [factor a small]
  exact TileTags.honest _ _ _ _ _ _ (cap a small) Subtype.val_injective
    (fun j hj hx => (equal a small inj _ _ _).mpr (good j hj hx)) r

include small inj in
/--
id: F5773
from: [I0773, F5647, F5770, F5771]
keywords: [conditional grid error, triple tags, head code weight, constant weight]

Charge twice the center length and twice the spread of the
word weights. With constant-weight words the spread vanishes.
-/
theorem risk [DecidableEq T] [DecidableEq F] (z : ℕ)
    (spread : ∀ x y, (∑ i, a x i) ≤ (∑ i, a y i)+z)
    (bad : (∑ j ∈ s, if g j=h j ∧ g j=p j then v j else 0) ≠ t) (S : Finset F) :
    #{r ∈ Fintype.piFinset (fun _ : Fin n => S) | watch a s g h p v t r = 0} /
      (#S^n : ℚ≥0) ≤ ((2*n+2*z : ℕ) : ℚ≥0) / #S := by
  classical
  have cost (x y : Codes a) : (∑ i, digits a x i) ≤ (∑ i, digits a y i) + 2*z := by
    obtain ⟨_,a₁,a₂,rfl⟩ := x
    obtain ⟨_,b₁,b₂,rfl⟩ := y
    simp only [digits,sum_add_distrib]
    have f := spread a₁ b₁
    have l := spread a₂ b₂
    omega
  have wrong : (∑ j ∈ s, if pair a (g j) (g j) = pair a (h j) (p j) then v j else 0) ≠ t := by
    simpa only [equal a small inj] using bad
  have k := TileTags.risk (fun _ => 2) (digits a) s (fun j => pair a (g j) (g j))
    (fun j => pair a (h j) (p j)) v t (cap a small) Subtype.val_injective (2*z) cost wrong S
  simpa only [factor a small,Finset.sum_const,Finset.card_univ,Fintype.card_fin,
    smul_eq_mul,show n*2=2*n by omega] using k

end
end Akita.HeadMidpoint
