import Akita.Q4Bags

/-! I0788. The two binary exponent reconstructions of ranges.rs. -/
namespace Akita.Q4Powers
open Q4Field Q4Words Q4Bags Finset
open scoped Q4Field
noncomputable section
variable {F : Type} [CommMonoid F]

def reverse : (n : ℕ) → (Fin n → F) → F
  | 0,_ => 1
  | n+1,a =>
    let x := reverse n (fun i => a i.succ)
    x*x*a 0

/--
id: F6013
from: [I0788, F5998]
keywords: [binary exponents, squaring chain, reverse accumulation, count planes]

Folding the higher planes first and squaring at each lower plane
works for arbitrary monoid values, including zero in a field.
-/
theorem powers (n : ℕ) (a : Fin n → F) :
    reverse n a=∏ i, a i ^ (2^i.val : ℕ) := by
  induction n with
  | zero => simp [reverse]
  | succ n ih =>
    rw [reverse,Fin.prod_univ_succ,ih]
    simp only [Fin.val_zero,pow_zero,pow_one,Fin.val_succ,pow_succ (2:ℕ),pow_mul,
      sq,prod_mul_distrib]
    exact mul_comm ..

def counted (d : Layout) (u : Tensor) (b : Bool) : Col → E :=
  fun j => u b (d.index false j)

/--
id: F6014
from: [I0788, F6013, F5999]
keywords: [two alphabets, binary exponents, word product, independent count arrays]

The product of the two reverse folds is the exact right hand side
of the range check in F5999. The other halves remain uncombined.
-/
theorem both (d : Layout) (u : Tensor) :
    reverse 32 (counted d u false)*reverse 32 (counted d u true)=
      ∏ j ∈ planes, (bin d u false j)^power j := by
  simp only [powers,planes,bin,counted,mul_pow,power,prod_mul_distrib]

end
end Akita.Q4Powers
