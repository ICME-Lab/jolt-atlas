import Akita.Q4Store

/-! I0801. Relate ordered streams of signed entries to MLEs
with the fastest varying coordinate first. -/
namespace Akita.Q4Axes
open Q4Field Q4Bits Q4Packing Q4Linear Q4Grid Q4Interval Suffix Finset EntryPrices
open scoped Q4Field
noncomputable section
variable {n m : ℕ}

def fold (x : V E n) (a : ℕ → E) := ∑ i : Fin (2^n), a i.val*wt x i.val
def split (n m : ℕ) : Fin (2^m) × Fin (2^n) ≃ Fin (2^(n+m)) :=
  finProdFinEquiv.trans (finCongr (by rw [Nat.add_comm n m,pow_add]))

/--
id: F6371
from: [I0801, F6161, F6266]
keywords: [indexed projection, numeric address, equality weights]

Numerical projection in increasing order is exactly the Boolean
projection under the terminal address map.
-/
theorem numeric (x : V E n) (a : ℕ → E) : project (a ∘ nat) x=fold x a := by
  rw [project,← Equiv.sum_comp (cube n)]
  simp only [Function.comp_apply,nat,Equiv.symm_apply_apply]
  rfl

/--
id: F6372
from: [I0801, F6160, F6371]
keywords: [multilinear sum, low axes, high axes, numeric array]

Project the low axes of an array first. No padding is inserted.
-/
theorem block (x : V E (n+m)) (a : ℕ → E) :
    fold x a=fold (tail n m x) (fun j => fold (head n m x) (fun i => a (2^n*j+i))) := by
  rw [fold,← Equiv.sum_comp (split n m),Fintype.sum_prod_type,fold]
  refine sum_congr rfl fun j _ => ?_
  rw [fold,sum_mul]
  refine sum_congr rfl fun i _ => ?_
  have e : (split n m (j,i)).val=2^n*j.val+i.val := Nat.add_comm _ _
  simp only [e,cut _ _ _ i.isLt,mul_assoc]

/--
id: F6373
from: [I0801, F6162, F6371]
keywords: [mass, public intercept, scalar term, digital grid]

The price of a constant minus a weighted array distributes
over the array with no factor depending on its length.
-/
theorem intercept (x : V E n) (a : ℕ → E) (g u : E) :
    u*(g-fold x a)=∑ i : Fin (2^n), wt x i.val*(u*(g-a i.val)) := by
  simp only [fold,mul_sub,sum_sub_distrib,← sum_mul,mul_sum]
  rw [Q4Bits.mass x,one_mul]
  congr 1
  exact sum_congr rfl fun _ _ => by ring

/--
id: F6374
from: [I0801, F6163, F6372]
keywords: [last bit, operation selector, linear interpolation, shared cells]

The last coordinate folds corresponding addresses from the two
halves. Its value is unrestricted.
-/
theorem high (x : V E (n+1)) (a : ℕ → E) :
    fold x a=fold (head n 1 x) (fun i =>
      (1-tail n 1 x 0)*a i+tail n 1 x 0*a (2^n+i)) := by
  rw [block (n:=n) (m:=1),fold]
  have z : wt (tail n 1 x) 0=1-tail n 1 x 0 := by
    simp [wt,RowCheck.eqWeight,Q4Scatter.bits]
  have o : wt (tail n 1 x) 1=tail n 1 x 0 := by
    simp [wt,RowCheck.eqWeight,Q4Scatter.bits]
  change (∑ i : Fin 2, fold (head n 1 x) (fun j => a (2^n*i.val+j))*
    wt (tail n 1 x) i.val)=_
  rw [Fin.sum_univ_two]
  simp only [Fin.val_zero,Fin.val_one,z,o,mul_zero,zero_add,mul_one,fold,sum_mul,
    ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

def flat (p : Fin n → Plane) (t : Pos → E) (l : Lane → E) (v : Fin n → E) :
    Grid := ⟨t,l,n,p,fun i _ => v i⟩

/--
id: F6375
from: [I0801, F6242, F6248, F6262]
keywords: [uniform chunk, grid, signed, 512 lanes, arbitrary planes]

A grid call with equal weights on all chunks is a sum in
plane, time and lane order, even when planes repeat.
-/
theorem uniform (p : Fin n → Plane) (t : Pos → E) (l : Lane → E)
    (v : Fin n → E) (a : Coef) :
    pay a (grid (flat p t l v))=∑ j, ∑ i, ∑ k, t i*l k*v j*a (p j,i,k) := by
  rw [grid,scatter]
  simp only [Fintype.sum_prod_type]
  refine sum_congr rfl fun j _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [← Equiv.sum_comp Q4Height.chunk,Fintype.sum_prod_type]
  refine sum_congr rfl fun b _ => sum_congr rfl fun k _ => ?_
  have h : Q4Height.chunk (b,k)=loc b k := Fin.ext (Nat.add_comm _ _)
  rw [h]
  rfl

end
end Akita.Q4Axes
