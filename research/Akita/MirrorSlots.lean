import Akita.SignProducts
import Mathlib.Data.Fintype.CardEmbedding
import Mathlib.Data.Fintype.BigOperators

/-! I0709. Allow arbitrary row sets and implicit zero padding in
the complementary quadratic test from I0359. -/
namespace Akita.MirrorSlots
open RowCheck SignProducts Finset
noncomputable section
variable {I F : Type*} {n : ℕ} [Field F]

def addr (a : I → Row n) (j : I × Bool) : Row n :=
  if j.2 then SignProducts.flip (a j.1) else a j.1

/--
id: F5193
from: [I0359, I0709, F2483, F2488, E05045]
keywords: [complementary addresses, tagged rows, disjoint endpoints, arbitrary subset]

Adding one bit separates the rows from their complements.
-/
theorem inject {a : I → Row n} (ha : Function.Injective a) :
    Function.Injective (addr (fun i => Fin.cons false (a i))) := by
  rintro ⟨i,b⟩ ⟨j,c⟩ eq
  have tag := congrFun eq 0
  have tail (k : Fin n) := congrFun eq k.succ
  cases b <;> cases c <;> simp [addr,SignProducts.flip] at tag tail ⊢
  · exact ha (funext tail)
  · exact ha (funext tail)

variable [Fintype I]

/--
id: F5194
from: [I0359, I0709, F5193, E05045]
keywords: [minimum address width, paired injection, unpadded rows, Boolean cube]

There is no power of two requirement on the actual row count.
-/
theorem width (I : Type*) [Fintype I] (n : ℕ) :
    (∃ a : I → Row (n+1), Function.Injective (addr a)) ↔ Fintype.card I≤2^n := by
  constructor
  · rintro ⟨a,h⟩
    have z := Fintype.card_le_of_injective _ h
    rw [Fintype.card_prod,Fintype.card_bool,Fintype.card_fun,Fintype.card_bool,
      Fintype.card_fin,pow_succ] at z
    omega
  · intro h
    have sz : Fintype.card I≤Fintype.card (Row n) := by
      rw [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin]
      exact h
    obtain ⟨a⟩ := Function.Embedding.nonempty_of_card_le sz
    exact ⟨_,inject a.injective⟩

def place (a : I → Row n) (u v : I → F) (t : Row n) : F :=
  ∑ j : I × Bool, if addr a j=t then (if j.2 then v j.1 else u j.1) else 0

/--
id: F5195
from: [I0359, I0709, F2485, E05045]
keywords: [padding by zero, row coefficient, paired endpoint, recovery]

Both coefficients remain individually readable with any injective
choice of complementary addresses.
-/
theorem read (a : I → Row n) (ha : Function.Injective (addr a)) (u v : I → F) (i : I) :
    place a u v (a i)=u i ∧ place a u v (SignProducts.flip (a i))=v i := by
  classical
  have eq (j : I × Bool) :
      place a u v (addr a j)=(if j.2 then v j.1 else u j.1) := by
    unfold place
    simp only [ha.eq_iff]
    simp
  exact ⟨eq (i,false),eq (i,true)⟩

/--
id: F5196
from: [I0359, I0709, F2483, F2484, E05045]
keywords: [weighted pair, sum over padding, endpoint evaluation, diagonal test]

Sparse placement need never be materialized for a weighted sum.
-/
theorem dot (a : I → Row n) (u v : I → F) (w : Row n → F) :
    (∑ j, place a u v j*w j) = ∑ i, (u i*w (a i)+v i*w (SignProducts.flip (a i))) := by
  unfold place
  simp only [sum_mul]
  rw [sum_comm]
  simp only [ite_mul,zero_mul]
  simp [Fintype.sum_prod_type,addr,add_comm]

end
end Akita.MirrorSlots
