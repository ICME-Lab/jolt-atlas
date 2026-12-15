import Akita.GroupedAddress
import Akita.MarkedRead
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.LinearAlgebra.Dimension.Constructions

/-! I0284. Move the quadratic reduction onto physical rather than
logical heads. Separate the rank on free inputs from proof costs. -/
namespace Akita.PhysicalKeys
open Finset Module Readback
noncomputable section

variable {F H G I D J : Type*} [Field F] [Fintype H] [Fintype G] [DecidableEq G]
  [Fintype I] [Fintype D] [Fintype J] {n : ℕ}

def column (g : H → G) (a : H → I → I → F) (q : H → I → D → F) (z : G) (j : I) (c : D) :=
  ∑ h, if g h=z then ∑ i, a h i j * q h i c else 0

/--
id: F1942
from: [I0284, F1847, E02328]
keywords: [grouped query attention, physical key, bilinear form, transpose]

The scalar score claim needs one product per physical key
entry after summing the weighted queries. The head map is arbitrary. -/
theorem physical (g : H → G) (a : H → I → I → F)
    (q : H → I → D → F) (k : G → I → D → F) :
    (∑ h, ∑ i, ∑ j, a h i j * dot (q h i) (k (g h) j)) =
    ∑ z, ∑ j, ∑ c, column g a q z j c * k z j c := by
  calc
    _ = ∑ h, ∑ j, ∑ c, (∑ i, a h i j * q h i c) * k (g h) j c := by
      refine sum_congr rfl fun h _ => ?_
      rw [sum_comm]
      refine sum_congr rfl fun j _ => ?_
      simp only [dot,mul_sum,sum_mul,mul_assoc]
      rw [sum_comm]
    _ = ∑ j, ∑ c, ∑ h, (∑ i, a h i j * q h i c) * k (g h) j c := by
      rw [sum_comm]
      exact sum_congr rfl fun _ _ => sum_comm
    _ = _ := by
      rw [sum_comm (f:=fun z j => ∑ c, column g a q z j c * k z j c)]
      refine sum_congr rfl fun j _ => ?_
      rw [sum_comm (f:=fun z c => column g a q z j c * k z j c)]
      exact sum_congr rfl fun c _ => GroupedAddress.heads g
        (fun h => ∑ i, a h i j * q h i c) (fun z => k z j c)

/--
id: F1943
from: [I0284, F1942, E02328]
keywords: [shared head projection, causal prefix, adjoint, common channel]

At the random key endpoint transpose the claim back to Q with
a single channel projection for every head. -/
theorem endpoint (g : H → G) (a : H → I → I → F) (q : H → I → D → F)
    (u : G → F) (w : I → F) (v : D → F) :
    (∑ z, ∑ j, ∑ c, column g a q z j c * (u z*w j*v c)) =
      ∑ h, ∑ i, u (g h)*(∑ j, a h i j*w j)*dot v (q h i) := by
  rw [← physical g a q (fun z j c => u z*w j*v c)]
  refine sum_congr rfl fun h _ => sum_congr rfl fun i _ => ?_
  rw [mul_sum,sum_mul]
  refine sum_congr rfl fun j _ => ?_
  simp only [dot,mul_sum]
  exact sum_congr rfl fun c _ => by ring

def center [DecidableEq I] (a : I → I → F) (p : I → I) (i j : I) :=
  (if p i=j then ∑ k, a i k else 0) - a i j

/--
id: F1944
from: [I0284, F0696, E02328, E02330]
keywords: [maximum reference, selected key, centered matrix, row sum]

Centering on a reference adds the row mass at just one index.
The formula holds even before showing the reference is maximal. -/
theorem reference [DecidableEq I] (a : I → I → F) (p : I → I) (v : I → F) (i : I) :
    (∑ j, a i j * (v (p i)-v j)) = ∑ j, center a p i j * v j := by
  simp only [center,sub_mul,mul_sub,sum_sub_distrib,ite_mul,zero_mul]
  rw [← sum_mul]
  simp

/--
id: F1945
from: [I0284, F0691, F0692, E02328]
keywords: [causal suffix, diagonal center, query coefficient]

With the diagonal reference a column of centered coefficients
needs one row mass and the original two suffix scans. -/
theorem suffix (l h d b v : Fin n → F) (j : Fin n) :
    (∑ i, v i * center (coeff l h d b) id i j) =
      v j * mass l h d b j - pull l h d b v j := by
  simp only [center,id_eq,mul_sub,sum_sub_distrib,mul_ite,mul_zero,rowMass]
  rw [suffixRead]
  simp

/--
id: F1946
from: [I0284, F0691, F1944, E02328, E02330]
keywords: [causal prefix, physical key, address endpoint, high diagonal]

The endpoint on an arbitrary reference needs only one
address read besides the two ordinary prefix sums. -/
theorem forward (l h d b v : Fin n → F) (p : Fin n → Fin n) (i : Fin n) :
    (∑ j, center (coeff l h d b) p i j*v j) =
      mass l h d b i*v (p i) -
        (l i*(∑ j, if j ≤ i then b j*v j else 0)
        +h i*(∑ j, if j < i then b j.rev*v j else 0)+d i*v i) := by
  rw [← reference]
  simp only [mul_sub,sum_sub_distrib]
  rw [← sum_mul,rowMass]
  congr 1
  simp only [coeff,add_mul,ite_mul,zero_mul,sum_add_distrib,mul_sum,mul_ite,mul_zero,mul_assoc]
  simp

/--
id: F1947
from: [I0284, F1944, E02329]
keywords: [constant key, gauge, causal attention, reference shift]

Subtracting one common key value removes a coordinate from
each channel independently. -/
theorem subtract [DecidableEq I] (a : I → I → F) (p : I → I) (v : I → F) (i k : I) :
    (∑ j, center a p i j*v j) =
      ∑ j ∈ univ.erase k, center a p i j*(v j-v k) := by
  have z := reference a p (fun j => v j-v k) i
  simp only [sub_sub_sub_cancel_right] at z
  rw [← reference,z]
  conv => lhs; rw [← sum_erase_add _ _ (mem_univ k)]
  simp

/--
id: F1948
from: [I0284, E02329]
keywords: [strict prefix, triangular matrix, diagonal pivot, causal mask]

For a causal coefficient matrix the centered diagonal pivot
is exactly the strict prefix sum. -/
theorem pivot (a : Fin n → Fin n → F) (i : Fin n) (h : ∀ j, i<j → a i j=0) :
    center a id i i = ∑ j, if j < i then a i j else 0 := by
  simp only [center,id_eq,ite_true]
  rw [sub_eq_iff_eq_add]
  conv => lhs; rw [← sum_erase_add _ _ (mem_univ i)]
  congr 1
  conv => rhs; rw [← sum_erase_add _ _ (mem_univ i)]
  simp only [lt_self_iff_false,if_false,add_zero]
  apply sum_congr rfl
  intro j hj
  rcases lt_or_gt_of_ne (mem_erase.mp hj).1 with q|q
  · simp [q]
  · simp [q.not_gt,h j q]

def transform (a : I → I → F) : (I → F) →ₗ[F] (I → F) where
  toFun v i := ∑ j, a i j * v j
  map_add' x y := by ext; simp [mul_add,sum_add_distrib]
  map_smul' c x := by ext; simp [mul_sum,mul_left_comm]

/--
id: F1949
from: [I0284, F1948, E02329]
keywords: [block triangular, rank, strict prefix, physical heads]

A nonzero diagonal in each selected row suffices, including
many heads and channels sharing the same time rank. -/
theorem triangular (a : I → I → F) (time : I → ℕ)
    (diag : ∀ i, a i i ≠ 0)
    (other : ∀ i j, i≠j → time i ≤ time j → a i j=0) :
    Function.Injective (transform a) := by
  classical
  apply (injective_iff_map_eq_zero _).mpr
  intro v h
  by_contra ne
  have ex : (univ.filter fun i => v i ≠ 0).Nonempty := by
    by_contra! g
    apply ne
    ext i
    have n := filter_eq_empty_iff.mp g (mem_univ i)
    simpa using n
  obtain ⟨i,hi,lo⟩ := exists_min_image _ time ex
  have vi := (mem_filter.mp hi).2
  have e : (∑ j, a i j*v j)=0 := congrFun h i
  rw [sum_eq_single i] at e
  · exact mul_ne_zero (diag i) vi e
  · intro j _ nj
    by_cases vj : v j=0
    · rw [vj,mul_zero]
    · rw [other i j nj.symm (lo j (mem_filter.mpr ⟨mem_univ _,vj⟩)),zero_mul]
  · simp

/--
id: F1950
from: [I0284, F1891, F1949, E02187, E02329]
keywords: [multiplicative complexity, mixed linear forms, polarization, quadratic rank]

Even products of two arbitrary mixed linear forms need at
least one scalar multiplication per independent pivot. Free
affine terms and an arbitrary function of the first side are allowed. -/
theorem products (M : (I → F) →ₗ[F] (I → F)) (inj : Function.Injective M)
    (U V : ((I → F) × (I → F)) →ₗ[F] (J → F))
    (L : ((I → F) × (I → F)) →ₗ[F] F) (rest : (I → F) → F)
    (eq : ∀ x, dot x.1 (M x.2) + rest x.1 =
      L x + ∑ j, U x j * V x j) :
    Fintype.card I ≤ Fintype.card J := by
  classical
  have onto : Function.Surjective M := LinearMap.injective_iff_surjective.mp inj
  have one : Function.Injective (U.prod V) := by
    apply (injective_iff_map_eq_zero _).mpr
    rintro ⟨x,y⟩ h
    have u0 : U (x,y)=0 := congrArg Prod.fst h
    have v0 : V (x,y)=0 := congrArg Prod.snd h
    have pol (z : (I → F) × (I → F)) :
        dot ((x,y)+z).1 (M ((x,y)+z).2) + rest ((x,y)+z).1
          - (dot x (M y)+rest x) - (dot z.1 (M z.2)+rest z.1) +
          (dot (0 : I → F) (M 0)+rest 0)=0 := by
      rw [eq,eq,show dot x (M y)+rest x=L (x,y)+∑ j,U (x,y) j*V (x,y) j from eq (x,y),show dot (0 : I → F) (M 0)+rest 0=L 0+∑ j, U 0 j*V 0 j from eq 0]
      simp [u0,v0]
      ring
    have x0 : x=0 := by
      ext i
      obtain ⟨r,hr⟩ := onto (fun j => if i=j then 1 else 0)
      have t := pol (0,r)
      simp only [Prod.fst_add,Prod.snd_add,add_zero,map_add,hr] at t
      simp [dot,mul_add,sum_add_distrib,mul_ite] at t
      exact t
    subst x
    have y0 : M y=0 := by
      ext i
      have t := pol ((fun j => if i=j then 1 else 0),0)
      simp [dot,ite_mul] at t
      change M y i=0
      linear_combination t
    exact Prod.ext rfl (inj (y0.trans M.map_zero.symm))
  have c := LinearMap.finrank_le_finrank_of_injective one
  rw [finrank_prod,finrank_prod,finrank_pi,finrank_pi] at c
  omega

/--
id: F1951
from: [I0284, E02327, E02328, E02329]
keywords: [padded products, score rank, physical key, Qwen, comparison workload]

These sizes count one quadratic term per live product. They
exclude forming coefficients, opening and other reductions. -/
theorem sizes :
    8*1023*128=1047552 ∧ 8*1024*128=2^20 ∧ 40*1024*3≤2^17 ∧
    40*1024*131≤2^23 ∧ 2^20+2^17=1179648 ∧
    224*1024*128 + 448*1024*3 ≤ 2^25 ∧ 448*1024*128 ≤ 2^26 := by decide

end
end Akita.PhysicalKeys
