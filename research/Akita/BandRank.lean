import Akita.CausalBands
import Akita.PhysicalKeys
import Mathlib.RingTheory.Finiteness.Cardinality
import Mathlib.Algebra.Algebra.Operations
import Mathlib.RingTheory.Polynomial.Basic

/-! I0364. Transcript dimension for one polynomial rank-one block fold. -/
namespace Akita.BandRank
open Finset Polynomial Module
noncomputable section
variable {F : Type*} [Field F] {k : ℕ}

/--
id: F2516
from: [I0364, F1950, F2168, E02663, E02665]
keywords: [linear Cauchy-Davenport, degree, product of subspaces, polynomial ring]

Recover a pair of polynomials from one sum of products and
one coefficient. Over a finite field the extreme degrees exist
by finiteness, without any assumption on the basis.
-/
theorem growth [Finite F] (A B Z : Submodule F F[X])
    [Module.Finite F A] [Module.Finite F B] [Module.Finite F Z]
    (a : 0 < finrank F A) (b : 0 < finrank F B)
    (sub : A * B ≤ Z) :
    finrank F A + finrank F B ≤ finrank F Z + 1 := by
  classical
  haveI : Finite A := Module.finite_of_finite F
  haveI : Finite B := Module.finite_of_finite F
  letI := Fintype.ofFinite A
  letI := Fintype.ofFinite B
  haveI : Nontrivial A := finrank_pos_iff.mp a
  haveI : Nontrivial B := finrank_pos_iff.mp b
  obtain ⟨p,hp,top⟩ := exists_max_image (univ.erase (0 : A))
    (fun x => x.val.natDegree) (by obtain ⟨v,hv⟩ := exists_ne (0 : A); exact ⟨v,by simp [hv]⟩)
  obtain ⟨q,hq,bot⟩ := exists_min_image (univ.erase (0 : B))
    (fun x => x.val.natDegree) (by obtain ⟨v,hv⟩ := exists_ne (0 : B); exact ⟨v,by simp [hv]⟩)
  have pn : p.val ≠ 0 := fun e => (mem_erase.mp hp).1 (Subtype.ext e)
  have qn : q.val ≠ 0 := fun e => (mem_erase.mp hq).1 (Subtype.ext e)
  let d := q.val.natDegree
  let f : (A × B) →ₗ[F] (Z × F) :=
    { toFun := fun v =>
        (⟨v.1.val*q.val+p.val*v.2.val,
           Z.add_mem (sub (Submodule.mul_mem_mul v.1.property q.property))
             (sub (Submodule.mul_mem_mul p.property v.2.property))⟩, v.2.val.coeff d)
      map_add' := by
        intro x y
        apply Prod.ext
        · apply Subtype.ext
          simp only [Prod.fst_add,Prod.snd_add,Submodule.coe_add,add_mul,mul_add]
          ring
        · simp
      map_smul' := by
        intro c v
        apply Prod.ext
        · apply Subtype.ext
          simp [smul_add]
        · simp }
  have inj : Function.Injective f := by
    apply (injective_iff_map_eq_zero _).mpr
    rintro ⟨x,y⟩ h
    have eq : x.val*q.val + p.val*y.val = 0 :=
      congrArg (fun v : Z × F => v.1.val) h
    have hc : y.val.coeff d = 0 := congrArg Prod.snd h
    have yz : y = 0 := by
      by_contra yn
      have yn' : y.val ≠ 0 := fun e => yn (Subtype.ext e)
      have xn : x ≠ 0 := by
        rintro rfl
        simp [pn,yn'] at eq
      have xn' : x.val ≠ 0 := fun e => xn (Subtype.ext e)
      have yhi : d < y.val.natDegree := by
        refine lt_of_le_of_ne (bot y (by simp [yn])) ?_
        intro e
        rw [show d = _ from e,coeff_natDegree] at hc
        exact (leadingCoeff_ne_zero.mpr yn') hc
      have xl : x.val.natDegree ≤ p.val.natDegree := top x (by simp [xn])
      have de := congrArg Polynomial.natDegree (eq_neg_of_add_eq_zero_left eq)
      rw [natDegree_mul xn' qn,natDegree_neg,natDegree_mul pn yn'] at de
      dsimp [d] at yhi
      omega
    subst y
    have xz : x.val = 0 := by simpa [qn] using eq
    exact Prod.ext (Subtype.ext xz) rfl
  have r := LinearMap.finrank_le_finrank_of_injective inj
  rwa [finrank_prod,finrank_prod,finrank_self] at r

abbrev Vec (F : Type*) (k : ℕ) := Fin k → F

def off (a b : F) (x y : Vec F k) : F :=
  ∑ i, ∑ j, (if j < i then a else if i < j then b else 0) * (x i*y j)

def exactRound (a b : F) (P Q : Vec F k →ₗ[F] F[X])
    (S : (F × F) →ₗ[F] F[X]) (L : F[X] →ₗ[F] F) : Prop :=
  ∀ x y u v, L (P x * Q y * S (u,v)) =
    (u+v)*off a b x y + (u*a+v*b)*(∑ i, x i*y i)

/--
id: F2517
from: [I0364, F2513, E02662]
keywords: [triangular mask, nonsingular, diagonal, suffix comparison, polynomial fold]

Changing only the suffix bit isolates a full diagonal. A strict
off-diagonal unit then witnesses the other suffix direction.
-/
theorem injections (two : 2 ≤ k) (a b : F) (ne : a ≠ b)
    (P Q : Vec F k →ₗ[F] F[X]) (S : (F × F) →ₗ[F] F[X]) (L : F[X] →ₗ[F] F)
    (ok : exactRound a b P Q S L) :
    Function.Injective P ∧ Function.Injective Q ∧ Function.Injective S := by
  classical
  have n : a + -b ≠ 0 := by rwa [← sub_eq_add_neg,sub_ne_zero]
  refine ⟨(injective_iff_map_eq_zero _).mpr ?_,(injective_iff_map_eq_zero _).mpr ?_,
    (injective_iff_map_eq_zero _).mpr ?_⟩
  · intro x hx
    ext i
    have h := ok x (fun j => if j=i then 1 else 0) 1 (-1)
    simpa [hx,n,mul_ite,eq_comm (a := (0 : F))] using h
  · intro y hy
    ext i
    have h := ok (fun j => if j=i then 1 else 0) y 1 (-1)
    simpa [hy,n,ite_mul,eq_comm (a := (0 : F))] using h
  · rintro ⟨u,v⟩ hz
    let i : Fin k := ⟨0,by omega⟩
    let j : Fin k := ⟨1,by omega⟩
    have lt : i < j := by exact Nat.zero_lt_one
    let e (l : Fin k) := fun r => if r=l then (1 : F) else 0
    have diag : u*a+v*b=0 := by
      simpa [hz,off,e,ite_mul,mul_ite,eq_comm (a := (0 : F))] using ok (e i) (e i) u v
    have mass : u+v=0 := by
      by_cases za : a=0
      · have nz : b≠0 := by exact fun zb => ne (za.trans zb.symm)
        simpa [hz,diag,off,e,ite_mul,mul_ite,lt,not_lt.mpr lt.le,nz,eq_comm (a := (0 : F))]
          using ok (e i) (e j) u v
      · simpa [hz,diag,off,e,ite_mul,mul_ite,lt,za,eq_comm (a := (0 : F))]
          using ok (e j) (e i) u v
    have z : u * (a-b) = 0 := by linear_combination diag - b * mass
    have zu := (mul_eq_zero.mp z).resolve_right (sub_ne_zero.mpr ne)
    exact Prod.ext zu (by simpa [zu] using mass)

/--
id: F2518
from: [I0364, F2516, F2517, E02665]
keywords: [communication, polynomial span, causal attention, block radix, linear lower bound]

Any subspace carrying all formal single-pair polynomials needs
at least 2k dimensions. The message can use an arbitrary basis.
-/
theorem dimension [Finite F] (two : 2 ≤ k) (a b : F) (ne : a ≠ b)
    (P Q : Vec F k →ₗ[F] F[X]) (S : (F × F) →ₗ[F] F[X]) (L : F[X] →ₗ[F] F)
    (ok : exactRound a b P Q S L)
    (Z : Submodule F F[X]) [Module.Finite F Z]
    (covers : ∀ x y t, P x * Q y * S t ∈ Z) :
    2*k ≤ finrank F Z := by
  obtain ⟨ip,iq,is⟩ := injections two a b ne P Q S L ok
  let M := P.range * Q.range
  have sub : M * S.range ≤ Z := by
    apply Submodule.mul_le.mpr
    rintro r hr _ ⟨s,rfl⟩
    apply Submodule.mul_induction_on (C := fun r => r * S s ∈ Z) hr
    · rintro _ ⟨x,rfl⟩ _ ⟨y,rfl⟩
      exact covers x y s
    · intro x y hx hy
      rw [add_mul]
      exact Z.add_mem hx hy
  have sz : S (1,0) ≠ 0 := fun h =>
    one_ne_zero (show (1 : F) = 0 from congrArg Prod.fst (is (h.trans S.map_zero.symm)))
  let g := ((LinearMap.mulRight F (S (1,0))).comp M.subtype).codRestrict Z
    (fun p => sub (Submodule.mul_mem_mul p.property (LinearMap.mem_range_self S (1,0))))
  haveI : Module.Finite F M := FiniteDimensional.of_injective g (by
    intro x y h
    exact Subtype.ext (mul_right_cancel₀ sz (congrArg Subtype.val h)))
  have rp : finrank F P.range = k := by
    rw [LinearMap.finrank_range_of_inj ip,finrank_pi,Fintype.card_fin]
  have rq : finrank F Q.range = k := by
    rw [LinearMap.finrank_range_of_inj iq,finrank_pi,Fintype.card_fin]
  have rs : finrank F S.range = 2 := by
    rw [LinearMap.finrank_range_of_inj is,finrank_prod,finrank_self]
  have t := growth P.range Q.range M (by omega) (by omega) le_rfl
  have u := growth M S.range Z (by omega) (by omega) sub
  omega

/--
id: F2519
from: [I0364, F2518, F2512, E02662]
keywords: [degree lower bound, causal attention, dense coefficients, polynomial round]

In particular, a uniform degree bound must reach 2k−1.
-/
theorem degreeFloor [Finite F] (two : 2 ≤ k) (a b : F) (ne : a ≠ b)
    (P Q : Vec F k →ₗ[F] F[X]) (S : (F × F) →ₗ[F] F[X]) (L : F[X] →ₗ[F] F)
    (ok : exactRound a b P Q S L) (d : ℕ)
    (cap : ∀ x y t, (P x * Q y * S t).natDegree ≤ d) :
    2*k-1 ≤ d := by
  haveI : Module.Finite F (degreeLT F (d+1)) :=
    FiniteDimensional.of_injective (degreeLTEquiv F (d+1)).toLinearMap
      (degreeLTEquiv F (d+1)).injective
  have h := dimension two a b ne P Q S L ok (degreeLT F (d+1)) (by
    intro x y t
    apply mem_degreeLT.mpr
    exact lt_of_le_of_lt degree_le_natDegree (by exact_mod_cast Nat.lt_succ_of_le (cap x y t)))
  rw [(degreeLTEquiv F (d+1)).finrank_eq,finrank_pi,Fintype.card_fin] at h
  omega

end
end Akita.BandRank
