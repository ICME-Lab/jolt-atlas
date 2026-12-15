import Akita.RouterRanges
import Akita.AddressBanks
import Akita.MarkedMaximum
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Dimension.RankNullity
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FinCases

/-! I0279. How many fixed short linear forms does a router need
if products must become univariate quadratics on separate blocks? -/
namespace Akita.DiagonalRouter
open Finset Module
noncomputable section
variable {F X K I : Type*} [Field F] [AddCommGroup X] [Module F X]
  [AddCommGroup K] [Module F K] [Fintype I]

def scale (a : I → F) : (I → F) →ₗ[F] (I → F) where
  toFun u i := a i * u i
  map_add' x y := by ext i; simp [mul_add]
  map_smul' c x := by ext i; simp [mul_left_comm]

def pair (u v : I → F) := ∑ i, u i * v i

/--
id: F1891
from: [I0279, E02297, E02298, E02299]
keywords: [common diagonal forms, matrix pencil, tensor rank, dimension bound]

Let A and B use the same linear coordinates. A is nondegenerate,
B kills j and B(Jk,−) equals A(jk,−). A quotient and the image of
the coordinatewise B map on j make room for a direct sum injection. -/
theorem capacity [Module.Finite F X] [Module.Finite F K]
    (L : X →ₗ[F] (I → F)) (a b : I → F) (j J : K →ₗ[F] X)
    (inj : Function.Injective j)
    (sep : ∀ x, (∀ y, pair (scale a (L x)) (L y) = 0) → x = 0)
    (nil : ∀ k y, pair (scale b (L (j k))) (L y) = 0)
    (lift : ∀ k y, pair (scale a (L (j k))) (L y) = pair (scale b (L (J k))) (L y)) :
    finrank F X + finrank F K ≤ Fintype.card I := by
  let A := (scale a).comp L
  let B := (scale b).comp L
  let f := B.comp j
  let g := A.comp j - B.comp J
  let U := LinearMap.range f
  let R := A.coprod g
  let G := (U.mkQ.comp R).prod (f.rangeRestrict.comp (LinearMap.snd F X K))
  have one : Function.Injective G := by
    apply LinearMap.ker_eq_bot.mp
    apply LinearMap.ker_eq_bot'.mpr
    rintro ⟨x,k⟩ h
    have hf : f k = 0 := congrArg (fun p => (p.2 : I → F)) h
    have hu : R (x,k) ∈ U := by
      rw [← Submodule.ker_mkQ U, LinearMap.mem_ker]
      exact congrArg Prod.fst h
    obtain ⟨w,hw⟩ := hu
    change B (j w) = A x + (A (j k) - B (J k)) at hw
    have zero : x = 0 := by
      apply sep
      intro y
      have e := congrArg (fun t => pair t (L y)) hw
      have eb := nil w y
      have eq := lift k y
      change pair (B (j w)) (L y) = 0 at eb
      change pair (A (j k)) (L y) = pair (B (J k)) (L y) at eq
      change pair (A x) (L y) = 0
      simp only [pair,Pi.add_apply,Pi.sub_apply,add_mul,sub_mul,sum_add_distrib,
        sum_sub_distrib] at e eb eq ⊢
      rw [eb,eq,sub_self,add_zero] at e
      exact e.symm
    subst x
    rw [map_zero,zero_add] at hw
    have left : A (j k) = 0 := by
      ext i
      have key := congrFun hw i
      have ne := congrFun hf i
      change b i * L (j w) i = a i * L (j k) i - b i * L (J k) i at key
      change b i * L (j k) i = 0 at ne
      change a i * L (j k) i = 0
      rcases mul_eq_zero.mp ne with t|t
      · simpa [t] using key.symm
      · simp [t]
    have jk : j k = 0 := by
      apply sep
      intro y
      change pair (A (j k)) (L y) = 0
      simp [left,pair]
    have kz := inj (jk.trans (map_zero j).symm)
    exact Prod.ext rfl kz
  have bound := LinearMap.finrank_le_finrank_of_injective one
  rw [finrank_prod,finrank_prod,U.finrank_quotient_add_finrank,finrank_pi] at bound
  exact bound

abbrev Input (F : Type*) := Fin 5 → F
def join : (Fin 2 → F) →ₗ[F] Input F where
  toFun t := ![0,t 0,0,t 1,0]
  map_add' x y := by ext i; fin_cases i <;> simp
  map_smul' c x := by ext i; fin_cases i <;> simp

def shift : (Fin 2 → F) →ₗ[F] Input F where
  toFun t := ![t 0,0,-t 1,0,0]
  map_add' x y := by ext i; fin_cases i <;> simp [add_comm]
  map_smul' c x := by ext i; fin_cases i <;> simp

def A (x y : Input F) := x 0*y 1+x 1*y 0+x 2*y 3+x 3*y 2+x 4*y 4-x 2*y 2
def B (x y : Input F) := x 0*y 0+x 4*y 4-x 2*y 2

/--
id: F1892
from: [I0279, F1891, E02297]
keywords: [router, simultaneous diagonalization, two Jordan blocks, lower bound]

Order the independent inputs as Y, score, u, k, distance. The
kernel directions corresponding to score and k each cost an extra form. -/
theorem lower (L : Input F →ₗ[F] (I → F)) (a b : I → F)
    (ha : ∀ x y, pair (scale a (L x)) (L y) = A x y)
    (hb : ∀ x y, pair (scale b (L x)) (L y) = B x y) : 7 ≤ Fintype.card I := by
  have hi : Function.Injective (join (F:=F)) := by
    intro x y h
    have h1 := congrFun h 1
    have h3 := congrFun h 3
    ext i
    fin_cases i
    · exact h1
    · exact h3
  have hs : ∀ x, (∀ y, pair (scale a (L x)) (L y) = 0) → x = 0 := by
    intro x h
    simp_rw [ha] at h
    have e0 := h ![0,1,0,0,0]
    have e1 := h ![1,0,0,0,0]
    have e2 := h ![0,0,0,1,0]
    have e3 := h ![0,0,1,0,0]
    have e4 := h ![0,0,0,0,1]
    simp [A] at e0 e1 e2 e3 e4
    ext i
    fin_cases i <;> simp [e0,e1,e2,e4,sub_eq_zero.mp e3]
  have hn (k : Fin 2 → F) (y : Input F) :
      pair (scale b (L (join k))) (L y) = 0 := by simp [hb,B,join]
  have hu (k : Fin 2 → F) (y : Input F) :
      pair (scale a (L (join k))) (L y) = pair (scale b (L (shift k))) (L y) := by
    simp [ha,hb,A,B,join,shift]
  simpa [Input,finrank_pi] using capacity L a b join shift hi hs hn hu

/--
id: F1893
from: [I0279, F1892, E02296]
keywords: [polarization, quadratic part, common linear forms, odd characteristic]

Taking a mixed difference turns the two scalar quadratic identities
into the hypotheses of the bilinear lower bound. -/
theorem squares (two : (2:F) ≠ 0) (L : Input F →ₗ[F] (I → F)) (a b : I → F)
    (ha : ∀ x, ∑ i, a i * (L x i)^2 = 2*x 0*x 1+2*x 2*x 3+(x 4)^2-(x 2)^2)
    (hb : ∀ x, ∑ i, b i * (L x i)^2 = (x 0)^2+(x 4)^2-(x 2)^2) :
    7 ≤ Fintype.card I := by
  have diff (c : I → F) (x y : Input F) :
      2*pair (scale c (L x)) (L y) =
      (∑ i, c i * (L (x+y) i)^2) - (∑ i, c i * (L x i)^2) - ∑ i, c i * (L y i)^2 := by
    rw [← sum_sub_distrib,← sum_sub_distrib,pair,mul_sum]
    refine sum_congr rfl fun i _ => ?_
    simp only [scale,LinearMap.coe_mk,AddHom.coe_mk,map_add,Pi.add_apply]
    ring
  apply lower L a b
  · intro x y
    apply mul_left_cancel₀ two
    rw [diff,ha,ha,ha]
    simp only [A,Pi.add_apply]
    ring
  · intro x y
    apply mul_left_cancel₀ two
    rw [diff,hb,hb,hb]
    simp only [B,Pi.add_apply]
    ring

/--
id: F1894
from: [I0279, E02293, E02294]
keywords: [router, univariate square, selector, clamp distance]

All four nonlinear products reduce to seven individual squares
after binding the two linear combinations. -/
theorem diagonal (y k u d s r t : F) (hu : u = y-k) (ht : t = s+r) :
    2*r*s=t^2-r^2-s^2 ∧ 2*k*u=y^2-k^2-u^2 ∧
    d*d-u*u=d^2-u^2 ∧ r*(r-1)=r^2-r ∧ 8*y+(s-8*k)=8*u+s := by
  subst u t
  refine ⟨?_,?_,?_,?_,?_⟩ <;> ring

/--
id: F1895
from: [I0279, F1671, F1672, E02294]
keywords: [signed source, router range, clamped high quotient, seven slots]

All seven honest entries fit, including both sums and both
endpoints of the high interval. This is a completeness check. -/
theorem fits (y l r : ℤ) (hy : -32768 ≤ y ∧ y ≤ 32767)
    (hl : 0 ≤ l ∧ l ≤ 7) (hr : r = 0 ∨ r = 1) :
    let k := RouterRanges.sat y
    let u := y-k
    let s := 8*k+l
    let ok := fun x : ℤ => -32768 ≤ x ∧ x < 32768
    ok r ∧ ok s ∧ ok (s+r) ∧ ok y ∧ ok k ∧ ok u ∧ ok |u| := by
  unfold RouterRanges.sat
  dsimp only
  rw [abs_eq_max_neg]
  omega

/--
id: F1896
from: [I0279, F0136, F1861, E02293]
keywords: [one hot, prefix, first maximum, linear functional]

The greater-address count supplies the strict tie correction.
Its weighted projection is the transpose of a prefix scan. -/
theorem earlier (n : ℕ) (w : Fin n) (b : Fin n → F)
    (h : ∀ i, b i = if i=w then 1 else 0) (u : Fin n → F) :
    (∀ i, (∑ j, if i < j then b j else 0) = if i<w then 1 else 0) ∧
    (∑ i, u i * (∑ j, if i < j then b j else 0)) =
      ∑ j, (∑ i, if i<j then u i else 0) * b j := by
  constructor
  · intro i
    rw [sum_eq_single w]
    · simp [h]
    · intro j _ ne
      simp [h, ne]
    · simp
  · simp only [mul_sum,sum_mul,mul_ite,ite_mul,mul_zero,zero_mul]
    rw [sum_comm]

/--
id: F1897
from: [I0279, F1769, F1772, E02293]
keywords: [route projection, time first, independent read, linearity]

A fixed public expert weight may be applied before or after
contracting time. This supplies the one selector scalar. -/
theorem project {J : Type*} [Fintype J] (a : I → F) (b : J → F) (y : I → J → F) :
    (∑ i, a i * (∑ j, b j * y i j)) = ∑ j, b j * (∑ i, a i * y i j) := by
  simp only [mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring

end
end Akita.DiagonalRouter
