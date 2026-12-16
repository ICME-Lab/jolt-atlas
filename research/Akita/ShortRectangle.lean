import Akita.FilterEval
import Akita.ForkRectangle

/-! I0491. A separable range test without an integer numerator. -/
namespace Akita.ShortRectangle
open Finset Polynomial RowDivisibility FilterCount
noncomputable section
variable {I J A B : Type} [Fintype I] [Fintype J] {p b : ℕ}

def near (K : ℤ) (x : ZMod p) := ∃ t : ℤ, |t| ≤ K ∧ (t : ZMod p)=x

/--
id: F3333
from: [I0491, F3152, F3153, E03487, E03489]
keywords: [binary filter, leading coefficient, unit difference, polynomial encoding]

The leading coefficient of every nonzero binary difference is a signed unit.
-/
theorem unit (u v : Bits b) (uv : u ≠ v) :
    |(word u-word v).leadingCoeff|=1 := by
  have nz : word u-word v ≠ 0 :=
    sub_ne_zero.mpr fun e => uv (distinct (q:=2) u v (congrArg (red 2) e))
  have span (a : Bits b) (k : ℕ) :
      (word a).coeff k=0 ∨ (word a).coeff k=1 := by
    by_cases hk : k<b
    · rw [show k=(⟨k,hk⟩:Fin b).val from rfl,index]
      unfold bit
      split <;> simp
    left
    unfold word
    rw [finset_sum_coeff]
    exact sum_eq_zero fun i _ => coeff_monomial_of_ne _ (by omega)
  let n := (word u-word v).natDegree
  have z := leadingCoeff_ne_zero.mpr nz
  have a := span u n
  have d := span v n
  change (word u-word v).coeff n ≠ 0 at z
  change |(word u-word v).coeff n|=1
  rw [coeff_sub] at z ⊢
  rcases a with a|a <;> rcases d with d|d <;> rw [a,d] at z ⊢ <;> norm_num at *

/--
id: F3334
from: [I0491, F3159, E03486, E03487]
keywords: [mixed difference, four corners, matrix entry, separable response]

Holding all the other words fixed cancels every other matrix entry.
-/
theorem corner (R : I → J → ZMod p) (i : I) (j : J)
    (f h : I → Bits b) (g l : J → Bits b)
    (rf : ∀ k, k ≠ i → f k=h k) (rg : ∀ k, k ≠ j → g k=l k) :
    mix R f g - mix R h g - (mix R f l - mix R h l) =
      C (R i j)*red p ((word (f i)-word (h i))*(word (g j)-word (l j))) := by
  have row (a : J → Bits b) : mix R f a-mix R h a =
      (red p (word (f i))-red p (word (h i))) *
      ∑ k, C (R i k)*red p (word (a k)) := by
    unfold mix
    rw [←sum_sub_distrib,sum_eq_single_of_mem i (mem_univ _),sub_mul]
    intro k _ hki
    rw [rf k hki,sub_self]
  rw [row,row,←mul_sub,←sum_sub_distrib,sum_eq_single_of_mem j (mem_univ _)]
  · rw [map_mul,map_sub,map_sub]
    ring
  intro k _ hkj
  rw [rg k hkj,sub_self]

/--
id: F3335
from: [I0491, F3333, F3334, E03487, E03489]
keywords: [loose range, signed representative, adaptive response, integer projection]

Four independently selected short answers force the distinguished
entry to have an integer representative within four times the cap.
-/
theorem extract (R : I → J → ZMod p) (i : I) (j : J) (K : ℤ)
    (f h : I → Bits b) (g l : J → Bits b)
    (rf : ∀ k, k ≠ i → f k=h k) (rg : ∀ k, k ≠ j → g k=l k)
    (df : f i≠h i) (dg : g j≠l j)
    (a : pass K R f g) (d : pass K R h g)
    (c : pass K R f l) (e : pass K R h l) : near (4*K) (R i j) := by
  obtain ⟨u,hu,eu⟩ := a
  obtain ⟨v,hv,ev⟩ := d
  obtain ⟨w,hw,ew⟩ := c
  obtain ⟨z,hz,ez⟩ := e
  let r := (word (f i)-word (h i))*(word (g j)-word (l j))
  let t := u-v-(w-z)
  have eq : red p t=C (R i j)*red p r := by
    unfold t r
    rw [map_sub,map_sub,map_sub,eu,ev,ew,ez,corner R i j f h g l rf rg]
  let n := r.natDegree
  have lead : |r.coeff n|=1 := by
    change |r.leadingCoeff|=1
    unfold r
    rw [leadingCoeff_mul,abs_mul,unit _ _ df,unit _ _ dg,mul_one]
  have k := congrArg (fun a : (ZMod p)[X] => a.coeff n) eq
  dsimp only at k
  rw [coeff_C_mul] at k
  change (Polynomial.map _ t).coeff n = R i j * (Polynomial.map _ r).coeff n at k
  simp only [coeff_map,Int.coe_castRingHom] at k
  have bd : |t.coeff n| ≤ 4*K := by
    simp only [t,coeff_sub,abs_le]
    have a1 := abs_le.mp (hu n)
    have a2 := abs_le.mp (hv n)
    have a3 := abs_le.mp (hw n)
    have a4 := abs_le.mp (hz n)
    omega
  refine ⟨t.coeff n*r.coeff n,by rw [abs_mul,lead,mul_one]; exact bd,?_⟩
  have sq : r.coeff n * r.coeff n = 1 := by
    rw [←sq,←sq_abs,lead,one_pow]
  rw [Int.cast_mul,k,mul_assoc,←Int.cast_mul,sq,Int.cast_one,mul_one]

variable [Fintype A] [Fintype B] [DecidableEq B]

/--
id: F3336
from: [I0491, F2590, F3335, E03487, E03488, E03489]
keywords: [four-cycle, rectangle density, adaptive filters, asymmetric alphabet]

Even when all other filter words are fixed, any subset of passing
pairs has small density in the two remaining symbols.
-/
theorem density (R : I → J → ZMod p) (i : I) (j : J) (K : ℤ)
    (bad : ¬ near (4*K) (R i j)) (F : A → I → Bits b) (G : B → J → Bits b)
    (rf : ∀ a h k, k ≠ i → F a k=F h k) (rg : ∀ a h k, k ≠ j → G a k=G h k)
    (df : Function.Injective fun x => F x i) (dg : Function.Injective fun x => G x j)
    (U : A → Finset B) (ok : ∀ a c, c ∈ U a → pass K R (F a) (G c))
    (D : ℕ) (dp : 0 < D) (inner : 2*D ≤ Fintype.card B)
    (outer : 2*D^2 < Fintype.card A) :
    ForkRectangle.mass univ U*D < Fintype.card A*Fintype.card B := by
  by_contra! h
  obtain ⟨x,y,ne,many⟩ := ForkRectangle.rectangle univ U 1 D (Fintype.card A) dp
    (by simp) inner (by simpa using outer) h
  have cap : (ForkRectangle.both univ U x y).card ≤ 1 := by
    apply card_le_one.mpr
    intro a ha d hd
    by_contra nd
    obtain ⟨hx,hy⟩ := (mem_filter.mp ha).2
    obtain ⟨dx,dy⟩ := (mem_filter.mp hd).2
    exact bad (extract R i j K (F a) (F d) (G x) (G y) (rf a d) (rg x y)
      (df.ne nd) (dg.ne ne) (ok a x hx) (ok d x dx) (ok a y hy) (ok d y dy))
  omega

variable {E : Type} [Field E] [Fintype E] [Fact p.Prime]

/--
id: F3337
from: [I0491, F3167, F3168, F3169, F3336, E03489]
keywords: [fresh evaluation, response degree, acceptance fiber, matrix bound]

A strategy first binds one short answer per pair and then sees
a fresh evaluation. The degree loss is paid on every pair.
-/
theorem sampled (φ : ZMod p →+* E) (R : I → J → ZMod p) (i : I) (j : J) (K : ℤ)
    (bad : ¬ near (4*K) (R i j)) (F : A → I → Bits b) (G : B → J → Bits b)
    (rf : ∀ a h k, k ≠ i → F a k=F h k) (rg : ∀ a h k, k ≠ j → G a k=G h k)
    (df : Function.Injective fun x => F x i) (dg : Function.Injective fun x => G x j)
    (D : ℕ) (dp : 0 < D) (inner : 2*D ≤ Fintype.card B)
    (outer : 2*D^2 < Fintype.card A)
    (ans : A → B → ℤ[X]) (pts : A → B → Finset E)
    (bd : ∀ a c n, |(ans a c).coeff n| ≤ K)
    (deg : ∀ a c, (ans a c).natDegree ≤ (b-1)+(b-1))
    (ok : ∀ a c z, z ∈ pts a c →
      ((red p (ans a c)).map φ).eval z = ((mix R (F a) (G c)).map φ).eval z) :
    (∑ a, ∑ c, (pts a c).card)*D <
      Fintype.card A*Fintype.card B*(Fintype.card E+((b-1)+(b-1))*D) := by
  classical
  let m := (b-1)+(b-1)
  let U := fun a => univ.filter fun c => m < (pts a c).card
  have passes (a c) (h : c ∈ U a) : pass K R (F a) (G c) :=
    ⟨ans a c,bd a c,FilterEval.many φ R (F a) (G c) (ans a c) (deg a c)
      (pts a c) (ok a c) (mem_filter.mp h).2⟩
  have bound := density R i j K bad F G rf rg df dg U passes D dp inner outer
  have each (a : A) :
      (∑ c, (pts a c).card) ≤ (U a).card*Fintype.card E + Fintype.card B*m := by
    calc
      _ ≤ ∑ c : B, ((if m < (pts a c).card then 1 else 0)*Fintype.card E+m) := by
        apply sum_le_sum
        intro c _
        split
        · simpa using (Finset.card_le_univ (pts a c)).trans (Nat.le_add_right _ m)
        · simp only [zero_mul,zero_add]
          omega
      _ = _ := by simp only [sum_add_distrib,←sum_mul,card_filter,U,sum_const,
        card_univ,smul_eq_mul]
  have total := sum_le_sum (s:=univ) (fun a _ => each a)
  rw [sum_add_distrib,←sum_mul,sum_const,card_univ,smul_eq_mul] at total
  have gt := Nat.mul_lt_mul_of_pos_right bound (Fintype.card_pos (α:=E))
  change ForkRectangle.mass univ U*D*Fintype.card E < _ at gt
  unfold ForkRectangle.mass at gt
  calc
    _ ≤ _ := Nat.mul_le_mul_right D total
    _ < _ := by unfold m; nlinarith only [gt]

end
end Akita.ShortRectangle
