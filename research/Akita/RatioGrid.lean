import Akita.RatioComparison

/-! I0686. A change of dimension only in the proof. Each output
coordinate is an integer multiple of its registered positive step. -/
namespace Akita.RatioGrid
open Finset RatioDirection
variable {I : Type}

def out (m h : I → ℤ) (i : I) := m i*h i
def gridCode (m x : I → ℤ) (p q : ℤ) (i : I) := RadiusCrossing.rn (q*x i) (p*m i)
def admissible [Fintype I] (m x h : I → ℤ) (P Q p q : ℤ) :=
  0 < p ∧ 0 < q ∧ q*Q*num x (out m h) = p*(P+Q*RatioDirection.norm (out m h))
    ∧ gridCode m x p q=h

structure Cover (m : I → ℤ) (P Q : ℤ) where
  R : ℤ
  D : ℤ
  C : ℤ
  c : I → ℤ
  n : I → ℕ
  pad : ℕ
  posR : 0 < R
  posD : 0 < D
  posC : 0 < C
  posM : ∀ i, 0 < m i
  step : ∀ i, c i*m i=C
  counts : ∀ i, (n i:ℤ)=D*(m i)^2
  radius : Q*R^2=D*P

variable {m : I → ℤ} {P Q : ℤ}
abbrev Slot (e : Cover m P Q) := ((i : I) × Fin (e.n i)) ⊕ Fin e.pad

def rep (e : Cover m P Q) (h : I → ℤ) : Slot e → ℤ
  | .inl j => h j.1
  | .inr _ => 0

def src (e : Cover m P Q) (x : I → ℤ) := rep e (out e.c x)

/--
id: F4782
from: [I0686, F4764, E04849, E04854, E04855]
keywords: [rational squared radius, repeated coordinates, step denominators, grid cover]

For every choice of positive integer steps, construct a virtual
domain with prescribed positive radius and replication factor.
-/
theorem cover [Fintype I] (hm : ∀ i, 0 < m i)
    (R D : ℤ) (pad : ℕ) (hr : 0 < R) (hd : 0 < D) (rad : Q*R^2=D*P) :
    ∃ e : Cover m P Q, e.R=R ∧ e.D=D ∧ e.pad=pad := by
  let C := ∏ i, m i
  have hc : 0 < C := prod_pos fun i _ => hm i
  have step (i : I) : C / m i*m i=C :=
    Int.ediv_mul_cancel (dvd_prod_of_mem _ (mem_univ i))
  have nn (i : I) : 0 ≤ D*(m i)^2 := by positivity
  exact ⟨⟨R,D,C,fun i => C/m i,fun i => (D*(m i)^2).toNat,pad,
    hr,hd,hc,hm,step,fun i => Int.toNat_of_nonneg (nn i),rad⟩,rfl,rfl,rfl⟩

/--
id: F4783
from: [I0686, F4778, F4782, E04855]
keywords: [zero padding, precision budget, arbitrary width, integer RMS target]

Unused precision budget becomes virtual zero coordinates.
The enlarged width is exactly P squared.
-/
theorem padded [Fintype I] (hm : ∀ i, 0 < m i)
    (b : ℤ) (hp : 0 < P) (hq : 0 < Q) (hb : 0 < b)
    (cost : Q*b^2*RatioDirection.norm m ≤ P) :
    ∃ e : Cover m P Q, e.R^2=Fintype.card (Slot e)*b^2 := by
  let D := P*Q*b^2
  have spare : 0 ≤ P^2-D*RatioDirection.norm m := by
    unfold D
    linarith only [mul_le_mul_of_nonneg_left cost hp.le]
  obtain ⟨e,er,ed,ep⟩ := cover hm (P*b) D (P^2-D*RatioDirection.norm m).toNat
    (by positivity) (by unfold D; positivity) (P:=P) (Q:=Q) (by unfold D; ring)
  have size : (Fintype.card (Slot e):ℤ)=P^2 := by
    simp only [Slot,Fintype.card_sum,Fintype.card_sigma,Fintype.card_fin,ep,
      Nat.cast_add,Nat.cast_sum,Int.toNat_of_nonneg spare,e.counts,ed,← mul_sum]
    unfold RatioDirection.norm
    ring
  refine ⟨e,?_⟩
  rw [size,er]
  ring

/--
id: F4784
from: [I0686, F3039, F4758, E04854]
keywords: [heterogeneous quantization, positive rescaling, signed tie, padding]

The unweighted code on the copied input is constant on each
fiber, with zero at every padding slot.
-/
theorem nearest (e : Cover m P Q) (x : I → ℤ) (p q : ℤ) (hp : 0 < p) :
    code (src e x) (e.C*p) q=rep e (gridCode m x p q) := by
  have cp := mul_pos e.posC hp
  funext j
  rcases j with ⟨i,k⟩|k
  · have pc := pos_of_mul_pos_left ((e.step i).symm ▸ e.posC) (e.posM i).le
    change RadiusCrossing.rn (q*(e.c i*x i)) (e.C*p)=gridCode m x p q i
    have t := (RadiusCrossing.nearest (q*x i) (p*m i) (gridCode m x p q i)
      (mul_pos hp (e.posM i))).mp rfl
    rw [RadiusCrossing.nearest _ _ _ cp,← e.step i]
    constructor
    · linear_combination e.c i*t.1
    · linear_combination e.c i*t.2
  · change RadiusCrossing.rn (q*0) (e.C*p)=0
    rw [RadiusCrossing.nearest _ _ _ cp]
    simp only [mul_zero,sub_zero]
    omega

/--
id: F4785
from: [I0686, F4782, E04854]
keywords: [virtual copies, injectivity, positive multiplicity]

Every channel has a live slot. Agreement of virtual vectors
implies agreement of the actual integer words.
-/
theorem cancel (e : Cover m P Q) : Function.Injective (rep e) := by
  intro h z eq
  funext i
  have live : 0 < e.n i := Int.natCast_pos.mp (by
    rw [e.counts]
    have := e.posM i
    have := e.posD
    positivity)
  exact congrFun eq (.inl ⟨i,⟨0,live⟩⟩)

end Akita.RatioGrid
