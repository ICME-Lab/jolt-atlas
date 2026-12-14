import Akita.Parity
import Akita.Selector
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith

/-! Exact integer semantics of first-layer Q10 projections. The two
input norm bounds belong to registration and the public statement. -/

namespace Akita.RoundTie

open Finset
abbrev P := 18446744073709551557

/--
id: F0158
from: [I0035, I0079, F0057]
keywords: [integer projection, rounding, vocabulary norm]

A full-vocabulary norm budget leaves headroom for the rounding offset.
-/
theorem budget {I : Type*} [Fintype I] (w x : I → ℤ)
    (hw : ∑ i, w i ^ 2 ≤ 2^24) (hx : ∑ i, x i ^ 2 ≤ 2^29) :
    |∑ i, w i * x i| ≤ 100000000 := by
  have h : (∑ i, w i * x i) ^ 2 ≤ (2:ℤ)^24 * 2^29 :=
    (sum_mul_sq_le_sq_mul_sq univ w x).trans
      (mul_le_mul hw hx (sum_nonneg fun i _ => sq_nonneg _) (by norm_num))
  apply abs_le.mpr
  constructor <;> nlinarith

/--
id: F0159
from: [I0078, F0057]
keywords: [integer projection, rounding, 12-bit weights, 24-bit inputs]

With a signed twelve-bit registered row and a signed twenty-four-bit
public vector the entire projection still fits the no-wrap budget.
-/
theorem coordinate (w x : Fin 1024 → ℤ)
    (hw : ∀ i, |w i| ≤ 2048) (hx : ∀ i, |x i| ≤ 8388608) :
    |∑ i, w i * x i| ≤ 2^44 := by
  apply (abs_sum_le_sum_abs _ _).trans
  calc
    _ ≤ ∑ _ : Fin 1024, (2048:ℤ)*8388608 := by
      apply sum_le_sum
      intro i _
      rw [abs_mul]
      exact mul_le_mul (hw i) (hx i) (abs_nonneg _) (by decide)
    _ = _ := by norm_num

/--
id: F0160
from: [I0078, F0058, F0159]
keywords: [integer projection, rounding, negative ties]

Even on negative ties the ten-bit remainder specifies a unique
public rounded value. The field equation has no integer wrap here.
-/
theorem public_round (a y z : ℤ) (ha : |a| ≤ 2^44) (hy : |y| ≤ 8388608)
    (hz : 0 ≤ z ∧ z < 1024)
    (eq : (a : ZMod P) = ((1024*y+z-512 : ℤ) : ZMod P)) :
    y = (a+512)/1024 ∧ z = (a+512)%1024 := by
  have h := Parity.no_wrap (M := 2^44) ha (by rw [abs_le] at hy ⊢; omega)
    (by decide) eq
  omega

structure Triple where
  a : ℤ
  b : ℤ
  c : ℤ
def box (a : ℤ) := -4 ≤ a ∧ a ≤ 3
def Triple.valid (t : Triple) := box t.a ∧ box t.b ∧ box t.c
def Triple.value (t : Triple) := t.a + 8*t.b + 64*t.c

private theorem triple_exists (n : ℤ) (hn : 0 ≤ n ∧ n < 512) :
    ∃ t : Triple, t.valid ∧ t.value + 292 = n := by
  obtain ⟨a,b,c,ha,hb,hc,e⟩ := (Selector.octal (n-292)).mp (by omega)
  exact ⟨⟨a,b,c⟩, ⟨ha,hb,hc⟩, by simp only [Triple.value]; omega⟩

private theorem triple_bounds (t : Triple) (h : t.valid) :
    -292 ≤ t.value ∧ t.value ≤ 219 :=
  (Selector.octal _).mpr ⟨t.a,t.b,t.c,h.1,h.2.1,h.2.2,rfl⟩

private theorem triple_unique (t u : Triple) (h : t.valid) (k : u.valid)
    (eq : t.value = u.value) : t = u := by
  cases t
  cases u
  simp only [Triple.valid,box,Triple.value,Triple.mk.injEq] at *
  omega

structure Word where
  lo : Triple
  bit : ℤ
  mid : Triple
  hi : Triple
def valid (w : Word) := w.lo.valid ∧ (-1 ≤ w.bit ∧ w.bit ≤ 0) ∧ w.mid.valid ∧ w.hi.valid
def upper (w : Word) := 18724 + w.mid.value + 512*w.hi.value
def lower (w : Word) := 292 + w.lo.value + 512*(w.bit+1)
def total (w : Word) := 1024*upper w + lower w - 512

/--
id: F0161
from: [I0079, F0080]
keywords: [integer projection, rounding, sumcheck correction]

The correction belongs on the positive side of the sumcheck goal.
-/
theorem balance (w : Word) :
    total w - (w.lo.value + 512*w.bit + 1024*w.mid.value + 524288*w.hi.value) =
      1024*18724 + 292 := by
  unfold total lower upper
  ring

/--
id: F0162
from: [I0079, F0080, F0161]
keywords: [integer projection, rounding, quotient and remainder]

Ten signed cells simultaneously describe the remainder and the
quotient, using all possible words in the supported interval.
-/
theorem bounds (w : Word) (h : valid w) :
    (0 ≤ lower w ∧ lower w < 1024) ∧ (-131072 ≤ upper w ∧ upper w < 131072) ∧
    (-134217728 ≤ total w + 512 ∧ total w + 512 < 134217728) := by
  obtain ⟨l,b,m,t⟩ := h
  have h₁ := triple_bounds _ l
  have h₂ := triple_bounds _ m
  have h₃ := triple_bounds _ t
  unfold total lower upper
  omega

/--
id: F0163
from: [I0079, F0080, F0158, F0162]
keywords: [integer projection, rounding, digit encoding]

Registered projections always admit such a representation.
-/
theorem encode (a : ℤ) (ha : -134217728 ≤ a+512 ∧ a+512 < 134217728) :
    ∃ w, valid w ∧ total w = a := by
  let z := a + 512 + 134217728
  obtain ⟨l,hl,el⟩ := triple_exists (z%512) (by omega)
  obtain ⟨m,hm,em⟩ := triple_exists (z/1024%512) (by omega)
  obtain ⟨t,ht,et⟩ := triple_exists (z/524288) (by unfold z; omega)
  refine ⟨⟨l,z/512%2-1,m,t⟩,⟨hl,by change -1 ≤ z/512%2-1 ∧ z/512%2-1 ≤ 0; omega,hm,ht⟩,?_⟩
  simp only [total,lower,upper,z] at *
  omega

/--
id: F0164
from: [I0042, I0079, F0058, F0162]
keywords: [integer projection, rounding, field injectivity]

The scalar image is injective on legal words, even after reduction
to the actual prime field.
-/
theorem injective (u v : Word) (hu : valid u) (hv : valid v)
    (eq : (total u : ZMod P) = (total v : ZMod P)) : u = v := by
  obtain ⟨ul,ut,ua⟩ := bounds u hu
  obtain ⟨vl,vt,va⟩ := bounds v hv
  have e := Parity.no_wrap (M := 134218240) (by rw [abs_le]; omega)
    (by rw [abs_le]; omega) (by decide) eq
  have e₁ : lower u = lower v := by unfold total at e; omega
  have e₂ : upper u = upper v := by unfold total at e; omega
  have lo := triple_bounds _ hu.1
  have lo' := triple_bounds _ hv.1
  have mid := triple_bounds _ hu.2.2.1
  have mid' := triple_bounds _ hv.2.2.1
  unfold lower at e₁
  unfold upper at e₂
  have l := triple_unique _ _ hu.1 hv.1 (by omega)
  have b : u.bit = v.bit := by omega
  have m := triple_unique _ _ hu.2.2.1 hv.2.2.1 (by omega)
  have t := triple_unique _ _ hu.2.2.2 hv.2.2.2 (by omega)
  cases u
  cases v
  simp only [Word.mk.injEq] at *
  exact ⟨l,b,m,t⟩

/--
id: F0165
from: [I0079, F0158, F0160, F0162, F0164]
keywords: [integer projection, rounding, exact decoding]

One field equality gives the exact quotient and remainder.
-/
theorem decode (a : ℤ) (w : Word) (ha : |a| ≤ 100000000) (h : valid w)
    (eq : (a : ZMod P) = (total w : ZMod P)) :
    upper w = (a+512)/1024 ∧ lower w = (a+512)%1024 := by
  obtain ⟨l,u,_⟩ := bounds w h
  exact public_round a _ _ (by omega) (by rw [abs_le]; omega) l eq

end Akita.RoundTie
