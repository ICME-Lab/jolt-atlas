import Akita.PackedDivision

/-! I0473. A stronger integer witness on the surviving root certificate.
No short-product decision is needed on an arbitrary application candidate. -/
namespace Akita.WeakCheckpoint
open Finset Polynomial
noncomputable section
abbrev P : ℕ := 18446744073709551557
abbrev F := ZMod P
abbrev size (d : ℕ) := 2^(d+1)+2^(d+1)
variable {n d : ℕ}
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

def repr (v : Fin n → F) : Fin n → ℤ := fun i => (v i).val
def pack (v : Fin n → F) := WeakDivision.image P (repr v)

def Short (v : Fin n → F) : Prop :=
  ∃ a z : Fin n → ℤ, a ≠ 0 ∧ (∑ i, |a i|) ≤ 102 ∧ (∀ i, |z i| ≤ 1108343775) ∧
    WeakDivision.image P a * pack v = WeakDivision.image P z

def FieldRule (v : Fin n → F) (N H R : Fin n → ℤ) : Prop :=
  ∀ i, |N i| < 420000000000 ∧ |H i| ≤ 127 ∧ 0 ≤ R i ∧ R i < 65437 ∧
    (N i:F) + 32718 - (R i:F) = 65437 * (v i + 65536 * (H i:F))

def Whole (v : Fin n → F) (N H : Fin n → ℤ) : Prop :=
  ∀ i, v i + 65536*(H i:F) = (↑((N i+32718)/65437):F)

/--
id: F3245
from: [I0473, F0049, F3242, E03356, E03363]
keywords: [coefficient packing, scalar field, signed residual, public correction]

A pointwise field equation gives the required ring equation for an
arbitrary source, using its canonical field representatives solely to pack.
-/
theorem scalar (v : Fin n → F) (a : Fin n → ℤ)
    (h : ∀ i, (a i:F) = 65437*v i) :
    65437 * pack v = WeakDivision.image P a := by
  unfold pack WeakDivision.image OrbitProjection.side repr
  simp only [map_sum,map_mul,map_pow,mul_sum,h]
  refine sum_congr rfl fun i _ => ?_
  simp [mul_assoc, map_ofNat]

/--
id: F3246
from: [I0473, F3230, F3233, F3244, F3245, E03359, E03362]
keywords: [Akita, application relation, integer normalization, weak certificate, quotient]

On a weakly opened word the field-only rule recovers the exact
recombined normalization value at every position.
-/
theorem integer (v : Fin (size d) → F) (N H R : Fin (size d) → ℤ)
    (root : Short v) (field : FieldRule v N H R) : Whole v N H := by
  obtain ⟨a,z,ne,mass,hz,w⟩ := root
  let b := fun i => N i+32718-R i-65437*65536*H i
  have hb (i) : |b i| ≤ 2^40 := by
    obtain ⟨hn,hh,h0,h1,_⟩ := field i
    exact (SmallNorm.before _ _ _ hn hh ⟨h0,h1⟩).le
  have scale := scalar v b (by
    intro i
    obtain ⟨_,_,_,_,he⟩ := field i
    unfold b
    push_cast
    rw [he]
    ring)
  have all := PackedDivision.small d a b z (pack v) ne mass hb hz w scale
  intro i
  obtain ⟨hn,hh,h0,h1,he⟩ := field i
  obtain ⟨k,hk⟩ := all i
  unfold b at hk
  have hx : N i + 32718 - R i = 65437 * (k+65536*H i) := by omega
  have exactQ := (SmallNorm.integer _ _ _ _ hn hh ⟨h0,h1⟩ hx).2.1
  have nz : (65437:F) ≠ 0 := by decide
  rw [←exactQ]
  apply mul_left_cancel₀ nz
  rw [←he]
  have h := congrArg (fun t : ℤ => (t:F)) hx
  push_cast at h ⊢
  exact h

/--
id: F3247
from: [I0473, F3246, E03361, E03362]
keywords: [field-only rule, counterexample, weak certificate, application checkpoint]

The stronger semantic implication cannot be asserted on arbitrary
candidate vectors. No passing PCS certificate is supplied here.
-/
theorem fieldAlone (d : ℕ) :
    ∃ (v : Fin (size d) → F) (N H R : Fin (size d) → ℤ),
      FieldRule v N H R ∧ ¬Whole v N H ∧ ¬Short v := by
  let v := fun _ : Fin (size d) => (65437:F)⁻¹
  let N := fun _ : Fin (size d) => (-32717:ℤ)
  let z := fun _ : Fin (size d) => (0:ℤ)
  have nz : (65437:F) ≠ 0 := by decide
  have h : FieldRule v N z z := by
    intro i
    unfold v N z
    norm_num [mul_inv_cancel₀ nz]
  have bad : ¬Whole v N z := by
    intro whole
    have atzero := whole 0
    norm_num [v,N,z,nz] at atzero
  exact ⟨v,N,z,z,h,bad,fun e => bad (integer v N z z e h)⟩

variable {Y W : Type*}

def survives (suffix : Y → Prop) (tests : List (Y → Prop)) (y : Y) :=
  suffix y ∧ ∀ t ∈ tests, t y

/--
id: F3248
from: [I0473, E03362, E03363]
keywords: [checkpoint filters, plain stage, certificate restriction, source projection]

A plain stage keeps the certificate and each checkpoint takes a subset.
Adding a test is exactly intersection with the existing survivors.
-/
theorem filter (suffix : Y → Prop) (tests : List (Y → Prop)) (t : Y → Prop) (y : Y) :
    survives suffix (t::tests) y ↔ survives suffix tests y ∧ t y := by
  simp [survives]
  tauto

/--
id: F3249
from: [I0473, F3246, F3248, E03362, E03363]
keywords: [witness strengthening, Akita checkpoint, early source, late commitment, inference]

Use the existing witness map and existing tests. The last implication
is applied to actual survivors only. No test evaluates Short.
-/
theorem strengthen (suffix : Y → Prop) (tests : List (Y → Prop)) (wit : Y → W)
    (rel : W → Prop) (v : W → Fin (size d) → F) (N H R : W → Fin (size d) → ℤ)
    (weak : ∀ y, suffix y → Short (v (wit y)))
    (result : ∀ y, survives suffix tests y → rel (wit y))
    (application : ∀ x, rel x → FieldRule (v x) (N x) (H x) (R x))
    (y : Y) (hy : survives suffix tests y) :
    rel (wit y) ∧ Whole (v (wit y)) (N (wit y)) (H (wit y)) := by
  have h := result y hy
  exact ⟨h, integer _ _ _ _ (weak y hy.1) (application _ h)⟩

end
end Akita.WeakCheckpoint
