import Akita.Q4Early
import Akita.Q4Projection

/-! I0784. Optional independent range evidence. None of these bits
or the final cubic check is inferred from an old packet. -/
namespace Akita.Q4Aux
open Finset Q4Digits Q4Early
local instance : Fact (Nat.Prime RoundTie.P) := ⟨Carrier.prime64⟩
abbrev Bit := Fin 16
abbrev Site := Fin 32 × Cell × Bit
abbrev Bits := Fin 32 → Cell → Bit → Z
def width (j : Fin 32) := if j.val<28 then 16 else 10
def pack (b : Bit → Z) (k : ℕ) :=
  ∑ t ∈ range k, (2:Z)^t*b ⟨t%16,by omega⟩
def digit (b : Bits) (x : Site) := b x.1 x.2.1 x.2.2
def rebuild (d : Data) (b : Bits) (x : Site) :=
  if x.1.val<29 then d x.1 x.2.1-pack (b x.1 x.2.1) (width x.1) else 0
def test (d : Data) (b : Bits) (i : Bool) (x : Site) :=
  if i then digit b x*(digit b x-1) else rebuild d b x

/--
id: F5885
from: [I0784, E05530, E05531]
keywords: [Boolean digits, signed source, integer range, local certificate]

A binary expansion in the base field supplies an integer
representative. No bound on the original field source is used.
-/
theorem binary (b : Bit → Z) (h : ∀ i, b i*(b i-1)=0) (k : ℕ) :
    Lift (2^k) (pack b k) := by
  induction k with
  | zero => exact ⟨0,by unfold SharedDivisor.low; decide,by simp [pack]⟩
  | succ n ih =>
    obtain ⟨v,⟨a,c⟩,e⟩ := ih
    unfold pack at e ⊢
    rw [sum_range_succ,← e,pow_succ]
    rcases mul_eq_zero.mp (h ⟨n%16,by omega⟩) with z|z
    · exact ⟨v,⟨a,by omega⟩,by rw [z,mul_zero,add_zero]⟩
    · refine ⟨v+2^n,⟨by omega,by omega⟩,?_⟩
      rw [sub_eq_zero.mp z,mul_one,Int.cast_add,Int.cast_pow,Int.cast_ofNat]

/--
id: F5886
from: [I0784, F5881, F5885]
keywords: [independent bit proof, activation column, prerequisite, no circularity]

Checking both tables pointwise establishes every early range
using neither a normalization cell nor a late histogram.
-/
theorem early (d : Data) (b : Bits) (ok : ∀ i x, test d b i x=0) :
    Bounded d ∧ ∀ r : Q4Gate.Table, Stable r d := by
  have z (j : Fin 32) (hj : j.val<29) (i : Cell) :
      Lift (2^width j) (d j i) := by
    have e : d j i=pack (b j i) (width j) :=
      sub_eq_zero.mp (by simpa [test,rebuild,hj] using (ok false (j,i,0)))
    rw [e]
    exact binary _ (fun k => ok true (j,i,k)) _
  have a : Bounded d := by
    constructor
    · intro j h i
      have q := z j (by omega) i
      rw [width,if_pos h] at q
      exact q
    exact fun i => z 28 (by decide) i
  exact ⟨a, fun r => functional r d a⟩

variable {F : Type*} [Field F]
open Suffix
noncomputable def liftTest (f : Z →+* F) (d : Data) (b : Bits)
    (e : RowCheck.Row 23 ≃ Site) (i : Bool) (x : RowCheck.Row 23) :=
  f (test d b i (e x))

/--
id: F5887
from: [I0784, F5883, F5886]
keywords: [last mix, late independence, signed trace, auxiliary range, preexisting error]

With the old scalar and trace fixed before the new point,
an invalid dictionary or an old error costs at most 24 field
units to hide in the combined sum before sumcheck.
-/
theorem price [Fintype F] [DecidableEq F] (f : Z →+* F) (d : Data) (b : Bits)
    (e : RowCheck.Row 23 ≃ Site) (old : F) (bad : old≠0 ∨ ¬Bounded d)
    (s : Finset (V F 23 × (Bool → F)))
    (ok : ∀ p ∈ s, Q4Projection.mix (fun _ => old) (liftTest f d b e) p.1 p.2=0) :
    bound (Q F) 24 s := by
  refine Q4Projection.cost _ _ ?_ s ok
  rcases bad with h|h
  · exact .inl fun _ => h
  right
  by_contra! allZero
  refine h (early d b ?_).1
  intro i x
  apply f.injective
  have a := allZero i (e.symm x)
  simpa only [liftTest,Equiv.apply_symm_apply,map_zero] using a

open Polynomial
/--
id: F5888
from: [I0784, E05531]
keywords: [cubic trace, same terminal, Booleanity, reconstructed word, affine offset]

Use the same opened scalar A, including on the auxiliary planes.
On a variable line the augmented product has degree at most three.
-/
theorem degree (a w r e : F[X]) (l u : F)
    (ha : a.natDegree≤1) (hw : w.natDegree≤1) (hr : r.natDegree≤1)
    (he : e.natDegree≤1) :
    (a*(w+C l*r)+C u*e*a*(a-1)).natDegree≤3 ∧
    ∀ x, (a*(w+C l*r)+C u*e*a*(a-1)).eval x=
      a.eval x*(w.eval x+l*r.eval x)+u*e.eval x*a.eval x*(a.eval x-1) := by
  constructor
  · compute_degree!
    omega
  intro x
  simp only [eval_add,eval_sub,eval_mul,eval_C,eval_one]

/--
id: F5889
from: [I0784, E05530, E05531, F5888]
keywords: [bit placement, padding, coefficient count, trace arity, protocol change]

Sixteen aligned planes fill one 23-bit address space. Ending on
the same scalar adds only one transmitted coefficient per round.
-/
theorem layout :
    Fintype.card Site=2^23 ∧ 16384*(28*16+10)=7503872 ∧
    1946+68+14≤2032 ∧ 2032+16=2048 ∧ 2032%16=0 ∧
    (2^23:ℕ)=16*512*1024 ∧ (3-2)*30*16=480 := by
  rw [Fintype.card_prod,Fintype.card_prod,Fintype.card_fin,Fintype.card_fin,Fintype.card_fin]
  decide

/--
id: F5890
from: [I0784, F5888, F5889]
keywords: [reconstruction transpose, independent check, linear weights, signed trace]

At one physical word, move its unsigned bias to the verifier
and send each bit coefficient back to its own signed position.
Padding and unused high digits have zero reconstruction weight.
-/
theorem transpose (s l u : F) (k : ℕ) (bits w : ℕ → F) :
    l*(s+32768-∑ i ∈ range k, 2^i*bits i) +
      u*(∑ i ∈ range 16, w i*(bits i*(bits i-1))) =
    32768*l+l*s+(∑ i ∈ range k, (-l*2^i)*bits i)+
      ∑ i ∈ range 16, u*w i*bits i*(bits i-1) := by
  simp only [mul_assoc,← mul_sum]
  ring

end Akita.Q4Aux
