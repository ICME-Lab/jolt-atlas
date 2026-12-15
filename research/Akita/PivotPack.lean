import Akita.SharedFibers

/-! I0313. Two prime residues with a common pivot digit. All
interval hypotheses are on values before general field projections. -/
namespace Akita.PivotPack
open Finset Function
noncomputable section
variable {p : ℕ}

def Fits (p M N B L t : ℕ) : Prop :=
  0 < M ∧ 0 < L ∧ M*t ≤ p ∧ N ≤ L*t ∧ N + L*(B-1) ≤ p

instance (p M N B L t : ℕ) : Decidable (Fits p M N B L t) := by
  unfold Fits
  infer_instance

def pair (p : ℕ) (M L a c z : ℤ) : ZMod p × ZMod p :=
  (↑(a+M*z), ↑(c+L*z))

def unpack (M L t : ℤ) (y : ZMod p × ZMod p) : ℤ × ℤ × ℤ :=
  let v := (y.2.val : ℤ)
  let h := v / L - t + 1
  let r := ((y.1 - ↑(M*h)).val : ℤ)
  let z := h + r/M
  (r%M, v-L*z, z)

/--
id: F2208
from: [I0313, E02494, E02495]
keywords: [pivot digit, modular packing, exact decoder, bounded differences]

The second coordinate gives a window of t possible pivot values.
The shifted first coordinate identifies the value inside that window.
-/
theorem recover [NeZero p] {M N B L t : ℕ} (ok : Fits p M N B L t)
    (a c z : ℤ) (ha : 0 ≤ a ∧ a < M) (hc : 0 ≤ c ∧ c < N)
    (hz : 0 ≤ z ∧ z < B) :
    unpack M L t (pair p M L a c z) = (a,c,z) := by
  obtain ⟨hm,hl,hp,hn,hb⟩ := ok
  have m : 0 < (M:ℤ) := by exact_mod_cast hm
  have l : 0 < (L:ℤ) := by exact_mod_cast hl
  have hi : (N:ℤ) + L*((B:ℤ)-1) ≤ p := by
    have b : 1 ≤ B := by omega
    have w : (N:ℤ)+L*↑(B-1) ≤ p := by exact_mod_cast hb
    rwa [Nat.cast_sub b, Nat.cast_one] at w
  have lo : (N:ℤ) ≤ (L:ℤ)*t := by exact_mod_cast hn
  have big : (M:ℤ)*t ≤ p := by exact_mod_cast hp
  have lt : c/L < (t:ℤ) := Int.ediv_lt_of_lt_mul l
    (hc.2.trans_le (by rw [mul_comm]; exact lo))
  have nn := Int.ediv_nonneg hc.1 l.le
  let h : ℤ := (c + L*z)/L - t + 1
  have win : 0 ≤ z-h ∧ z-h < t := by
    dsimp [h]
    rw [Int.add_mul_ediv_left _ _ l.ne']
    omega
  have lift (x : ℤ) (hx : 0 ≤ x ∧ x < p) :
      (((x : ZMod p).val) : ℤ) = x := by
    rw [ZMod.val_intCast, Int.emod_eq_of_lt hx.1 hx.2]
  have right : (((↑(c+(L:ℤ)*z) : ZMod p).val) : ℤ) = c+L*z :=
    lift _ ⟨add_nonneg hc.1 (mul_nonneg l.le hz.1), by
      have := mul_le_mul_of_nonneg_left (show z ≤ (B:ℤ)-1 by omega) l.le
      omega⟩
  have left : (((↑(a+(M:ℤ)*z) - ↑((M:ℤ)*h) : ZMod p).val) : ℤ) = a+M*(z-h) := by
    rw [← Int.cast_sub, show a+M*z-M*h=a+M*(z-h) by ring]
    refine lift _ ⟨add_nonneg ha.1 (mul_nonneg m.le win.1), ?_⟩
    have step := mul_le_mul_of_nonneg_left (show z-h+1 ≤ t by omega) m.le
    rw [mul_add, mul_one] at step
    omega
  simp only [unpack,pair,right]
  change (let r := (((↑(a+(M:ℤ)*z) - ↑((M:ℤ)*h) : ZMod p).val) : ℤ)
          (r%M, c+L*z-L*(h+r/M), h+r/M)) = _
  rw [left]
  simp only [Int.add_mul_ediv_left _ _ m.ne', Int.ediv_eq_zero_of_lt ha.1 ha.2,
    Int.add_mul_emod_self_left, Int.emod_eq_of_lt ha.1 ha.2]
  congr 1
  ext <;> ring

/--
id: F2209
from: [I0313, F2208, E02494]
keywords: [linear encoding, signed dot product, known offsets, prime residues]

Each coordinate commutes with an arbitrary integer contraction.
Any fixed origin can be subtracted afterwards.
-/
theorem linear {I : Type*} [Fintype I] (p : ℕ) (M L : ℤ) (x a c z : I → ℤ) :
    pair p M L (∑ i, x i * a i) (∑ i, x i * c i) (∑ i, x i * z i) =
      ∑ i, x i • pair p M L (a i) (c i) (z i) := by
  ext <;> simp [pair,Prod.fst_sum,Prod.snd_sum,zsmul_eq_mul,mul_sum,← sum_add_distrib]
  all_goals exact sum_congr rfl fun i _ => by ring

def radix {b n : ℕ} (d : Fin n → Fin b) := ∑ i, b^i.val * (d i).val

/--
id: F2210
from: [I0313, E02496]
keywords: [radix pack, bounded digit, side word]

Each side word from n digits is below the n-th power of the base.
-/
theorem size {b n : ℕ} (d : Fin n → Fin b) : radix d < b^n := by
  induction n with
  | zero => simp [radix]
  | succ n ih =>
    let e : Fin n → Fin b := fun i => d i.castSucc
    have low := ih e
    have high := Nat.mul_le_mul_left (b^n) (show (d (Fin.last n)).val + 1 ≤ b by omega)
    rw [Nat.mul_add,Nat.mul_one] at high
    unfold radix
    rw [Fin.sum_univ_castSucc, pow_succ]
    change radix e + b^n * (d (Fin.last n)).val < _
    omega

/--
id: F2211
from: [I0313, F2210]
keywords: [radix, digit uniqueness, fixed length]

The side words uniquely encode the digit arrays including leading zeros.
-/
theorem digits {b n : ℕ} (hb : 0 < b) :
    Injective (radix (n := n) (b := b)) := by
  induction n with
  | zero => exact fun _ _ _ => funext fun i => Fin.elim0 i
  | succ n ih =>
    have split (d : Fin (n+1) → Fin b) :
        radix d = (d 0).val + b * radix (fun i : Fin n => d i.succ) := by
      unfold radix
      rw [Fin.sum_univ_succ]
      simp [pow_succ',mul_sum,mul_assoc]
    intro x y h
    rw [split,split] at h
    have z := congrArg (· % b) h
    simp only [Nat.add_mul_mod_self_left,Nat.mod_eq_of_lt (x 0).isLt,
      Nat.mod_eq_of_lt (y 0).isLt] at z
    have a := Nat.mul_left_cancel hb (Nat.add_left_cancel
      (show (x 0).val + b * radix (fun i : Fin n => x i.succ) =
        (x 0).val + b * radix (fun i : Fin n => y i.succ) by rwa [← z] at h))
    funext i
    refine Fin.cases (Fin.ext z) (fun j => ?_) i
    exact congrFun (ih a) j

abbrev P := OrbitProjection.prime

def side (w : ℕ) := if w=1 then 62 else (127/w)/2
def middle (w : ℕ) := 127/w - 2*side w
def cap (w : ℕ) := (2^w)^side w
def depth (w : ℕ) := (2^w)^middle w
def shift (w : ℕ) := if w=1 then 3 else 2^(63-w*side w)
def step (w : ℕ) := if w=1 then 1537228672809129302 else 2^(2*(w*side w)-63)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
private theorem widths :
    ∀ i : Fin 63, let w := i.val+1
      2*side w + middle w = 127/w ∧ Fits P (cap w) (cap w) (depth w) (step w) (shift w) := by
  decide +kernel

/--
id: F2212
from: [I0313, F2208, E02496]
keywords: [finite certificate, uniform digit capacity, prime64, pivot window]

For each positive width up to 63, the two side words and the pivot
contain floor(127/w) digits and meet the decoder inequalities.
-/
theorem fits_all (w : ℕ) (lo : 1 ≤ w) (hi : w ≤ 63) :
    2*side w + middle w = 127/w ∧ Fits P (cap w) (cap w) (depth w) (step w) (shift w) := by
  have h := widths ⟨w-1,by omega⟩
  dsimp only at h
  rwa [Nat.sub_add_cancel lo] at h

abbrev Box (w : ℕ) :=
  (Fin (side w) → Fin (2^w)) × (Fin (side w) → Fin (2^w)) × (Fin (middle w) → Fin (2^w))

def packed (w : ℕ) (d : Box w) : ZMod P × ZMod P :=
  pair P (cap w) (step w) (radix d.1) (radix d.2.1) (radix d.2.2)

/--
id: F2213
from: [I0313, F2208, F2210, F2211, F2212]
keywords: [linear packing, bounded input, quadratic extension, prime64]

This concrete map, given by two modular linear forms on the
digits, is injective for every certified width.
-/
theorem fits_injective (w : ℕ) (lo : 1 ≤ w) (hi : w ≤ 63) : Injective (packed w) := by
  have dec (d : Box w) :
      unpack (cap w) (step w) (shift w) (packed w d) =
        (↑(radix d.1),↑(radix d.2.1),↑(radix d.2.2)) := by
    apply recover (fits_all w lo hi).2
    · exact ⟨by positivity,Int.ofNat_lt.mpr (size _)⟩
    · exact ⟨by positivity,Int.ofNat_lt.mpr (size _)⟩
    · exact ⟨by positivity,Int.ofNat_lt.mpr (size _)⟩
  intro x y eq
  have a := (dec x).symm.trans ((congrArg (unpack (cap w) (step w) (shift w)) eq).trans (dec y))
  simp only [Prod.mk.injEq, Nat.cast_inj] at a
  exact Prod.ext (digits (by positivity) a.1)
    (Prod.ext (digits (by positivity) a.2.1) (digits (by positivity) a.2.2))

/--
id: F2214
from: [I0313, F2213, E02496]
keywords: [cardinality bound, exact capacity, digit packing]

An arbitrary decoder does not allow another independent w-bit
integer, even if the encoding may be nonlinear.
-/
theorem upper (w k : ℕ) (lo : 1 ≤ w)
    (f : (Fin k → Fin (2^w)) → ZMod P × ZMod P) (inj : Injective f) :
    k ≤ 127/w := by
  have b := Fintype.card_le_of_injective f inj
  rw [Fintype.card_fun,Fintype.card_fin,Fintype.card_fin,Fintype.card_prod,
    ZMod.card,← Nat.pow_mul] at b
  apply (Nat.le_div_iff_mul_le lo).mpr
  rw [mul_comm]
  have lt : P*P < 2^128 := by decide
  have h := (Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp (b.trans_lt lt)
  omega

/--
id: F2215
from: [I0313, E02497]
keywords: [zero test, bounded residual, kernel, difference box]

Detecting every nonzero bounded residual is equivalent to decoding
the one-sided box whose differences give the residual bounds.
-/
theorem residual {I H : Type*} [AddCommGroup H] (f : (I → ℤ) →+ H)
    (b : I → ℤ) (pos : ∀ i, 0 ≤ b i) :
    (∀ z, (∀ i, |z i| ≤ b i) → f z = 0 → z = 0) ↔
    Set.InjOn f {x | ∀ i, 0 ≤ x i ∧ x i ≤ b i} := by
  constructor
  · intro ok x hx y hy eq
    apply sub_eq_zero.mp
    apply ok
    · intro i
      change |x i - y i| ≤ b i
      have := hx i
      have := hy i
      exact abs_le.mpr (by omega)
    · rw [map_sub,eq,sub_self]
  · intro inj z hz eq
    let x := fun i => max (z i) 0
    let y := fun i => max (-z i) 0
    have e : z = x-y := by funext i; simp [x,y]
    have h : x = y := by
      apply inj
      · intro i
        have := abs_le.mp (hz i)
        have := pos i
        dsimp [x]
        omega
      · intro i
        have := abs_le.mp (hz i)
        have := pos i
        dsimp [y]
        omega
      · apply sub_eq_zero.mp
        rw [← map_sub, ← e, eq]
    rw [e,h,sub_self]


/--
id: F2216
from: [I0313, E02495]
keywords: [difference cover, residue interval, saturated coordinate]

An interval occupying more than half the field has all possible
residues as differences.
-/
theorem cover [NeZero p] {b : ℕ} (wide : p < 2*b) (u : ZMod p) :
    ∃ x y : Fin b, (↑x.val : ZMod p) - y.val = u := by
  by_cases h : u.val < b
  · exact ⟨⟨u.val,h⟩,⟨0,by omega⟩,by simp⟩
  · have lt := ZMod.val_lt u
    refine ⟨⟨0,by omega⟩,⟨p-u.val,by omega⟩,?_⟩
    change (↑(0:ℕ) : ZMod p) - ↑(p-u.val) = u
    rw [Nat.cast_sub lt.le]
    simp

/--
id: F2217
from: [I0313, F2216, E02495]
keywords: [modular linear code, heterogeneous widths, quotient obstruction]

If one input enters additively and is wider than half the prime,
injectivity on its interval forces injectivity on a whole field line.
The other coordinates may use any map.
-/
theorem saturated [NeZero p] {b : ℕ} {T H : Type*} [AddCommGroup H]
    (wide : p < 2*b) (g : ZMod p →+ H) (h : T → H)
    (ok : Injective (fun z : Fin b × T => g z.1.val + h z.2)) :
    Injective (fun z : ZMod p × T => g z.1 + h z.2) := by
  rintro ⟨a,s⟩ ⟨c,t⟩ eq
  change g a + h s = g c + h t at eq
  obtain ⟨x,y,e⟩ := cover wide (a-c)
  have r : g x.val - g y.val = g a - g c := by rw [← map_sub,e,map_sub]
  have d : (x,s) = (y,t) := by
    apply ok
    change g x.val + h s = g y.val + h t
    rw [← sub_eq_zero]
    calc
      _ = (g x.val-g y.val) + (h s-h t) := by abel
      _ = 0 := by rw [r,show g a - g c + (h s - h t) = g a + h s - (g c + h t) by abel,
        eq,sub_self]
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj d
  have ac : a = c := sub_eq_zero.mp (e.symm.trans (sub_self _))
  rw [ac]

/--
id: F2218
from: [I0313, F2217, F2214]
keywords: [63-bit input, mixed widths, additive packing, impossibility]

The 63, 32 and 32-bit box fits in two residues by total cardinality.
A code additive in the 63-bit coordinate cannot attain it.
-/
theorem mixed (g : ZMod P →+ ZMod P × ZMod P)
    (h : Fin (2^32) × Fin (2^32) → ZMod P × ZMod P) :
    2^127 < P*P ∧ ¬Injective (fun z : Fin (2^63) × Fin (2^32) × Fin (2^32) =>
      g z.1.val + h z.2) := by
  refine ⟨by decide, fun ok => ?_⟩
  have b := Fintype.card_le_of_injective _ (saturated (by decide) g h ok)
  simp only [Fintype.card_prod, Fintype.card_fin,ZMod.card] at b
  exact (by decide : ¬ P * (2^32 * 2^32) ≤ P * P) b

/--
id: F2219
from: [I0313, I0257, I0305, E02497]
keywords: [head gap, proposed score, exact residual, signed weight, Q10]

For |score| and |winner| at most H, an unsigned w-bit gap
and a tie correction bounded by D suffice before checking the gap.
-/
theorem gap (v score g d H D : ℤ) (w : ℕ)
    (hv : |v| ≤ H) (hs : |score| ≤ H) (hg : 0 ≤ g ∧ g < 2^w)
    (hd : |d| ≤ D) :
    |v-d-g-score| ≤ 2*H + 2^w - 1 + D := by
  have := abs_le.mp hd
  have := abs_le.mp hv
  have := abs_le.mp hs
  exact abs_le.mpr (by omega)

/--
id: F2220
from: [I0313, F2219, F2212, I0257, O0121]
keywords: [integer residual, Maverick, Q10, pivot packing, head width]

Under the respective machine and registered data bounds three
Maverick gap errors or four Q10 gap errors fit a zero test.
-/
theorem heads :
    2*(5120*2047*4096) + 2^37 < (2:ℕ)^38 ∧ 127/38=3 ∧
    2*231224404 + 2^29 + 1023 < (2:ℕ)^30 ∧ 127/30=4 := by decide

/--
id: F2221
from: [I0313, F2219, F2220, O0121, E02498]
keywords: [rounded winner, negative ties, Q10, correction bound]

The rounded Q10 threshold is a correction of at most 1024
to the raw winning score, including strict earlier positions.
-/
theorem tie (v i : ℤ) (bit : i = 0 ∨ i = 1) :
    ∃ d : ℤ, |d| ≤ 1024 ∧ 1024*((v+512)/1024)+511-1024*i = v-d := by
  refine ⟨(v+512)%1024 + 1024*i - 1023,abs_le.mpr (by omega),?_⟩
  omega

end
end Akita.PivotPack
