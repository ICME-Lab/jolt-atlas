import Akita.Entry
import Akita.RoundedRows

/-! A routed matrix sum and an integer, unrounded first maximum.
This file does not assume that an Akita commitment enforces octal digits. -/
namespace Akita.Routed
open Finset RoundTie RoundedRows

section matrices
variable {F M O T I K : Type*} [Field F]

/--
id: F0633
from: [I0142, F0253]
keywords: [FlashProve, routed MoE, tile tags]

Tagging after the sum over all tiles for a common output is equivalent to tagging each tile with its owner.
-/
theorem group [Fintype M] [Fintype O] [DecidableEq O] (owner : M → O)
    (a : O → F) (x : M → F) :
    (∑ o, a o * ∑ m, if owner m = o then x m else 0) = ∑ m, a (owner m) * x m := by
  simp only [mul_sum]
  rw [sum_comm]
  simp [mul_ite]

/--
id: F0634
from: [I0142]
keywords: [FlashProve, routed MoE, expert dispatch]

Zero filling all unselected experts recovers the unique routed contribution.
-/
theorem dispatch [Fintype M] [DecidableEq M] (pick : T → M) (w : M → F) (t : T) (x : F) :
    (∑ e, w e * if pick t = e then x else 0) = w (pick t) * x := by
  simp [mul_ite]

/--
id: F0635
from: [I0142, F0253]
keywords: [FlashProve, routed MoE, shared matrix product]

Two independent contractions of a matrix product share a single inner index.
-/
theorem tile [Fintype T] [Fintype I] [Fintype K] (a : I → F) (b : T → F)
    (w : I → K → F) (x : T → K → F) (tag : F) :
    tag * (∑ t, b t * ∑ i, a i * ∑ k, w i k * x t k) =
    ∑ k, (∑ i, a i * w i k) * (tag * ∑ t, b t * x t k) := by
  simp_rw [SharedRows.middle w a, mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro k _
  exact sum_congr rfl fun _ _ => by ring

variable [Fintype M] [Fintype O] [Fintype T] [Fintype I] [Fintype K] [DecidableEq O]

/--
id: F0636
from: [I0142, F0633, F0635]
keywords: [FlashProve, routed MoE, grouped contractions]

An arbitrary grouping of tiled and routed products leaves a single inner sum per tile.
-/
theorem combined (owner : M → O) (a : I → F) (b : T → F) (tags : O → F)
    (w : M → I → K → F) (x : M → T → K → F) :
    (∑ o, tags o * ∑ t, b t * ∑ i, a i *
        ∑ m, if owner m = o then ∑ k, w m i k * x m t k else 0) =
      ∑ m, ∑ k, (∑ i, a i * w m i k) * (tags (owner m) * ∑ t, b t * x m t k) := by
  simp_rw [← tile a b]
  rw [← group owner tags (fun m => ∑ t, b t * ∑ i, a i * ∑ k, w m i k * x m t k)]
  apply sum_congr rfl
  intro o _
  congr 1
  rw [show (∑ m, if owner m = o then ∑ t, b t * ∑ i, a i * ∑ k, w m i k * x m t k else 0) =
      ∑ m, ∑ t, b t * ∑ i, a i * (if owner m = o then ∑ k, w m i k * x m t k else 0) from
        sum_congr rfl fun m _ => by by_cases e : owner m = o <;> simp [e]]
  rw [sum_comm (s:=univ) (t:=univ) (f:=fun m t => b t * ∑ i, a i *
    (if owner m = o then ∑ k, w m i k * x m t k else 0))]
  apply sum_congr rfl
  intro t _
  rw [← mul_sum]
  congr 1
  simp only [mul_sum]
  rw [sum_comm (s:=univ) (t:=univ) (f:=fun i m => a i *
    (if owner m = o then ∑ k, w m i k * x m t k else 0))]

end matrices

/--
id: F0637
from: [I0142]
keywords: [FlashProve, routed MoE, premature rounding]

Rounding the two halves separately can change the prescribed result even for nonnegative inputs.
-/
theorem roundOnce :
    ((1+1+1:ℤ)/2 = 1) ∧ (1+1:ℤ)/2 + (1+1:ℤ)/2 = 2 := by decide

def cap : ℤ := 512*2047*4095

def decode (v : ℤ) (w i : ℕ) (ds : List ℤ) :=
  v - (if i < w then 1 else 0) - if i = w then 0 else unpack ds

def Valid (a : ℕ → ℤ) (w : ℕ) (v : ℤ) :=
  a w = v ∧ (∀ i < 512, a i ≤ v) ∧ ∀ i < w, a i < v

/--
id: F0638
from: [I0142, F0193]
keywords: [FlashProve, routed MoE, modular wraparound]

Eleven valid octal cells and bounded logits make a congruence over the Akita base field an integer equality.
-/
theorem noWrap (z v : ℤ) (w i : ℕ) (ds : List ℤ) (dz : |z| ≤ cap) (dv : |v| ≤ cap)
    (bits : validDigits ds) (len : ds.length = 11)
    (eq : (z : ZMod P) = (decode v w i ds : ZMod P)) : z = decode v w i ds := by
  have b := bounded ds bits
  rw [len] at b
  rw [abs_le] at dz dv
  unfold cap at dz dv
  refine Parity.no_wrap (M:=2^34) ?_ ?_ (by decide) eq
  · rw [abs_le]; omega
  · rw [abs_le]; unfold decode; split <;> split <;> omega

/--
id: F0639
from: [I0142, F0193, F0194, F0638]
keywords: [FlashProve, routed MoE, first maximum]

Under these bounds the masked gaps characterize exactly the first index attaining the unrounded maximum.
-/
theorem first (a : ℕ → ℤ) (w : ℕ) (v : ℤ) (hw : w < 512)
    (da : ∀ i < 512, |a i| ≤ cap) (dv : |v| ≤ cap) :
    (∀ i < 512, ∃ ds, validDigits ds ∧ ds.length = 11 ∧
      (a i : ZMod P) = (decode v w i ds : ZMod P)) ↔ Valid a w v := by
  constructor
  · intro ok
    have e (i : ℕ) (hi : i < 512) : ∃ ds, 0 ≤ unpack ds ∧ a i = decode v w i ds := by
      obtain ⟨ds,h,l,q⟩ := ok i hi
      exact ⟨ds,(bounded ds h).1,noWrap _ _ _ _ _ (da i hi) dv h l q⟩
    refine ⟨?_,?_,?_⟩
    · obtain ⟨ds,_,u⟩ := e w hw
      simpa [decode] using u
    · intro i hi
      obtain ⟨ds,z,u⟩ := e i hi
      unfold decode at u
      split at u <;> split at u <;> omega
    · intro i hi
      obtain ⟨ds,z,u⟩ := e i (by omega)
      simp only [decode,if_pos hi,if_neg hi.ne] at u
      omega
  · rintro ⟨win,le,lt⟩ i hi
    let loss := v - (if i < w then 1 else 0) - a i
    have range : 0 ≤ loss ∧ loss < 8^11 := by
      have h := da i hi
      rw [abs_le] at dv h
      unfold cap at dv h
      have ae := le i hi
      unfold loss
      split
      · rename_i hlt
        have := lt i hlt
        omega
      · omega
    obtain ⟨ds,l,h,read⟩ := complete 11 loss range
    refine ⟨ds,h,l,?_⟩
    have eq : a i = decode v w i ds := by
      unfold decode
      by_cases same : i = w
      · simp [same,win]
      · rw [if_neg same,read];unfold loss;ring
    rw [eq]

/--
id: F0640
from: [I0142]
keywords: [FlashProve, routed MoE, octal gap bound]

Eleven octal cells suffice. Both the down projection and the separate 32-bit contractions stay below the integer precision limit of binary64.
-/
theorem bounds :
    2*cap < 8^11 ∧ 8^10 ≤ 2*cap ∧ (1024:ℤ)*4095*32768*4095 < 2^53 ∧
      (512:ℤ)*4095*(2^32-1) < 2^53 ∧ 2*(2:ℕ)^53 < P := by decide

/--
id: F0641
from: [I0142]
keywords: [FlashProve, routed MoE, padding cost]

Count the real and padded matrix elements and the two gap tables for the 64-position fixture.
-/
theorem geometry :
    4*(4+6) + 4*(4+3+1+4*3)+1 = 121 ∧
    4*(3+6)*512^2 + 4*((3+3+4*3)*512^2+4*512) + 512^2 = 28581888 ∧
    64*512*11 ≤ 2*2^18 ∧ 64*512*11 > 2^18 ∧ 121*512^2 = 31719424 := by decide

section sound
open Transcript Tagged RowCheck Suffix
variable {F : Type*} [Field F] [Fintype F] [DecidableEq F]

/--
id: F0642
from: [I0142, F0604, F0612, F0618]
keywords: [FlashProve, routed MoE, adaptive sumcheck]

After the initial random linear combination, an adaptive nonzero residual has eighteen degree-nine rounds.
-/
theorem after (ok : Good F 8) (t : Messages F 8 18) (z : F) (ne : z ≠ 0)
    (s : Finset (V F 18)) (passed : ∀ v ∈ s, run t z v = 0) :
    bound (Q F) 162 s := by
  have size : s.card ≤ ∑ x, miss (play ok t z) x := by
    calc
      _ = ∑ _ ∈ s, 1 := by simp
      _ ≤ ∑ x ∈ s, miss (play ok t z) x :=
        sum_le_sum fun x hx => lost ok t z x ne (passed x hx)
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => Nat.zero_le _)
  unfold bound Q V
  rw [Fintype.card_fun,Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ size).trans (Tagged.adaptive (play ok t z))

/--
id: F0643
from: [I0142, F0616, F0642]
keywords: [FlashProve, routed MoE, interactive soundness]

Count accepting histories for a false fixed residual family with correct terminal reads, including a shared evaluation point.
-/
theorem interactive {p : ℕ} [CharP F p] (hp : 9 < p)
    (t : Fin 123 → Table 33 F) (small : ∀ i, (t i).arity ≤ 18) (bad : Entry.wrong t)
    (strategy : V F (123+33) → Messages F 8 18)
    (a : Finset (V F (123+33) × V F 18))
    (passed : ∀ xy ∈ a, run (strategy xy.1) (Entry.mix t xy.1) xy.2 = 0) :
    bound (Q F) 181 a := by
  refine Suffix.join a _ _ 19 162 (Entry.tables t small bad (Equiv.refl _)) ?_
  intro x hx
  have ne : Entry.mix t x ≠ 0 := fun e => hx (mem_filter.mpr ⟨mem_univ _,e⟩)
  refine after (good hp) (strategy x) _ ne _ (fun y hy => ?_)
  exact passed (x,y) (by simpa only [sectionAt,mem_filter,mem_univ,true_and] using hy)
end sound

/--
id: F0644
from: [I0142, F0643]
keywords: [FlashProve, routed MoE, error budget]

Numerical allowance for the interactive algebraic bound plus nineteen hypothetical independent error contributions, without assigning any such bound to the implementation.
-/
theorem budget :
    181 / (18446744073709551557^2:ℚ) + 19/2^160 < 1/2^120 := by norm_num
end Akita.Routed
