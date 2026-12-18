import Akita.Parity
import Mathlib.Tactic.Positivity
import Mathlib.Data.Finset.Max

/-! I0672. For a dyadic divisor, the *last* active shift of
one coefficient exposes the leading bit of the other residue. -/
namespace Akita.CarryProbes
open Finset
variable (b : ℕ)

def rem (a : ℤ) (i : ℕ) := (2^i*a)%(2^b)
def pivot (a : ℤ) (i : ℕ) :=
  i < b ∧ 2*rem b a i = 2^b ∧ ∀ j, i < j → j ≤ b → rem b a j = 0
def hit (a c : ℤ) (i j : ℕ) := 2^b ≤ rem b a i + rem b c j
def same (a c x y : ℤ) :=
  ∀ i j, i < b → j < b → (hit b a c i j ↔ hit b x y i j)

private theorem band (a : ℤ) (i : ℕ) :
    0 ≤ rem b a i ∧ rem b a i < 2^b :=
  ⟨Int.emod_nonneg _ (by positivity),Int.emod_lt_of_pos _ (by positivity)⟩

private theorem last (a : ℤ) : rem b a b = 0 := by simp [rem]

/--
id: F4603
from: [I0672, F0059, F4523, E04755]
keywords: [dyadic shift, Euclidean remainder, threshold bit, signed coefficient]

Doubling discards a single bit, including at exact equality.
-/
theorem next (a : ℤ) (i : ℕ) :
    rem b a (i+1) = 2*rem b a i - if 2^b ≤ 2*rem b a i then 2^b else 0 := by
  have e : rem b a (i+1) = (2*rem b a i)%(2^b) := by
    unfold rem
    rw [pow_succ',mul_assoc]
    conv_rhs => rw [Int.mul_emod,Int.emod_emod,← Int.mul_emod]
  rw [e]
  have r := band b a i
  split
  · calc
      _ = (2*rem b a i-2^b+2^b)%(2^b) := by rw [sub_add_cancel]
      _ = _ := by
        rw [Int.add_emod,Int.emod_self,add_zero,Int.emod_emod,
          Int.emod_eq_of_lt (by omega) (by omega)]
  · rw [sub_zero,Int.emod_eq_of_lt (by omega) (by omega)]

/--
id: F4604
from: [I0672, F4603, E04755]
keywords: [last nonzero shift, half modulus, binary pivot, residue class]

Any active residue has a final nonzero shift. That shift is
exactly half the modulus, even for a negative original coefficient.
-/
theorem findPivot (a : ℤ) (live : a%(2^b) ≠ 0) : ∃ i, pivot b a i := by
  let S := (range (b+1)).filter fun i => rem b a i ≠ 0
  have ne : S.Nonempty := ⟨0,by simp [S,rem,live]⟩
  let i := S.max' ne
  obtain ⟨le,active⟩ := mem_filter.mp (show i ∈ S from max'_mem S ne)
  have lt : i < b := by
    have hi := mem_range.mp le
    have di : i ≠ b := by intro eq; rw [eq] at active; exact active (last _ _)
    omega
  have gone (j : ℕ) (high : i < j) (small : j ≤ b) : rem b a j = 0 := by
    by_contra nz
    have bound : j ≤ i := le_max' S j (mem_filter.mpr ⟨mem_range.mpr (by omega),nz⟩)
    omega
  refine ⟨i,lt,?_,gone⟩
  have h := gone (i+1) (by omega) lt
  rw [next] at h
  split at h <;> omega

/--
id: F4605
from: [I0672, F0059, F0060, F4603, E04755]
keywords: [dyadic bit recovery, complete signature, backward induction, equality of remainders]

Equal top-bit tests through the final shift determine every bit.
-/
theorem bits (a x : ℤ)
    (test : ∀ i, i < b → (2^b ≤ 2*rem b a i ↔ 2^b ≤ 2*rem b x i)) :
    a%(2^b) = x%(2^b) := by
  have go (n i : ℕ) (h : i+n=b) : rem b a i = rem b x i := by
    induction n generalizing i with
    | zero =>
      rw [show i=b by omega,last,last]
    | succ n ih =>
      have e := ih (i+1) (by omega)
      rw [next,next,if_congr (test i (by omega)) rfl rfl] at e
      omega
  simpa [rem] using go b 0 (by omega)

private theorem off (a : ℤ) (zero : a%(2^b) = 0) (i : ℕ) : rem b a i = 0 := by
  unfold rem
  rw [Int.mul_emod,zero,mul_zero,Int.zero_emod]

private theorem active (a c : ℤ) (i j : ℕ) (e : hit b a c i j) :
    a%(2^b) ≠ 0 ∧ c%(2^b) ≠ 0 := by
  have r := band b a i
  have s := band b c j
  unfold hit at e
  constructor
  · intro h
    rw [off b a h] at e
    omega
  · intro h
    rw [off b c h] at e
    omega

/--
id: F4606
from: [I0672, F4604, F4605, E04755]
keywords: [carry probes, two nonzero residues, threshold recovery, power of two]

The last active row and column of the carry table are pivots for
reading the other operand. Neither pivot needs to be given separately.
-/
theorem recover (a c x y : ℤ) (ha : a%(2^b) ≠ 0) (hc : c%(2^b) ≠ 0)
    (h : same b a c x y) : a%(2^b) = x%(2^b) ∧ c%(2^b) = y%(2^b) := by
  obtain ⟨i,ib,ai,goneA⟩ := findPivot b a ha
  obtain ⟨j,jb,cj,goneC⟩ := findPivot b c hc
  have first : hit b x y i j := (h i j ib jb).mp (by unfold hit; omega)
  obtain ⟨hx,hy⟩ := active b x y i j first
  obtain ⟨k,kb,xk,goneX⟩ := findPivot b x hx
  obtain ⟨l,lb,yl,goneY⟩ := findPivot b y hy
  have other : hit b a c k l := (h k l kb lb).mpr (by unfold hit; omega)
  unfold hit at first other
  have ra := band b a k
  have rc := band b c l
  have rx := band b x i
  have ry := band b y j
  have ik : i = k := by
    rcases lt_trichotomy i k with lt|eq|gt
    · have := goneA k lt kb.le
      omega
    · exact eq
    · have := goneX i gt ib.le
      omega
  have jl : j = l := by
    rcases lt_trichotomy j l with lt|eq|gt
    · have := goneC l lt lb.le
      omega
    · exact eq
    · have := goneY j gt jb.le
      omega
  subst k l
  constructor
  · apply bits
    intro p hp
    have test := h p j hp jb
    unfold hit at test
    omega
  · apply bits
    intro p hp
    have test := h i p ib hp
    unfold hit at test
    omega

/--
id: F4607
from: [I0672, F4606, E04755]
keywords: [two-column equivalence, active pair, degenerate carry, sharp classification]

The only remaining ambiguity consists of pairs with a zero
residue, which never generate a carry.
-/
theorem classify (a c x y : ℤ) :
    same b a c x y ↔
      ((a%(2^b) = 0 ∨ c%(2^b) = 0) ∧ (x%(2^b) = 0 ∨ y%(2^b) = 0)) ∨
      (a%(2^b) = x%(2^b) ∧ c%(2^b) = y%(2^b)) := by
  constructor
  · intro h
    by_cases left : a%(2^b) = 0 ∨ c%(2^b) = 0
    · refine Or.inl ⟨left,?_⟩
      by_contra! bad
      have eq := recover b x y a c bad.1 bad.2 (fun i j hi hj => (h i j hi hj).symm)
      omega
    · rw [not_or] at left
      exact Or.inr (recover b a c x y left.1 left.2 h)
  · rintro (both|⟨p,q⟩) i j _ _
    · constructor
      · intro t
        have := active b a c i j t
        omega
      · intro t
        have := active b x y i j t
        omega
    · have cong (u v : ℤ) (k : ℕ) (eq : u%(2^b) = v%(2^b)) :
          rem b u k = rem b v k := by
        unfold rem
        rw [Int.mul_emod,eq,← Int.mul_emod]
      unfold hit
      rw [cong a x i p,cong c y j q]

end Akita.CarryProbes
