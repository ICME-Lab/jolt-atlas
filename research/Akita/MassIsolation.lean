import Akita.MassTail
import Akita.DirectGaps
import Akita.HeadBudget

/-! I0561. Exact common mass with a finite shifted table, even off panel. -/
namespace Akita.MassIsolation
open Finset CommonMass RoundTie
variable {J C : Type*} [Fintype J] [Fintype C]

/--
id: F3795
from: [I0561, F2879, F2881, F2884, E03953]
keywords: [Qwen3-0.6B, rotary projection, query and key norm, rounded radius]

At the registered gain and phase caps every rounded head has radius 1666.
-/
theorem radius (S h D : ℝ) (x y : Fin 128 → ℝ) (pos : 0 < h)
    (scale : h*128 ≤ D) (root : 32*S+4295 < (h+1)^2)
    (raw : D^2 * DeltaEnergy.sq x ≤ (257*4668)^2*S)
    (err : ∀ i, |x i-y i| ≤ 1/2) : DeltaEnergy.sq y ≤ 1666^2 := by
  have b := HeadBudget.radius 32 S h D 128 (257*4668) 1660 _
    (by norm_num) scale (by positivity) root raw (by norm_num)
  rw [mul_pow] at b
  have pp : 0 < D := by linarith
  have bx := le_of_mul_le_mul_left b (pow_pos pp 2)
  convert HeadBudget.rounded x y 1660 6 (by norm_num) (by norm_num) (by norm_num) bx err using 1
  norm_num

/--
id: F3796
from: [I0561, F2885, F3795]
keywords: [attention score, 23 bits, integer projection, shifted address]

Bound the true integer score independently of any candidate row shift.
-/
theorem score (x y : Fin 128 → ℝ) (s : ℤ) (hs : Readback.dot x y = (s:ℝ))
    (hx : DeltaEnergy.sq x ≤ 1666^2) (hy : DeltaEnergy.sq y ≤ 1666^2) :
    |s| ≤ 2775556 := by
  have u := HeadBudget.score x y 1666 1666 (by norm_num) (by norm_num) hx hy
  rw [hs] at u
  norm_num at u
  exact_mod_cast u

def mass (e : ℤ → ℤ) (s : J → ℤ) (t : ℤ) := ∑ j, e (t-s j)

/--
id: F3797
from: [I0561, F2957, F3796, E03953]
keywords: [first passing shift, sentinel, common mass, nonempty visible row]

Every bounded nonempty score row admits a passing pair of adjacent totals
in the search window. A supplied maximum is used only for existence.
-/
theorem existsShift (e : ℤ → ℤ) (s : J → ℤ) (A : ℤ) (i : J) (ha : 0 ≤ A)
    (nonneg : ∀ g, 0 ≤ e g) (sentinel : A < e (-1))
    (tail : ∀ g, 32767 ≤ g → e g = 0)
    (peak : ∀ j, s j ≤ s i) (small : ∀ j, |s j| ≤ 2775556) :
    ∃ t, (mass e s t ≤ A ∧ A < mass e s (t-1)) ∧
      ∀ j, 0 ≤ t-s j ∧ t-s j ≤ 5583880 := by
  classical
  have ex : ∃ k : ℕ, mass e s (s i+k) ≤ A := by
    refine ⟨32768, ?_⟩
    have z : mass e s (s i+↑(32768:ℕ)) = 0 := by
      apply sum_eq_zero
      intro j _
      apply tail
      have := peak j
      omega
    exact z.le.trans ha
  have le : Nat.find ex ≤ 32768 := by
    apply Nat.find_min'
    unfold mass
    have z (j : J) : e (s i+↑(32768:ℕ)-s j)=0 := tail _ (by have := peak j; omega)
    simp only [z,sum_const_zero]
    exact ha
  refine ⟨s i+↑(Nat.find ex),⟨Nat.find_spec ex,?_⟩,?_⟩
  · by_cases h : Nat.find ex=0
    · rw [h,Nat.cast_zero,add_zero]
      have l : e (s i-1-s i) ≤ mass e s (s i-1) :=
        single_le_sum (f:=fun j => e (s i-1-s j)) (fun j _ => nonneg _) (mem_univ i)
      rw [show s i-1-s i = -1 by ring] at l
      exact sentinel.trans_le l
    · have n := Nat.find_min ex (show Nat.find ex-1 < Nat.find ex by omega)
      rw [Nat.cast_sub (by omega : 1 ≤ Nat.find ex),Nat.cast_one,← add_sub_assoc] at n
      exact lt_of_not_ge n
  · intro j
    have a := abs_le.mp (small i)
    have b := abs_le.mp (small j)
    have := peak j
    omega

/--
id: F3798
from: [I0561, F2309, F2310, F3797]
keywords: [zero tail, common mass, adjacent exponential labels, exact displacement]

A nonzero displacement need only be listed outside the 17-bit table.
The predecessor and therefore also the current label vanish there.
-/
theorem encode (e : ℤ → ℤ) (g : ℤ) (hg : 0 ≤ g ∧ g ≤ 5583880)
    (tail : ∀ t, 32767 ≤ t → e t = 0) :
    ∃ x d : ℤ, 0 ≤ x ∧ x < 131072 ∧ 0 ≤ d ∧ d ≤ 5583880 ∧
      g=x+d ∧ (d ≠ 0 ↔ 131072 ≤ g) ∧ (d ≠ 0 → e (x-1)=0) := by
  let n := g.toNat
  let k := DirectGaps.displacement 32768 98304 n
  have ⟨a,b,c,h,_⟩ := DirectGaps.encode (T:=32768) (D:=n) (L:=98304) (by decide) le_rfl
  change k ≤ n at a
  change n-k < _ at b
  change (k ≠ 0 ↔ _) at c
  have q : (n:ℤ)=g := Int.toNat_of_nonneg hg.1
  refine ⟨g-↑k,↑k,by omega,by omega,by omega,by omega,by omega,by omega,?_⟩
  intro big
  have t : 32768 ≤ n-k := h (by change k ≠ 0; omega)
  apply tail
  omega

omit [Fintype J] in
/--
id: F3799
from: [I0561, F0058, F2313, F3796, F3798]
keywords: [field reference, common shift, live attention, integer recovery]

A common field reference at the reduced addresses lifts to a single
integer at all visible sites, with no proof of the maximizing index.
-/
theorem common (s x d : J → ℤ) (i : J) (v : ZMod P)
    (hs : ∀ j, |s j| ≤ 2775556) (hx : ∀ j, 0 ≤ x j ∧ x j < 131072)
    (hd : ∀ j, 0 ≤ d j ∧ d j ≤ 5583880)
    (eq : ∀ j, ((s j+x j+d j : ℤ) : ZMod P) = v) :
    ∃ t : ℤ, ∀ j, t-s j=x j+d j := by
  have b (j : J) : |s j+x j+d j| ≤ 2^24 := by
    have a := abs_le.mp (hs j)
    have c := hx j
    have z := hd j
    rw [abs_le]
    omega
  refine ⟨s i+x i+d i,fun j => ?_⟩
  have z := Parity.no_wrap (b i) (b j) (p:=P) (by decide) ((eq i).trans (eq j).symm)
  omega

/--
id: F3800
from: [I0561, F2311, F2957, F3396, F3799]
keywords: [predecessor, displacement, common mass, exact shift, pair lookup]

A zero predecessor on the support is enough to restore both labels and
the true first passing shift. The table extends to negative inputs.
-/
theorem same (e : ℤ → ℤ) (s x d : J → ℤ) (A t r : ℤ)
    (mono : Antitone e) (nonneg : ∀ g, 0 ≤ e g)
    (eq : ∀ j, t-s j=x j+d j) (hd : ∀ j, 0 ≤ d j)
    (zero : ∀ j, d j ≠ 0 → e (x j-1)=0)
    (pass : ∑ j, e (x j) ≤ A) (fail : A < ∑ j, e (x j-1))
    (trueShift : mass e s r ≤ A ∧ A < mass e s (r-1)) :
    t=r ∧ (∀ j, e (x j)=e (r-s j)) ∧ ∀ j, e (x j-1)=e (r-1-s j) := by
  have copy (j : J) (k : ℤ) (hk : 0 ≤ k ∧ k ≤ 1) :
      e (x j-k)=e (t-k-s j) := by
    have q := eq j
    have h := hd j
    by_cases z : d j = 0
    · rw [show x j-k=t-k-s j by omega]
    have c := zero j z
    have a := mono (show x j-1 ≤ x j-k by omega)
    have b := mono (show x j-1 ≤ t-k-s j by omega)
    have l := nonneg (x j-k)
    have u := nonneg (t-k-s j)
    omega
  have p (j : J) : e (x j)=e (t-s j) := by simpa only [sub_zero] using copy j 0 (by decide)
  have f (j : J) := copy j 1 (by decide)
  have ant : Antitone (mass e s) :=
    fun _ _ ord => sum_le_sum fun j _ => mono (sub_le_sub ord (le_refl (s j)))
  have good : mass e s t ≤ A := by unfold mass; simpa only [p] using pass
  have bad : A < mass e s (t-1) := by unfold mass; simpa only [f] using fail
  have idn := CommonMass.first _ ant _ _ _ ⟨good,bad⟩ trueShift
  subst r
  exact ⟨rfl,p,f⟩

/--
id: F3801
from: [I0561, F2959, F2963, F3397, E03940]
keywords: [integer envelope, common prefix, value projection, mass precision]

At fixed lifted units all nonnegative masses with 4096 as a multiple
give the same registered O bound, independent of the number of keys.
-/
theorem envelope (w : C → ℤ) (v p : C → J → ℤ) (m : C → ℤ) (M b : ℤ)
    (hb : 0 ≤ b) (scale : b*M=4096)
    (hp : ∀ c j, 0 ≤ p c j) (ht : ∀ c, ∑ j, p c j = M)
    (hv : ∀ c j, |v c j| ≤ m c) :
    |b*∑ c, w c*(∑ j, p c j*v c j)| ≤ 4096*(∑ c, |w c| * m c) := by
  rw [abs_mul,abs_of_nonneg hb]
  exact (mul_le_mul_of_nonneg_left (CommonMass.bound _ _ _ _ _ hp ht hv) hb).trans_eq
    (by rw [← mul_assoc,scale])

end Akita.MassIsolation
