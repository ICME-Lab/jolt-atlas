import Akita.FeedbackGram

/-! I0441. A finite test of a paired margin and the stopping argument
for an ordered family of total input budgets. -/
namespace Akita.PairedBudget
noncomputable section

abbrev Score := ℕ → ℕ → ℝ

def up (f : Score) : Prop := ∀ i j, f i (j+1) ≤ f (i+1) j
def reject (cut : ℕ → ℕ) : Score := fun i j => if cut (i+j) ≤ i then 1 else 0

def draw (p q : ℝ) (f : Score) : Score := fun i j =>
  p*f (i+1) j + q*f i (j+1) + (1-p-q)*f i j

def play (p q : ℝ) : ℕ → Score → Score
  | 0, f => f
  | n+1, f => play p q n (draw p q f)

/--
id: F3002
from: [I0441, E03092, E03093]
keywords: [paired outcomes, discordance, rejection threshold, monotonicity]

At fixed discordance a threshold on wins is monotone for every lookup table.
-/
theorem cutUp (cut : ℕ → ℕ) : up (reject cut) := by
  intro i j
  unfold reject
  rw [show i+1+j=i+(j+1) by omega]
  split_ifs <;> norm_num
  omega

/--
id: F3003
from: [I0441, E03093]
keywords: [paired outcomes, discordance, stochastic ordering, noninferiority]

At a fixed disagreement probability, move win mass from the losses
in every draw. The same monotonicity holds after independent draws.
-/
theorem order (p q r s : ℝ) (hp : 0≤p) (hq : 0≤q) (hd : p+q≤1)
    (hr : p≤r) (hs : 0≤s) (same : p+q=r+s)
    (n : ℕ) (f g : Score) (fg : ∀ i j, f i j ≤ g i j) (hg : up g) (i j : ℕ) :
    play p q n f i j ≤ play r s n g i j := by
  induction n generalizing f g with
  | zero => exact fg i j
  | succ n ih =>
    rw [play,play]
    apply ih
    · intro a b
      have h : draw p q f a b ≤ draw p q g a b :=
        add_le_add (add_le_add (mul_le_mul_of_nonneg_left (fg _ _) hp)
          (mul_le_mul_of_nonneg_left (fg _ _) hq))
          (mul_le_mul_of_nonneg_left (fg _ _) (by linarith))
      refine le_trans h ?_
      have id : draw r s g a b - draw p q g a b =
          (r-p)*(g (a+1) b - g a (b+1)) := by
        unfold draw
        rw [show s=p+q-r by linarith]
        ring
      exact sub_nonneg.mp (id.symm ▸ mul_nonneg (sub_nonneg.mpr hr) (sub_nonneg.mpr (hg a b)))
    · intro a b
      exact add_le_add (add_le_add (mul_le_mul_of_nonneg_left (hg (a+1) b) (by linarith))
        (mul_le_mul_of_nonneg_left (hg a (b+1)) hs))
        (mul_le_mul_of_nonneg_left (hg a b) (by linarith))

/--
id: F3004
from: [I0441, E03093]
keywords: [binary outcomes, exchangeability, conditional enumeration]

The position of an independent trial of another type is immaterial.
-/
theorem swap (p q r s : ℝ) (n : ℕ) (f : Score) :
    play p q n (draw r s f) = draw r s (play p q n f) := by
  induction n generalizing f with
  | zero => rfl
  | succ n ih =>
    have h : draw p q (draw r s f) = draw r s (draw p q f) := by
      funext i j
      unfold draw
      ring
    simp only [play, h, ih]

/--
id: F3005
from: [I0441, E03093]
keywords: [convex mixture, linearity, test probability]

The rejection probability is linear in the terminal score.
-/
theorem linear (p q t : ℝ) (n : ℕ) (f g : Score) :
    play p q n (fun i j => (1-t)*f i j+t*g i j) =
      fun i j => (1-t)*play p q n f i j+t*play p q n g i j := by
  induction n generalizing f g with
  | zero => rfl
  | succ n ih =>
    have h : draw p q (fun i j => (1-t)*f i j+t*g i j) =
        fun i j => (1-t)*draw p q f i j+t*draw p q g i j := by
      funext i j
      unfold draw
      ring
    simp only [play, h, ih]

/--
id: F3006
from: [I0441, F3004, F3005, E03093]
keywords: [unconditional exact test, Bernstein coefficients, nuisance parameter, mixture]

Bounding every fixed count of second-type draws suffices for the
entire continuous mixture, including both endpoints.
-/
theorem bound (a b r s t α : ℝ) (ht : 0≤t) (hu : t≤1)
    (n : ℕ) (f : Score) (m : ∀ i j : ℕ, i+j=n → play a b i (play r s j f) 0 0 ≤ α) :
    play ((1-t)*a+t*r) ((1-t)*b+t*s) n f 0 0 ≤ α := by
  induction n generalizing f with
  | zero => exact m 0 0 rfl
  | succ n ih =>
    have h : draw ((1-t)*a+t*r) ((1-t)*b+t*s) f =
        fun i j => (1-t)*draw a b f i j+t*draw r s f i j := by
      funext i j
      unfold draw
      ring
    rw [play, h, linear]
    have x := ih (draw a b f) (by
      intro i j e
      rw [swap]
      exact m (i+1) j (by omega))
    have y := ih (draw r s f) (by
      intro i j e
      exact m i (j+1) (by omega))
    exact (add_le_add (mul_le_mul_of_nonneg_left x (sub_nonneg.mpr hu))
      (mul_le_mul_of_nonneg_left y ht)).trans_eq (by ring)

/--
id: F3007
from: [I0441, F3002, F3003, F3006, E03093]
keywords: [risk difference, noninferiority, paired binomial, size control, fixed margin]

For independent identically distributed outcomes the finite coefficient
checks imply a uniform bound under the entire one-sided composite null.
-/
theorem margin (p q δ α : ℝ) (hp : 0≤p) (hq : 0≤q) (hd : p+q≤1)
    (lo : 0≤δ) (hi : δ<1) (null : p-q≤ -δ) (n : ℕ) (cut : ℕ → ℕ)
    (tests : ∀ i j : ℕ, i+j=n →
      play 0 δ i (play ((1-δ)/2) ((1+δ)/2) j (reject cut)) 0 0 ≤ α) :
    play p q n (reject cut) 0 0 ≤ α := by
  let t := (p+q-δ)/(1-δ)
  have h : 0 < 1-δ := by linarith
  have h0 : 0≤t := div_nonneg (by linarith) h.le
  have h1 : t≤1 := (div_le_one h).mpr (by linarith)
  have m : t*(1-δ) = p+q-δ := div_mul_cancel₀ _ h.ne'
  have a : p≤(1-t)*0+t*((1-δ)/2) := by linarith
  have b : 0≤(1-t)*δ+t*((1+δ)/2) := by
    exact add_nonneg (mul_nonneg (sub_nonneg.mpr h1) lo) (mul_nonneg h0 (by linarith))
  have e : p+q = ((1-t)*0+t*((1-δ)/2)) + ((1-t)*δ+t*((1+δ)/2)) := by linarith
  exact (order _ _ _ _ hp hq hd a b e n _ _ (fun _ _ => le_rfl) (cutUp cut) 0 0).trans
    (bound _ _ _ _ _ _ h0 h1 n _ tests)

/--
id: F3008
from: [I0441, E03090]
keywords: [ordered multiple testing, fixed sequence, first true null, familywise error]

Any false certification in a prefix of rejections includes rejection of
the first true null. The order is fixed before looking at the outcomes.
-/
theorem first (bad pass : ℕ → Prop) (k : ℕ) (atK : bad k)
    (least : ∀ i, bad i → k ≤ i)
    (err : ∃ i, bad i ∧ ∀ j, j ≤ i → pass j) : bad k ∧ pass k := by
  obtain ⟨i,h,g⟩ := err
  exact ⟨atK, g k (least i h)⟩

end
end Akita.PairedBudget
