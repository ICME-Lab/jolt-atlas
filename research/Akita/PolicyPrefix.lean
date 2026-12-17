import Akita.TopSet

/-! I0560. Exposed policy prefixes under the same tie rule as TopSet. -/
namespace Akita.PolicyPrefix
open TopSet
variable {I : Type*} [LinearOrder I]

def round (d x : ℤ) := (x+d/2)/d

/--
id: F3776
from: [I0560, F0189]
keywords: [signed division, raw score, upper threshold, vocabulary projection]

The last admissible raw integer for one rounded ceiling, including negative ties.
-/
theorem atMost (x d y : ℤ) (hd : 0 < d) :
    round d x ≤ y ↔ x ≤ (y+1)*d - 1 - d/2 := by
  have h : (x+d/2)/d < y+1 ↔ x+d/2 < (y+1)*d := Int.ediv_lt_iff_lt_mul hd
  unfold round
  omega

/--
id: F3777
from: [I0560, F3776]
keywords: [signed division, raw score, leader interval, vocabulary projection]

Both ends of the exposed leader cell are necessary.
-/
theorem exactCell (x d y : ℤ) (hd : 0 < d) :
    round d x = y ↔ y*d-d/2 ≤ x ∧ x ≤ (y+1)*d-1-d/2 := by
  have lo := atMost x d (y-1) hd
  rw [sub_add_cancel] at lo
  have hi := atMost x d y hd
  omega

/--
id: F3778
from: [I0560, F0189, F1913, F3776]
keywords: [ordered prefix, earlier ID, upper ceiling, outsider, tie breaking]

One comparison gives both the ranking condition and the mass ceiling.
-/
theorem outsider (i w : I) (ne : i ≠ w) (x d y u : ℤ) (hd : 0 < d) :
    x ≤ (min u (y - if i < w then 1 else 0) + 1)*d - 1 - d/2 ↔
    round d x ≤ u ∧ (round d x < y ∨ (y = round d x ∧ w < i)) := by
  rw [← atMost x d _ hd, le_min_iff]
  rcases lt_or_gt_of_ne ne with h | h
  · simp only [if_pos h, not_lt_of_ge h.le, and_false, or_false]
    omega
  · simp only [if_neg (not_lt_of_ge h.le), sub_zero, h, and_true]
    omega

def ordered (s : I → ℤ) (f : ℕ → I) (m : ℕ) : Prop :=
  (∀ a b, a < b → b < m → precedes s (f a) (f b)) ∧
  ∀ i, (∀ j < m, f j ≠ i) → ∀ j < m, precedes s (f j) i

/--
id: F3779
from: [I0560, F1913, F3778]
keywords: [ordered prefix, strict ranking, authenticated threshold, last leader]

Only the last ranked ID has to dominate every outsider. The verifier checks
the internal order on the exposed list, with no row histogram premise.
-/
theorem leaders (a : I → ℤ) (f : ℕ → I) (m : ℕ) (d u : ℤ) (hd : 0 < d)
    (hm : 0 < m) (s : I → ℤ) (bind : ∀ i, s i = round d (a i))
    (inside : ∀ i j, i < j → j < m → precedes s (f i) (f j))
    (cap : ∀ i, (∀ j < m, f j ≠ i) →
       a i ≤ (min u (s (f (m-1)) - if i < f (m-1) then 1 else 0) + 1)*d - 1 - d/2) :
    ordered s f m ∧ ∀ i, (∀ j < m, f j ≠ i) → s i ≤ u := by
  have last (i : I) (hi : ∀ j < m, f j ≠ i) :
      s i ≤ u ∧ precedes s (f (m-1)) i := by
    unfold precedes
    rw [bind i]
    exact (outsider i _ (hi (m-1) (by omega)).symm (a i) d _ u hd).mp (cap i hi)
  refine ⟨⟨inside, ?_⟩, fun i hi => (last i hi).1⟩
  intro i hi j hj
  have e := (last i hi).2
  by_cases h : j=m-1
  · rwa [h]
  have t := inside j (m-1) (by omega) (by omega)
  unfold precedes at t e ⊢
  rcases t with t | ⟨t,r⟩ <;> rcases e with e | ⟨e,q⟩
  · exact Or.inl (by omega)
  · exact Or.inl (by omega)
  · exact Or.inl (by omega)
  · exact Or.inr ⟨t.trans e,lt_trans r q⟩

/--
id: F3780
from: [I0560, F3779]
keywords: [ordered prefix, shared order, top K, first maximum]

An ordered leader list agrees with any longer true list at every exposed rank.
-/
theorem unique (s : I → ℤ) (f g : ℕ → I) (m n : ℕ) (mn : m ≤ n)
    (hf : ordered s f m) (hg : ordered s g n) :
    ∀ j < m, f j = g j := by
  have beat (p : ℕ → I) (l j : ℕ) (hp : ordered s p l) (hj : j < l) (i : I)
      (hi : ∀ k < j, p k ≠ i) (ne : p j ≠ i) : precedes s (p j) i := by
    by_cases h : ∀ k < l, p k ≠ i
    · exact hp.2 i h j hj
    push Not at h
    obtain ⟨k,hk,eq⟩ := h
    have hjk : j < k := by
      rcases lt_trichotomy k j with t|t|t
      · exact False.elim (hi k t eq)
      · exact False.elim (ne (t ▸ eq))
      · exact t
    rw [← eq]
    exact hp.1 j k hjk hk
  have diff (p : ℕ → I) (l j : ℕ) (hp : ordered s p l) (hj : j < l) :
      ∀ k < j, p k ≠ p j := by
    intro k hk he
    have h := hp.1 k j hk hj
    simp [precedes,he] at h
  intro j
  induction j using Nat.strong_induction_on with
  | h j ih =>
    intro hj
    have hj' : j < n := by omega
    by_contra ne
    have a := beat f m j hf hj (g j)
      (fun k hk => by rw [ih k hk (by omega)]; exact diff g n j hg hj' k hk) ne
    have b := beat g n j hg hj' (f j)
      (fun k hk => by rw [← ih k hk (by omega)]; exact diff f m j hf hj k hk) (Ne.symm ne)
    unfold precedes at a b
    rcases a with a|⟨a,c⟩ <;> rcases b with b|⟨b,d⟩
    · omega
    · omega
    · omega
    · exact (lt_asymm c d)

variable {A : Type*} [LinearOrder A]

def pivot (n k : ℕ) (sum : ℕ → A) (cut : A) : Prop :=
  0 < k ∧ k ≤ n ∧ (k = n ∨ cut ≤ sum k) ∧ ∀ j, 0 < j → j < k → sum j < cut

/--
id: F3781
from: [I0560, E03930]
keywords: [nucleus sampling, monotonicity, mass threshold, hard cap]

A larger threshold cannot move the first crossing to the left.
The cap at n applies even if the last sum is below the threshold.
-/
theorem pivot_le (n a b : ℕ) (sum : ℕ → A) (x y : A) (xy : x ≤ y)
    (ha : pivot n a sum x) (hb : pivot n b sum y) : a ≤ b := by
  by_contra! h
  have t := ha.2.2.2 b hb.1 h
  rcases hb.2.2.1 with he | he
  · have := ha.2.1
    omega
  · exact (not_lt_of_ge (xy.trans he)) t

/--
id: F3782
from: [I0560, F3781]
keywords: [monotone reduction, padded top K, binary64, cumulative sum, endpoint certificate]

The retained count lies between the counts for the two endpoint totals.
Only the known cumulative prefix up to the upper count is used.
-/
theorem counts {J : Type*} (n a k b : ℕ) (sum : ℕ → A)
    (low real high : J → A) (cut : (J → A) → A) (mono : Monotone cut)
    (lo : low ≤ real) (hi : real ≤ high)
    (ha : pivot n a sum (cut low)) (hk : pivot n k sum (cut real))
    (hb : pivot n b sum (cut high)) : a ≤ k ∧ k ≤ b :=
  ⟨pivot_le n a k sum _ _ (mono lo) ha hk, pivot_le n k b sum _ _ (mono hi) hk hb⟩

def winner (score : ℕ → A) (k j : ℕ) : Prop :=
  j < k ∧ ∀ i < k, i ≠ j → score i < score j ∨ (score j = score i ∧ j < i)

/--
id: F3783
from: [I0560, F3782]
keywords: [nucleus sampling, deterministic tape, first maximum, decision certificate]

A winning rank within the smallest admissible prefix that beats
the entire largest prefix also wins at the actual count.
-/
theorem decision (score : ℕ → A) (a k b j : ℕ) (bounds : a ≤ k ∧ k ≤ b)
    (inside : j < a) (wins : winner score b j) : winner score k j :=
  ⟨by omega, fun i hi => wins.2 i (by omega)⟩

/--
id: F3784
from: [I0560, F3780, F3782, F3783]
keywords: [nucleus sampling, public output, tie breaking, sampled policy]

A tape score computed on the exposed list need only match the actual score
on the upper prefix. The full decision then returns the same vocabulary ID.
-/
theorem sameToken (s : I → ℤ) (f g : ℕ → I) (m n a k b j w : ℕ)
    (mn : m ≤ n) (hf : ordered s f m) (hg : ordered s g n)
    (localScore fullScore : ℕ → A) (eq : ∀ i < b, localScore i = fullScore i)
    (bm : b ≤ m) (bounds : a ≤ k ∧ k ≤ b) (inside : j < a)
    (wins : winner localScore b j) (full : winner fullScore k w) :
    f j = g w := by
  have jwt := decision localScore a k b j bounds inside wins
  have e : j = w := by
    by_contra ne
    have x := jwt.2 w full.1 (Ne.symm ne)
    have y := full.2 j jwt.1 ne
    rw [eq w (by have := full.1; omega),eq j (by omega)] at x
    rcases x with x | ⟨x,l⟩ <;> rcases y with y | ⟨y,r⟩
    · exact lt_asymm x y
    · exact (ne_of_lt x) y
    · exact (ne_of_lt y) x
    · omega
  exact (unique s f g m n mn hf hg j (by omega)).trans (congrArg g e)

end Akita.PolicyPrefix
