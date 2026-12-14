import Akita.ScoreBounds
import Akita.SlackWeights
import Akita.ChunkedResidues

/-! I0185. Move a share of a positive score gap onto a public
sparse list. A separate affine check keeps every marked key in the
zero tail without a new committed bit or a new range table. -/
namespace Akita.SaturatedGaps
open Finset Suffix RoundTie SlackWeights LateResidues

def shift (g : ℤ) := if g < 2^32 then 0 else if g < 3*2^31 then 32768 else 65536
def code (δ : ℤ) := δ = 0 ∨ δ = 1008 ∨ δ = 32768 ∨ δ = 65536
def small (g : ℤ) := g - 65536*shift g

/--
id: F1120
from: [I0185]
keywords: [33-bit score gap, sparse exceptions, integer encoding]

Every nonnegative 33-bit gap admits two unsigned words after a public shift. The canonical shifted gap is at least 2³¹ on the marked positions.
-/
theorem encode (g : ℤ) (hg : 0 ≤ g ∧ g < 2^33) :
    code (shift g) ∧ 0 ≤ small g ∧ small g < 2^32 ∧
    (shift g ≠ 0 → 2^31 ≤ small g) ∧
    g = 65536 * (small g / 65536 + shift g) + small g % 65536 := by
  unfold code small shift
  split_ifs <;> omega

/--
id: F1121
from: [I0185, F0058]
keywords: [Akita prime, integer lift, 33-bit score gap]

Within the stated score bound a valid two-word relation with an allowed shift implies the integer identity and a nonnegative 33-bit gap.
-/
theorem lift (g u r δ : ℤ) (hg : |g| ≤ 2^54)
    (hu : 0 ≤ u ∧ u < 65536) (hr : 0 ≤ r ∧ r < 65536) (hd : code δ)
    (eq : (g : ZMod P) = ((65536*(u+δ)+r : ℤ) : ZMod P)) :
    g = 65536*(u+δ)+r ∧ 0 ≤ g ∧ g < 2^33 := by
  unfold code at hd
  have h := Parity.no_wrap hg (show |65536*(u+δ)+r| ≤ 2^54 by rw [abs_le]; omega)
    (by decide) eq
  omega

/--
id: F1122
from: [I0185]
keywords: [saturated exponential, virtual lookup, score gap]

For the specified zero suffix, the shifted lookup gives the true exponential provided each marked result is zero.
-/
theorem value (e : ℕ → ℤ) (tail : ∀ j, 63 ≤ j → j < 4096 → e j = 0)
    (m a u r δ : ℤ) (hu : 0 ≤ u ∧ u < 65536) (hr : 0 ≤ r ∧ r < 65536)
    (hd : code δ) (eq : m-a = 65536*(u+δ)+r) (ok : δ ≠ 0 → e (u.toNat/16) = 0) :
    ExactAttention.weight e m a = e (u.toNat / 16) := by
  unfold ExactAttention.weight
  by_cases z : δ = 0
  · congr 1
    omega
  · unfold code at hd
    rw [ok z]
    apply tail <;> omega

/--
id: F1123
from: [I0185, F1120]
keywords: [zero suffix, attention, canonical shift]

The canonical shift of a marked gap always gives a zero entry.
-/
theorem honest (e : ℕ → ℤ) (tail : ∀ j, 63 ≤ j → j < 4096 → e j = 0)
    (g : ℤ) (hg : 0 ≤ g ∧ g < 2^33) (m : shift g ≠ 0) :
    e ((small g / 65536).toNat / 16) = 0 := by
  obtain ⟨_,_,hh,lo,_⟩ := encode g hg
  have := lo m
  apply tail <;> omega

/--
id: F1124
from: [I0185]
keywords: [counterexample, score gap, zero suffix]

The overlap shift can turn a zero into a nonzero lookup result when the marked result is left unchecked.
-/
theorem falseShift :
    let e := fun j : ℕ => if j < 63 then (127:ℤ) else 0
    (63:ℤ)*1048576 = 65536*(0+1008)+0 ∧
    ExactAttention.weight e (63*1048576) 0 ≠ e 0 := by decide

/--
id: F1125
from: [I0185]
keywords: [sparse exceptions, address packing, 32-bit]

A layer, within-layer index and two-bit class encode injectively into one 32-bit word at the stated dimensions.
-/
theorem positions (i j k : ℕ) (hi : i < 28) (hj : j < 8*1024*1024) (hk : k < 4) :
    let v := 4*(i*(8*1024*1024)+j)+k
    v < 2^32 ∧ v / 4 / (8*1024*1024) = i ∧ v / 4 % (8*1024*1024) = j ∧ v%4 = k := by
  dsimp
  omega

variable {F I : Type*} [Field F]

/--
id: F1126
from: [I0185]
keywords: [numerator update, fraction tree, sparse coefficients]

Changes in either child numerator add only two cross terms to the numerator of a fraction join.
-/
theorem curvature (n d v t p q ρ : F) :
    (n+p)*t + d*((v+q)+ρ*t) = n*t+d*(v+ρ*t) + p*t + d*q := by ring

/--
id: F1127
from: [I0185]
keywords: [affine fold, sparse coefficients, multilinear evaluation]

An additive correction at either endpoint can be folded separately and added after the ordinary interpolation.
-/
theorem foldMark (a b x y t : F) :
    a+x+t*((b+y)-(a+x)) = a+t*(b-a)+(1-t)*x+t*y := by ring

def bump (w : I → F) (m : I → Bool) (b : F) (i : I) := w i + if m i then b else 0

/--
id: F1128
from: [I0185]
keywords: [weighted lookup, marked positions, linearity]

Adding the same challenge at marked positions contributes exactly the challenge times the marked sum.
-/
theorem evaluate (s : Finset I) (w : I → F) (m : I → Bool) (b : F) (e : I → F) :
    (∑ i ∈ s, bump w m b i * e i) =
      (∑ i ∈ s, w i * e i) + b * ∑ i ∈ s with m i, e i := by
  rw [sum_filter,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  cases hm : m i <;> simp [bump,hm,add_mul]

/--
id: F1129
from: [I0185, F0666]
keywords: [nonnegative sum, characteristic, zero test]

One positive marked value makes the field sum nonzero when all values and their total are bounded as stated.
-/
theorem positive {p : ℕ} [CharP F p] (s : Finset I) (v : I → ℕ)
    (size : s.card*127 < p) (cap : ∀ i ∈ s, v i ≤ 127)
    (hit : ∃ i ∈ s, 0 < v i) : ∑ i ∈ s, (v i : F) ≠ 0 := by
  rw [← Nat.cast_sum]
  apply Poles.missing (p := p)
  refine ⟨sum_pos' (fun _ _ => Nat.zero_le _) hit, lt_of_le_of_lt ?_ size⟩
  simpa using (sum_le_sum (s:=s) (f:=v) (g:=fun _ => (127:ℕ)) cap)

/--
id: F1130
from: [I0185]
keywords: [challenge order, affine error, counterexample]

Choosing the target after the challenge always makes the affine test pass even if its slope is nonzero.
-/
theorem noLateTarget (a c : F) (h : c ≠ 0) :
    (∀ b : F, ∃ v, v = a + b*c) ∧ a + 0*c ≠ a + 1*c := by simp [h]

variable [Fintype F] [DecidableEq F]

/--
id: F1131
from: [I0185]
keywords: [affine error, finite field, soundness]

A fixed nonzero affine error accepts at most one challenge.
-/
theorem atMostOne (a c : F) (ne : a ≠ 0 ∨ c ≠ 0) :
    bound (Q F) 1 (univ.filter fun b => a+b*c = 0) := by
  have few : (univ.filter fun b => a+b*c = 0).card ≤ 1 := by
    refine card_le_one.mpr fun x hx y hy => ?_
    have u := (mem_filter.mp hx).2
    have v := (mem_filter.mp hy).2
    by_cases z : c = 0
    · simp only [z,mul_zero,add_zero] at u
      exact False.elim (ne.elim (fun e => e u) (fun e => e z))
    exact mul_right_cancel₀ z (add_left_cancel (u.trans v.symm))
  exact Nat.mul_le_mul_right _ few

omit [Fintype F] in
/--
id: F1132
from: [I0185, F1128]
keywords: [weighted bins, fiber, marked positions]

The shift changes a weighted bin by its marked multiplicity times the new challenge.
-/
theorem binsBump (s : Finset I) (u w : I → F) (m : I → Bool) (b a : F) :
    bins s u (bump w m b) a = bins s u w a + b * (((fiber s u a).filter fun j => m j).card : F) := by
  simpa [bins] using evaluate (fiber s u a) w m b (fun _ => 1)

def mistake (s t : Finset I) (u w : I → F) (m : I → Bool) (d : Finset F) (e : F → F) (goal : F) :=
  (∃ i ∈ t, u i ≠ 0) ∨ (∃ i ∈ s, u i ∉ d) ∨
    (∑ i ∈ s, w i * e (u i)) ≠ goal ∨ (∑ i ∈ s with m i, e (u i)) ≠ 0

/--
id: F1133
from: [I0185, F0534, F1026, F1029, F1053, F1128, F1131, F1132]
keywords: [weighted lookup, sparse exceptions, conditional soundness]

If every live key is valid or some invalid fiber has a nonzero weight, an error in the marked lookup costs at most one extra field root even when the table depends on the mark challenge.
-/
theorem conditional {p : ℕ} [CharP F p] (s t : Finset I) (u w : I → F)
    (m : I → Bool) (d : Finset F) (e : F → F) (goal : F) (c : F → F → F)
    (small : t.card < p) (zero : 0 ∈ d)
    (live : (∀ i ∈ s, u i ∈ d) ∨ (∃ i ∈ s, u i ∉ d ∧ bins s u w (u i) ≠ 0))
    (accept : Finset (F × F × F))
    (off : ∀ y ∈ accept, y.2.1 ∉ world s t u d)
    (ok : ∀ y ∈ accept, test s t u (bump w m y.1) d (c y.1) y.2.1 y.2.2)
    (fixed : ∀ y ∈ accept, (∑ a ∈ d, c y.1 a * e a) = goal)
    (bad : mistake s t u w m d e goal) :
    bound (Q F) (1 + (world s t u d).card) accept := by
  have rest (b : F) (good : (∀ i ∈ s, u i ∈ d) ∨
        (∃ i ∈ s, u i ∉ d ∧ bins s u (bump w m b) (u i) ≠ 0))
      (mist : ∀ y ∈ sectionAt accept b, wrong s t u (bump w m b) d (c b) e) :
      bound (Q F) (world s t u d).card (sectionAt accept b) :=
    SlackWeights.late s t u _ d _ e small zero good _
      (fun y hy => off (b,y) (mem_filter.mp hy).2)
      (fun y hy => ok (b,y) (mem_filter.mp hy).2) mist
  rcases live with all | ⟨i,hi,missing,nz⟩
  · by_cases pad : ∃ i ∈ t, u i ≠ 0
    · apply ComparisonRisk.liftLast
      intro b
      exact ComparisonRisk.grow _ (rest b (.inl all) (fun _ _ => .inl pad)) (Nat.le_add_left _ _)
    let a := (∑ i ∈ s, w i * e (u i)) - goal
    let b := ∑ i ∈ s with m i, e (u i)
    have ne : a ≠ 0 ∨ b ≠ 0 := by
      rcases bad with err | ⟨j,hj,miss⟩ | h | h
      · exact (pad err).elim
      · exact (miss (all j hj)).elim
      · exact .inl (sub_ne_zero.mpr h)
      · exact .inr h
    refine Suffix.join _ _ _ _ _ (atMostOne a b ne) (fun x hx => rest x (.inl all) ?_)
    intro y hy
    refine .inr (.inr ?_)
    rw [show (∑ i ∈ s, bump w m x i * e (u i)) = _ from
      evaluate s w m x (fun i => e (u i)),fixed (x,y) (mem_filter.mp hy).2]
    intro eq
    apply hx
    refine mem_filter.mpr ⟨mem_univ _,?_⟩
    change a+x*b = 0
    dsimp [a,b]
    linear_combination eq
  · let k := (((fiber s u (u i)).filter fun j => m j).card : F)
    refine Suffix.join _ _ _ _ _ (atMostOne (bins s u w (u i)) k (.inl nz)) ?_
    intro b hb
    refine rest b (.inr ⟨i,hi,missing,?_⟩) (fun _ _ => .inr (.inl ⟨i,hi,missing⟩))
    rw [binsBump]
    exact fun eq => hb (mem_filter.mpr ⟨mem_univ _,eq⟩)

/--
id: F1134
from: [I0185, F0534, F1026, F1027, F1029, F1048, F1133]
keywords: [weighted lookup, sparse exceptions, adaptive table, soundness]

Under the degree and size bounds on the slack weights, the marked test allows a table chosen after both the read point and the mark challenge. The bad event assumes the same target for each read point.
-/
theorem adaptive {p n : ℕ} [CharP F p] (two : (2:F) ≠ 0)
    (s t : Finset I) (u : I → F) (m : I → Bool)
    (r : I → Read (Fin n)) (f : I → MvPolynomial (Fin n) F) (M : ℕ)
    (size : ∀ i ∈ s, (r i).width ≤ M) (small : s.card*2^M < p)
    (deg : ∀ i ∈ s, (f i).totalDegree ≤ 7) (padSmall : t.card < p)
    (d : Finset F) (zero : 0 ∈ d) (e : F → F)
    (goal : (Fin n → F) → F) (c : (Fin n → F) → F → F → F)
    (accept : Finset ((Fin n → F) × F × F × F))
    (off : ∀ y ∈ accept, y.2.2.1 ∉ world s t u d)
    (ok : ∀ y ∈ accept, test s t u (bump (reads r f y.1) m y.2.1) d
      (c y.1 y.2.1) y.2.2.1 y.2.2.2)
    (fixed : ∀ y ∈ accept, (∑ a ∈ d, c y.1 y.2.1 a * e a) = goal y.1)
    (bad : ∀ y ∈ accept, mistake s t u (reads r f y.1) m d e (goal y.1)) :
    bound (Q F) (M+8 + (1 + (world s t u d).card)) accept := by
  have later (x : Fin n → F) (live : (∀ i ∈ s, u i ∈ d) ∨
      (∃ i ∈ s, u i ∉ d ∧ bins s u (reads r f x) (u i) ≠ 0)) :
      bound (Q F) (1 + (world s t u d).card) (sectionAt accept x) := by
    by_cases hit : (sectionAt accept x).Nonempty
    · obtain ⟨z,hz⟩ := hit
      exact conditional s t u _ m d e (goal x) (c x) padSmall zero live _
        (fun y hy => off (x,y) (mem_filter.mp hy).2)
        (fun y hy => ok (x,y) (mem_filter.mp hy).2)
        (fun y hy => fixed (x,y) (mem_filter.mp hy).2)
        (bad (x,z) (mem_filter.mp hz).2)
    exact ComparisonRisk.none _ _ _ (fun y hy => hit ⟨y,hy⟩)
  by_cases all : ∀ i ∈ s, u i ∈ d
  · exact ComparisonRisk.liftLast _ _ _ fun x =>
      ComparisonRisk.grow _ (later x (.inl all)) (Nat.le_add_left _ _)
  push Not at all
  obtain ⟨i,hi,miss⟩ := all
  let k := fiber s u (u i)
  have sub : k ⊆ s := filter_subset _ _
  have hs : k.Nonempty := ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩
  have v := vanish two k hs r f M (fun j hj => size j (sub hj))
    (lt_of_le_of_lt (Nat.mul_le_mul_right _ (card_le_card sub)) small)
    (fun j hj => deg j (sub hj))
  refine Suffix.join _ _ _ _ _ v (fun x hx => later x (.inr ⟨i,hi,miss,?_⟩))
  exact fun hz => hx (mem_filter.mpr ⟨mem_univ _,hz⟩)

/--
id: F1135
from: [I0185, F0534, F0955, F1026, F1027, F1029, F1128, F1131]
keywords: [weighted lookup, multiplicities, sparse exceptions, soundness]

In the version retaining counts, an error in a marked sum or in support costs at most one additional root before the pole and count challenges.
-/
theorem counted {p : ℕ} [CharP F p] (s : Finset I) (u w : I → F) (m : I → Bool)
    (small : s.card < p) (d : Finset F) (e : F → F) (goal : F) (c n : F → F → F)
    (accept : Finset (F × F × F))
    (off : ∀ y ∈ accept, y.2.1 ∉ poles s u d)
    (ok : ∀ y ∈ accept, (∑ i ∈ s, (bump w m y.1 i + y.2.2) / (y.2.1 - u i)) =
      ∑ a ∈ d, (c y.1 a + y.2.2*n y.1 a) / (y.2.1 - a))
    (fixed : ∀ y ∈ accept, (∑ a ∈ d, c y.1 a * e a) = goal)
    (bad : mistake s ∅ u w m d e goal) :
    bound (Q F) (1 + (poles s u d).card) accept := by
  let a := (∑ i ∈ s, w i * e (u i)) - goal
  let b := ∑ i ∈ s with m i, e (u i)
  have rest (x : F) (err : (∃ i ∈ s, u i ∉ d) ∨
      (∑ i ∈ s, bump w m x i * e (u i)) ≠ ∑ a ∈ d, c x a * e a) :
      bound (Q F) (poles s u d).card (sectionAt accept x) :=
    LateResidues.risk s u _ small d _ (n x) e err _
      (fun y hy => off (x,y) (mem_filter.mp hy).2)
      (fun y hy => ok (x,y) (mem_filter.mp hy).2)
  by_cases invalid : ∃ i ∈ s, u i ∉ d
  · exact ComparisonRisk.liftLast _ _ _ fun x =>
      ComparisonRisk.grow _ (rest x (.inl invalid)) (Nat.le_add_left _ _)
  have ne : a ≠ 0 ∨ b ≠ 0 := by
    rcases bad with ⟨i,hi,_⟩ | err | h | h
    · simp at hi
    · exact (invalid err).elim
    · exact .inl (sub_ne_zero.mpr h)
    · exact .inr h
  refine Suffix.join _ _ _ _ _ (atMostOne a b ne) ?_
  intro x hx
  by_cases hit : (sectionAt accept x).Nonempty
  · obtain ⟨z,hz⟩ := hit
    apply rest
    refine .inr ?_
    rw [show (∑ i ∈ s, bump w m x i * e (u i)) = _ from
      evaluate s w m x (fun i => e (u i)),fixed (x,z) (mem_filter.mp hz).2]
    intro eq
    refine hx (mem_filter.mpr ⟨mem_univ _,?_⟩)
    change a+x*b = 0
    dsimp [a,b]
    linear_combination eq
  exact ComparisonRisk.none _ _ _ (fun y hy => hit ⟨y,hy⟩)

/--
id: F1136
from: [I0185]
keywords: [conditional soundness, marked sum, Qwen3-0.6B]

These numerical bounds cover the total marked sum, the arithmetic error numerator and a four-byte record per eligible position in the two candidate layers.
-/
theorem caps :
    234881024 * 127 < (18446744073709551557:ℕ) ∧
    20 + 8 + (1 + (234881024 + 65536)) = (234946589:ℕ) ∧
    234946589 < (254803968:ℕ) ∧
    4 * (2 * 16 * (1024 * 1024 / 2 - 512)) + 256 < (2^26:ℕ) := by decide

end Akita.SaturatedGaps
