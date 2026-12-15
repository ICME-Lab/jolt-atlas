import Akita.ExtremalMark
import Akita.Carrier

/-! I0321. One extremal residual tag with known global multiplicity
can authenticate interval types and attain the maximum. -/
namespace Akita.AnchoredTags
open Finset
variable {F I : Type*} [Field F] {p : ℕ} {M B : ℤ}

def Separated (κ : F) (M B : ℤ) : Prop :=
  ∀ a b : ℤ, |a| ≤ 2*M → |b| ≤ B → κ*(a:F) + (b:F) = 0 → a=0 ∧ b=0

private theorem small [CharP F p] {a : ℤ} (ha : |a| < p) (z : (a:F) = 0) : a=0 := by
  have h := (CharP.intCast_eq_zero_iff F p a).mp z
  apply Int.eq_zero_of_dvd_of_natAbs_lt_natAbs h
  rw [Int.natAbs_natCast]
  rw [Int.abs_eq_natAbs] at ha
  exact_mod_cast ha

/--
id: F2277
from: [I0321, F0049, E02524, E02525]
keywords: [quadratic extension, deterministic tag, typed lookup, base field]

An independent coordinate separates tag differences and bounded
integer differences, even for arbitrary field row references.
-/
theorem extra [CharP F p] (κ : F)
    (ind : ∀ a b : ℤ, κ*(a:F) + (b:F) = 0 → (a:F)=0 ∧ (b:F)=0)
    (hm : 2*M < (p:ℤ)) (hb : B < (p:ℤ)) : Separated κ M B := by
  intro a b ha h e
  exact ⟨small (ha.trans_lt hm) (ind a b e).1,small (h.trans_lt hb) (ind a b e).2⟩

/--
id: F2278
from: [I0321, F0049, E02525, E02526]
keywords: [base field, interval spacing, integer lift, tagged residual]

A sufficiently spaced ordinary integer realizes the same
separation with no extension-coordinate requirement.
-/
theorem spaced (F : Type*) [Field F] [CharP F p] (K : ℤ)
    (hb : 0 ≤ B) (gap : B < K) (room : K*(2*M)+B < (p:ℤ)) :
    Separated (K:F) M B := by
  intro a b ha h e
  have pos := hb.trans_lt gap
  have bd : |K*a+b| < p := by
    apply lt_of_le_of_lt (abs_add_le _ _)
    rw [abs_mul,abs_of_pos pos]
    exact (add_le_add (mul_le_mul_of_nonneg_left ha pos.le) h).trans_lt room
  have u : K*a+b=0 := small bd (F:=F) (by push_cast; exact e)
  have v : a = 0 := by
    by_contra nz
    have z := mul_le_mul_of_nonneg_left (Int.one_le_abs nz) pos.le
    rw [mul_one,← abs_of_pos pos] at z
    rw [← abs_mul,show K*a = -b by omega,abs_neg,abs_of_pos pos] at z
    omega
  subst a
  exact ⟨rfl,by simpa using u⟩

/--
id: F2279
from: [I0321, F2278, F0049, E02526]
keywords: [integer spacing, Q10, prime64, score spread, residual tag]

Even the loose 54-bit Q10 spread and one extra 31-bit window
allow 255 ordinary tags plus the marker.
-/
theorem room (F : Type*) [Field F] [CharP F 18446744073709551557] :
    Separated (((2:ℤ)^55 : ℤ):F) 255 (2^54+2^31) :=
  spaced F _ (by decide) (by decide) (by decide)

/--
id: F2280
from: [I0321, E02525, E02526]
keywords: [common translation, anchored tag, shared row reference, score differences]

A fixed row reference and matching scalar keys force a common
translation of the tags and equality of reconstructed integer sums.
-/
theorem paired {κ : F} (sep : Separated κ M B)
    {s t a b u v x y : ℤ} (ha : 0 ≤ a ∧ a ≤ M) (hb : 0 ≤ b ∧ b ≤ M)
    (hu : 0 ≤ u ∧ u ≤ M) (hv : 0 ≤ v ∧ v ≤ M) (spread : |(s+x)-(t+y)| ≤ B)
    (eq : ((s+x:ℤ):F) + κ*((u-a:ℤ):F) = ((t+y:ℤ):F) + κ*((v-b:ℤ):F)) :
    u-a=v-b ∧ s+x=t+y := by
  have z := sep ((u-a)-(v-b)) ((s+x)-(t+y)) (by rw [abs_le]; omega) spread (by
    push_cast at eq ⊢
    linear_combination eq)
  exact ⟨sub_eq_zero.mp z.1,sub_eq_zero.mp z.2⟩

/--
id: F2281
from: [I0321, E02526]
keywords: [extremal tag, multiplicity, finite counts, marker]

A matching output marker cannot be created at an unmarked input.
A global lower bound on their number then prevents any losses.
-/
theorem counts (cells : Finset I) (a u : I → ℤ) (w : I → I)
    (top : ∀ i ∈ cells, a i ≤ M ∧ u i ≤ M) (mem : ∀ i ∈ cells, w i ∈ cells)
    (mark : ∀ i ∈ cells, a (w i) = M)
    (same : ∀ i ∈ cells, u i-a i = u (w i)-a (w i))
    (many : #{i ∈ cells | a i=M} ≤ #{i ∈ cells | u i=M}) :
    ∀ i ∈ cells, u i = a i := by
  have down (i) (hi : i ∈ cells) : u i ≤ a i := by
    have := (top (w i) (mem i hi)).2
    have m := mark i hi
    have e := same i hi
    omega
  have sub : {i ∈ cells | u i=M} ⊆ {i ∈ cells | a i=M} := by
    intro i hi
    obtain ⟨ih,e⟩ := mem_filter.mp hi
    exact mem_filter.mpr ⟨ih,le_antisymm (top i ih).1 (e ▸ down i ih)⟩
  have all := eq_of_subset_of_card_le sub many
  intro i hi
  have ww : w i ∈ {i ∈ cells | u i=M} := by
    rw [all]
    exact mem_filter.mpr ⟨mem i hi,mark i hi⟩
  have z := (mem_filter.mp ww).2
  have m := mark i hi
  have e := same i hi
  omega

/--
id: F2282
from: [I0321, F2280, F2281, E02525, E02526]
keywords: [marked maximum, arbitrary row candidate, typed intervals, virtual residual, singleton]

The field equation uses a start and tag from the code and a
residual and tag from the histogram. A marked equal-score witness
exists for each row. Every residual belongs to the requested type.
-/
theorem recover {κ : F} (sep : Separated κ M B)
    (cells : Finset I) (score start tag rem hit : I → ℤ) (m : I → F) (w : I → I)
    (tt : ∀ i ∈ cells, 0 ≤ tag i ∧ tag i ≤ M)
    (th : ∀ i ∈ cells, 0 ≤ hit i ∧ hit i ≤ M)
    (mem : ∀ i ∈ cells, w i ∈ cells) (row : ∀ i ∈ cells, m i=m (w i))
    (marked : ∀ i ∈ cells, tag (w i)=M)
    (origin : ∀ i ∈ cells, tag i=M → start i=0)
    (zero : ∀ i ∈ cells, hit i=M → rem i=0)
    (many : #{i ∈ cells | tag i=M} ≤ #{i ∈ cells | hit i=M})
    (spread : ∀ i ∈ cells, |score i-score (w i)| + |start i+rem i| +
      |start (w i)+rem (w i)| ≤ B)
    (valid : ∀ i ∈ cells, hit i=tag i → 0 ≤ start i+rem i)
    (eq : ∀ i ∈ cells, m i - score i - start i + κ * tag i = (rem i:F) + κ * hit i) :
    ∀ i ∈ cells, hit i=tag i ∧ m i=(score (w i):F) ∧
      score (w i)-score i=start i+rem i ∧ score i ≤ score (w i) := by
  have e (i) (hi : i ∈ cells) :
      ((score i+(start i+rem i):ℤ):F) + κ*((hit i-tag i:ℤ):F) = m i := by
    push_cast
    linear_combination -eq i hi
  have p (i) (hi : i ∈ cells) :=
    paired (s:=score i) (t:=score (w i)) (x:=start i+rem i)
      (y:=start (w i)+rem (w i)) sep (tt i hi) (tt _ (mem i hi)) (th i hi) (th _ (mem i hi))
      (by
        rw [show score i+(start i+rem i)-(score (w i)+(start (w i)+rem (w i))) =
          score i-score (w i)+(start i+rem i)+ -(start (w i)+rem (w i)) by ring]
        refine (abs_add_le _ _).trans ((add_le_add (abs_add_le _ _) le_rfl).trans ?_)
        rw [abs_neg]
        exact spread i hi)
      ((e i hi).trans ((row i hi).trans (e _ (mem i hi)).symm))
  have exactTag := counts cells tag hit w (fun i hi => ⟨(tt i hi).2,(th i hi).2⟩)
    mem marked (fun i hi => (p i hi).1) many
  intro i hi
  have ht := exactTag i hi
  have mw := mem i hi
  have htw := exactTag _ mw
  have hm := marked i hi
  have hs := origin _ mw hm
  have hr := zero _ mw (htw.trans hm)
  have hp := (p i hi).2
  have hg : score (w i)-score i=start i+rem i := by omega
  have hg0 := valid i hi ht
  refine ⟨ht,?_,hg,by omega⟩
  rw [row i hi,← e _ mw,hs,hr,htw]
  simp

/--
id: F2283
from: [I0321, E02525]
keywords: [separated differences, tag diameter, translation, extremal marker]

If one only uses one ordinary neighbor and does not use the
global marker count, disjoint difference sets force this width.
-/
theorem diameter (T : Finset ℤ) (ne : T.Nonempty) (hi : ∀ a ∈ T, 0 ≤ a ∧ a < M)
    (gap : ∀ a ∈ T, ∀ b ∈ T, ∀ c ∈ T, M-a ≠ b-c) :
    2*T.card ≤ M.toNat + 1 := by
  let d := T.min' ne
  let A := T.image (fun a => M-a)
  let C := T.image (fun b => b-d)
  have mem : d ∈ T := T.min'_mem ne
  have dis : Disjoint A C := by
    rw [disjoint_left]
    intro j u v
    obtain ⟨a,ha,ea⟩ := mem_image.mp u
    obtain ⟨b,hb,eb⟩ := mem_image.mp v
    exact gap _ ha _ hb _ mem (ea.trans eb.symm)
  have sub : A ∪ C ⊆ Icc 0 M := by
    intro j hj
    rcases mem_union.mp hj with h|h
    · obtain ⟨a,ha,rfl⟩ := mem_image.mp h
      have := hi a ha
      rw [mem_Icc]; omega
    · obtain ⟨b,hb,rfl⟩ := mem_image.mp h
      have := hi b hb
      have := hi d mem
      have le : d ≤ b := T.min'_le b hb
      rw [mem_Icc]; omega
  have k := card_le_card sub
  have a : A.card=T.card := card_image_iff.mpr (by intro x _ y _ h; dsimp at h; omega)
  have c : C.card=T.card := card_image_iff.mpr (by intro x _ y _ h; dsimp at h; omega)
  rw [card_union_of_disjoint dis,a,c,Int.card_Icc] at k
  have := hi d mem
  omega

/--
id: F2284
from: [I0321, F2283, E02525]
keywords: [sharp tag spacing, translation, marker]

Consecutive ordinary tags starting at zero attain the local bound.
-/
theorem localGap (h a b c : ℤ) (ha : 0 ≤ a ∧ a < h)
    (hb : 0 ≤ b ∧ b < h) (hc : 0 ≤ c ∧ c < h) :
    2*h-1-a ≠ b-c := by omega

end Akita.AnchoredTags
