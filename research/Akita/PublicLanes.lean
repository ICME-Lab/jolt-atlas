import Akita.RemoteBuckets
import Akita.ExactStrips
import Akita.CommonMass

/-! I0506. Replace an arbitrary public slot on every arrival. -/
namespace Akita.PublicLanes
open Finset RemoteBuckets
variable {B T i j b : ℕ} {c : ℕ → ℕ}

def active (T i : ℕ) (c : ℕ → ℕ) (j : ℕ) := j ≤ i ∧ i < stop T c j
instance (T i : ℕ) (c : ℕ → ℕ) (j : ℕ) : Decidable (active T i c j) := by
  unfold active
  infer_instance

/--
id: F3415
from: [I0506, F3033, F3034, E03569]
keywords: [causality, lifetime, public cache, prefix, no resurrection]

The live key is precisely the last arrival in its lane at this prefix.
-/
theorem live (hi : i<T) (c : ℕ → ℕ) (j : ℕ) :
    active T i c j ↔ j ≤ i ∧ ∀ k ≤ i, c k=c j → k ≤ j := by
  by_cases h : j ≤ i
  · have mem : j ∈ bucket T 0 0 i c (c j) := by
      exact mem_filter.mpr ⟨mem_range.mpr (by omega),⟨by omega,by omega⟩,rfl⟩
    have a := latest hi mem
    simp only [bucket,mem_filter,mem_range,old,Nat.zero_le,true_and,add_zero] at a
    rw [active,a]
    constructor
    · rintro ⟨e,l⟩
      exact ⟨e, fun k hk eq => l k ⟨by omega,hk,eq⟩⟩
    rintro ⟨e,l⟩
    exact ⟨e, fun k hk => l k hk.2.1 hk.2.2⟩
  simp [active,h]

/--
id: F3416
from: [I0506, F2950, F2985, F3035, E03568, E03569]
keywords: [replacement, equal slots, attention budget, causal mask]

Any public replacement sequence fills every lane up to the same width.
-/
theorem one (hi : i<T) (init : ∀ k<B, c k=k) (hb : b<min (i+1) B) :
    ∃! j, active T i c j ∧ c j=b := by
  have non : (bucket T 0 0 i c b).Nonempty := by
    have e := init b (lt_min_iff.mp hb).2
    refine ⟨b,mem_filter.mpr ⟨mem_range.mpr (by omega),?_,e⟩⟩
    unfold old
    omega
  obtain ⟨k,hk,un⟩ := RemoteBuckets.unique hi non
  simp only [bucket,mem_filter,mem_range,old,Nat.zero_le,true_and,add_zero] at hk un
  refine ⟨k,⟨⟨hk.1.2.1,hk.2⟩,hk.1.2.2⟩,?_⟩
  rintro y ⟨⟨l,r⟩,e⟩
  exact un y ⟨⟨by omega,l,e⟩,r⟩

/--
id: F3417
from: [I0506, F2948, F2951, F2985, F3416, E03569, E03570]
keywords: [budget matching, equal scores, live count, arbitrary eviction]

The exact count holds separately on every query, regardless of its contents.
-/
theorem width (hi : i<T) (init : ∀ k<B, c k=k) (bound : ∀ k<T, c k<B) :
    ((range T).filter (active T i c)).card = min (i+1) B := by
  rw [← card_range (min (i+1) B)]
  apply card_bij (fun j _ => c j)
  · intro j hj
    obtain ⟨d,h,_⟩ := mem_filter.mp hj
    have a := bound _ (mem_range.mp d)
    rw [mem_range]
    by_cases e : j<B
    · rw [init j e]
      omega
    omega
  · intro j hj k hk eq
    obtain ⟨j1,j2⟩ := mem_filter.mp hj
    obtain ⟨k1,k2⟩ := mem_filter.mp hk
    have b : c j < min (i+1) B := by
      have a := bound _ (mem_range.mp j1)
      have v := j2.1
      by_cases d : j<B
      · rw [init j d]
        omega
      omega
    exact (one hi init b).unique ⟨j2,rfl⟩ ⟨k2,eq.symm⟩
  · intro b hb
    obtain ⟨j,⟨a,d⟩,_⟩ := one hi init (mem_range.mp hb)
    exact ⟨j,mem_filter.mpr ⟨mem_range.mpr (lt_of_le_of_lt a.1 hi),a⟩,d⟩

/--
id: F3418
from: [I0506, F2953, F3033, F3036, E03569]
keywords: [interval transpose, arbitrary replacement, linear endpoint, causal cache]

The column factor of a key stays constant during its entire lifetime.
-/
theorem transpose {R : Type*} [CommRing R] (T : ℕ) (c : ℕ → ℕ) (x v y : ℕ → R) :
    (∑ i ∈ range T, ∑ j ∈ range T, if active T i c j then x i*v (c j)*y j else 0) =
    ∑ j ∈ range T, (SinkSlots.pref T x (stop T c j)-SinkSlots.pref T x j)*v (c j)*y j := by
  simpa [active,old] using RemoteBuckets.transpose T 0 0 c (stop T c)
    (fun _ h => (limits h c).1.le) x v y

/--
id: F3419
from: [I0506, F2957, E03571]
keywords: [first passing threshold, masked attention, monotonicity, retained weights]

With fixed scores, removing keys cannot lower an uncorrected retained weight.
An excess at the old predecessor fixes the center exactly.
-/
theorem center (full kept e : ℤ → ℤ) (dec : Antitone kept) (mon : Antitone e)
    (m a b s : ℤ) (pass : full a ≤ m) (sub : kept a ≤ full a)
    (first : kept b ≤ m ∧ m < kept (b-1)) :
    b ≤ a ∧ e (a-s) ≤ e (b-s) ∧ (m < kept (a-1) → a=b) := by
  have h : b ≤ a := by
    by_contra! x
    have := dec (show a ≤ b-1 by omega)
    omega
  exact ⟨h,mon (by omega),fun g =>
    CommonMass.first kept dec m a b ⟨by omega,g⟩ first⟩

/--
id: F3420
from: [I0506, F2959, F2961, F3038, F3419, E03571]
keywords: [total variation, lost mass, anchor correction, masked attention, common mass]

Split keys into omitted, retained except the anchor, and the diagonal.
The exact variation is the larger of loss and retained off-diagonal gain.
-/
theorem variation {J : Type*} (r : Finset J) (x y : J → ℤ)
    (loss old new d h : ℤ) (hl : 0≤loss) (hd : 0≤d)
    (mon : ∀ j ∈ r, x j ≤ y j) (diagonal : old≤new) (hn : 0≤h)
    (equal : loss + (∑ j ∈ r, x j) + old + d = (∑ j ∈ r, y j) + new + h) :
    let gain := ∑ j ∈ r, (y j-x j)
    let twice := loss + (∑ j ∈ r, |y j-x j|) + |(new+h)-(old+d)|
    twice = 2 * max loss gain ∧ 0 ≤ twice ∧ twice ≤ 2 * (loss+d) := by
  have e : (∑ j ∈ r, |y j-x j|) = ∑ j ∈ r, (y j-x j) :=
    sum_congr rfl fun j hj => abs_of_nonneg (sub_nonneg.mpr (mon j hj))
  dsimp only
  rw [e,sum_sub_distrib]
  rcases le_total (new+h) (old+d) with l|l
  · rw [abs_of_nonpos (sub_nonpos.mpr l),max_eq_right (by omega)]
    omega
  rw [abs_of_nonneg (sub_nonneg.mpr l),max_eq_left (by omega)]
  omega

end Akita.PublicLanes
