import Akita.SinkSlots

/-! I0445. Causal buckets on tokens after they have left the local window.
A new key supersedes the last one in its column, but a value persists. -/
namespace Akita.RemoteBuckets
open Finset
variable {T S W i j k b : ℕ} {c : ℕ → ℕ}

def old (S W i j : ℕ) : Prop := S ≤ j ∧ j+W ≤ i
instance (S W i j : ℕ) : Decidable (old S W i j) := by unfold old; infer_instance
def bucket (T S W i : ℕ) (c : ℕ → ℕ) (b : ℕ) :=
  (range T).filter (fun j => old S W i j ∧ c j = b)

def replacements (T : ℕ) (c : ℕ → ℕ) (j : ℕ) :=
  insert T ((range T).filter fun k => j < k ∧ c k = c j)
def stop (T : ℕ) (c : ℕ → ℕ) (j : ℕ) :=
  (replacements T c j).min' (by simp [replacements])

/--
id: F3032
from: [I0445, I0433, F2948, F2951, E03146]
keywords: [causal partition, sink, sliding window, old token]

Every causal token is in exactly one of the local and remote sets. -/
theorem cover (S W i j : ℕ) :
    (SinkSlots.live S W i j ∨ old S W i j ↔ j ≤ i) ∧
    ¬ (SinkSlots.live S W i j ∧ old S W i j) := by
  unfold SinkSlots.live old
  omega

/--
id: F3033
from: [I0445, F3032, E03146]
keywords: [replacement interval, public token id, prefix, causal attention]

The first later occurrence in the column is strictly later, or the
sentinel T. It bounds every such later occurrence from below. -/
theorem limits (hj : j < T) (c : ℕ → ℕ) :
    j < stop T c j ∧ stop T c j ≤ T ∧
      (∀ k < T, j < k → c k = c j → stop T c j ≤ k) ∧
      (stop T c j = T ∨ c (stop T c j) = c j) := by
  have mem : stop T c j ∈ replacements T c j := min'_mem _ _
  simp only [replacements,mem_insert,mem_filter,mem_range] at mem
  refine ⟨by omega, min'_le _ _ (mem_insert_self _ _), ?_, ?_⟩
  · intro k hk h e
    exact min'_le _ _ (mem_insert_of_mem (mem_filter.mpr ⟨mem_range.mpr hk,h,e⟩))
  · exact mem.imp_right (fun a => a.2.2)

/--
id: F3034
from: [I0445, F3032, F3033, E03146]
keywords: [latest key, causal attention, representative, prefix stability]

Whether the representative has expired is decided entirely by the prefix.
An empty bucket has no key. A nonempty one uses its largest position. -/
theorem latest (hi : i < T) (hj : j ∈ bucket T S W i c b) :
    i < stop T c j + W ↔ ∀ k ∈ bucket T S W i c b, k ≤ j := by
  simp only [bucket,mem_filter,mem_range,old] at hj ⊢
  obtain ⟨h,_,bound,e⟩ := limits hj.1 c
  constructor
  · intro he k hk
    by_contra! bad
    have := bound k hk.1 bad (hk.2.2.trans hj.2.2.symm)
    omega
  · intro top
    by_contra! bad
    have : c (stop T c j) = b := (e.resolve_left (by omega)).trans hj.2.2
    have := top _ ⟨by omega,⟨by omega,by omega⟩,this⟩
    omega

/--
id: F3035
from: [I0445, F3034, E03146]
keywords: [bucket key, unique representative, grouped query attention]

Exactly one key interval is live for each nonempty bucket. -/
theorem unique (hi : i < T) (h : (bucket T S W i c b).Nonempty) :
    ∃! j, j ∈ bucket T S W i c b ∧ i < stop T c j + W := by
  let a := bucket T S W i c b
  have mem : a.max' h ∈ a := max'_mem _ _
  refine ⟨a.max' h,⟨mem,(latest hi mem).mpr (fun _ hk => le_max' _ _ hk)⟩,?_⟩
  exact fun _ p => le_antisymm (le_max' _ _ p.1) ((latest hi p.1).mp p.2 _ mem)

variable {R : Type*} [CommRing R]

/--
id: F3036
from: [I0445, F2953, F3033, F3034, F3035, E03146]
keywords: [interval transpose, key lifetime, value lifetime, multiplicity, prefix differences]

Use e = stop T c for keys and the constant T for values and counts.
Only the two column endpoints differ. -/
theorem transpose (T S W : ℕ) (c e : ℕ → ℕ) (h : ∀ j < T, j ≤ e j)
    (x v y : ℕ → R) :
    (∑ i ∈ range T, ∑ j ∈ range T, if old S W i j ∧ i < e j+W then
      x i*v (c j)*y j else 0) =
    ∑ j ∈ range T, if S ≤ j then
      (SinkSlots.pref T x (e j+W)-SinkSlots.pref T x (j+W))*v (c j)*y j else 0 := by
  rw [sum_comm]
  refine sum_congr rfl fun j hj => ?_
  have := h _ (mem_range.mp hj)
  by_cases ok : S ≤ j
  · rw [if_pos ok]
    simp only [SinkSlots.pref,← sum_sub_distrib,sum_mul]
    refine sum_congr rfl fun i _ => ?_
    unfold old
    split_ifs <;> first | ring1 | omega
  · simp [old,ok]

/--
id: F3037
from: [I0445, F3032, F3035, E03147]
keywords: [bucket sum, value pooling, multiplicity, tied logits, weighted projection]

Scoring the bucket value sum once is exactly a tied score on all the
original remote tokens. Taking y=1 gives the population weight. -/
theorem expand (T S W i B : ℕ) (c : ℕ → ℕ) (h : ∀ j < T, c j < B)
    (f y : ℕ → R) :
    (∑ b ∈ range B, f b * ∑ j ∈ bucket T S W i c b, y j) =
    ∑ j ∈ range T, if old S W i j then f (c j) * y j else 0 := by
  simp only [bucket,sum_filter,mul_sum,mul_ite,mul_zero]
  rw [sum_comm]
  refine sum_congr rfl fun j hj => ?_
  rw [sum_eq_single_of_mem (c j) (mem_range.mpr (h _ (mem_range.mp hj)))]
  · simp
  · intro b _ ne
    simp [Ne.symm ne]

/--
id: F3038
from: [I0445, F3037, E03147]
keywords: [covariance, softmax mass, value dispersion, approximation error]

A bucket's centered error splits into correlation within that bucket
and an error of total weight toward its mean value. No division or
normalization assumption is needed. -/
theorem covariance {ι : Type*} (s : Finset ι) (p v : ι → R) (q y : R) :
    (s.card : R) * (∑ j ∈ s, (p j-q)*(v j-y)) =
    (∑ j ∈ s, p j*((s.card : R)*v j-∑ k ∈ s, v k)) +
    ((∑ j ∈ s, p j) - (s.card : R)*q) * ((∑ j ∈ s, v j) - (s.card : R)*y) := by
  simp only [sub_mul,mul_sub,sum_sub_distrib,sum_const,nsmul_eq_mul,
    ← sum_mul,← mul_sum,show ∀ j, p j*((s.card : R)*v j) = (s.card : R)*(p j*v j) from
      fun j => by ring]
  ring

end Akita.RemoteBuckets
