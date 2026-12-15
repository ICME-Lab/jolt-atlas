import Akita.ShiftWork

/-! I0205. A checkpoint before the weighted histogram cannot name that
histogram as part of the extracted candidate. Separate its public output
from the private candidate, and track one missing fiber per early source. -/
namespace Akita.BinCheckpoint
open Finset Function MvPolynomial Suffix SlackWeights LateResidues
variable {I J F : Type*} {n : ℕ} [Field F]

def OnLine (f : F → F) := ∃ a b, ∀ z, f z = a * z + b

/--
id: F1368
from: [I0205]
keywords: [affine projection, reused challenge, finite sum]

Summands that are affine in one field coordinate remain affine together, even if they share that coordinate.
-/
theorem addLines (s : Finset I) (f : I → F → F) (line : ∀ i ∈ s, OnLine (f i)) :
    OnLine fun z => ∑ i ∈ s, f i z := by
  classical
  induction s using Finset.induction_on with
  | empty => exact ⟨0,0,fun z => by simp⟩
  | @insert i s hi ih =>
    obtain ⟨a,b,l⟩ := line i (mem_insert_self _ _)
    obtain ⟨c,d,m⟩ := ih (fun j hj => line j (mem_insert_of_mem hj))
    refine ⟨a+c,b+d,fun z => ?_⟩
    dsimp only at m ⊢
    rw [sum_insert hi,l,m]
    ring

/--
id: F1369
from: [I0205]
keywords: [affine polynomial, exceptional response, conditional soundness]

A line with a nonzero value has at most one vanishing response.
-/
theorem atMostOne (f : F → F) (line : OnLine f) (u : F) (live : f u ≠ 0)
    (s : Finset F) (roots : ∀ z ∈ s, f z = 0) : s.card ≤ 1 := by
  obtain ⟨a,b,v⟩ := line
  refine card_le_one.mpr fun x hx y hy => ?_
  have ex := roots x hx
  have ey := roots y hy
  rw [v] at ex ey live
  have h : a*(x-y) = 0 := by rw [mul_sub, sub_eq_zero]; exact add_right_cancel (ex.trans ey.symm)
  rcases mul_eq_zero.mp h with ha|hxy
  · rw [ha,zero_mul,zero_add] at ex live
    contradiction
  · exact sub_eq_zero.mp hxy

section Tape
variable [DecidableEq J]

/--
id: F1370
from: [I0205, F1039]
keywords: [equality polynomial, unused coordinate, address]

Revealing a coordinate outside the address leaves its weight unchanged.
-/
theorem untouched (v : Fin n → J) (a : Fin n → Bool) (x : J → F) (j : J)
    (h : ∀ k, v k ≠ j) (z : F) :
    eval (update x j z) (label v a) = eval x (label v a) := by
  rw [project,project]
  exact prod_congr rfl fun k _ => by rw [update_of_ne (h k)]

/--
id: F1371
from: [I0205, F1039, F1370]
keywords: [equality polynomial, address, injective indexing]

If address coordinates are distinct, varying any one of them gives an affine function.
-/
theorem address (v : Fin n → J) (inj : Injective v) (a : Fin n → Bool) (x : J → F) (j : J) :
    OnLine fun z => eval (update x j z) (label v a) := by
  by_cases h : ∀ k, v k ≠ j
  · exact ⟨0,eval x (label v a), fun z => by simpa using untouched v a x j h z⟩
  push Not at h
  obtain ⟨i,rfl⟩ := h
  let t := ∏ k ∈ univ.erase i, if a k then x (v k) else 1-x (v k)
  have g (z : F) : eval (update x (v i) z) (label v a) = t * (if a i then z else 1-z) := by
    rw [project, ← prod_erase_mul _ _ (mem_univ i), update_self]
    exact congrArg (· * _) (prod_congr rfl fun k hk => by
      rw [update_of_ne (inj.ne (mem_erase.mp hk).1)])
  cases h : a i
  · exact ⟨-t,t,fun z => by dsimp only; rw [g,h]; simp; ring⟩
  · exact ⟨t,0,fun z => by dsimp only; rw [g,h]; simp⟩

/--
id: F1372
from: [I0205, F1368, F1371]
keywords: [value projection, attention channel, seven coordinates]

A linear combination of the 128 channel selectors is affine in each separate coordinate.
-/
theorem channels (v : Fin 7 → J) (inj : Injective v) (d : (Fin 7 → Bool) → F) (x : J → F) (j : J) :
    OnLine fun z => eval (update x j z) (channel v d) := by
  simp only [channel,map_sum,map_mul,eval_C]
  refine addLines _ (fun a z => d a * eval (update x j z) (label v a)) fun a _ => ?_
  obtain ⟨m,b,h⟩ := address v inj a x j
  dsimp only at h
  exact ⟨d a*m,d a*b,fun z => by dsimp only; rw [h]; ring⟩

structure Layout (r : Read J) (v : Fin 7 → J) : Prop where
  addresses : Injective r.bits
  channels : Injective v
  different : ∀ i k, r.bits i ≠ v k
  outside : ∀ i, r.bits i ≠ r.mix
  fresh : ∀ k, v k ≠ r.mix

/--
id: F1373
from: [I0205, F1040, F1370, F1371, F1372]
keywords: [paired slacks, attention, disjoint variables, multiaffine]

With disjoint addresses, channel selector and mixer, the live numerator is affine in each coordinate, for arbitrary channel values.
-/
theorem bracket (r : Read J) (v : Fin 7 → J) (h : Layout r v)
    (d : (Fin 7 → Bool) → F) (x : J → F) (j : J) :
    OnLine fun z => eval (update x j z) (weight r (channel v d)) := by
  let l := eval x (label r.bits r.lower)
  let u := eval x (label r.bits r.upper)
  let e := eval x (channel v d)
  have col (miss : ∀ k, v k ≠ j) (z : F) :
      eval (update x j z) (channel v d) = e := by
    simp only [e,channel,map_sum,map_mul,eval_C]
    exact sum_congr rfl fun a _ => by rw [untouched v a x j miss]
  simp only [SlackWeights.value,SlackWeights.coeff,map_mul,eval_X]
  by_cases mj : r.mix = j
  · subst j
    refine ⟨l+u+2*(l-u)*e,0,fun z => ?_⟩
    dsimp only
    rw [update_self, untouched _ _ _ _ h.outside, untouched _ _ _ _ h.outside, col h.fresh]
    dsimp [l,u]
    ring
  simp only [update_of_ne mj]
  by_cases miss : ∀ k, v k ≠ j
  · obtain ⟨a,b,lo⟩ := address r.bits h.addresses r.lower x j
    obtain ⟨c,g,hi⟩ := address r.bits h.addresses r.upper x j
    refine ⟨x r.mix * (a+c+2*(a-c)*e), x r.mix * (b+g+2*(b-g)*e), fun z => ?_⟩
    dsimp only at lo hi ⊢
    rw [lo,hi,col miss]
    ring
  push Not at miss
  obtain ⟨k,hk⟩ := miss
  have off : ∀ i, r.bits i ≠ j := fun i => by rw [← hk]; exact h.different i k
  obtain ⟨m,b,vary⟩ := channels v h.channels d x j
  refine ⟨2*x r.mix*(l-u)*m, x r.mix*(l+u+2*(l-u)*b), fun z => ?_⟩
  dsimp only at vary ⊢
  rw [untouched _ _ _ _ off,untouched _ _ _ _ off,vary]
  dsimp [l,u]
  ring

noncomputable def projection (s : Finset I) (r : I → Read J) (v : I → Fin 7 → J)
    (d : I → (Fin 7 → Bool) → F) (x : J → F) :=
  ∑ i ∈ s, eval x (weight (r i) (channel (v i) (d i)))

omit [DecidableEq J] in
/--
id: F1374
from: [I0205, F0666, F1045, F1046]
keywords: [nonzero projection, weighted histogram, clearing denominators]

The all-half assignment has nonzero projected mass for every nonempty fiber whose cleared mass fits the characteristic.
-/
theorem start {p : ℕ} [CharP F p] (h : (2:F) ≠ 0) (s : Finset I) (hs : s.Nonempty)
    (r : I → Read J) (v : I → Fin 7 → J) (d : I → (Fin 7 → Bool) → F)
    (M : ℕ) (size : ∀ i ∈ s, (r i).width ≤ M) (small : s.card * 2^M < p) :
    projection s r v d (fun _ => (2:F)⁻¹) ≠ 0 := by
  intro hz
  have a := cleared h s r (fun i => channel (v i) (d i)) M size
  rw [map_sum] at a
  unfold projection at hz
  rw [hz,zero_mul] at a
  have b := SlackWeights.mass s hs r M
  exact Poles.missing (F := F) (p := p) _ ⟨b.1,b.2.trans_lt small⟩ a.symm

/--
id: F1375
from: [I0205, F1368, F1369, F1373]
keywords: [conditional soundness, reused coordinates, individual degree]

From a nonzero completion of the projection, at most one new value of a single coordinate erases the completed mass.
-/
theorem localLoss (s : Finset I) (r : I → Read J) (v : I → Fin 7 → J)
    (d : I → (Fin 7 → Bool) → F) (ok : ∀ i ∈ s, Layout (r i) (v i))
    (x : J → F) (j : J) (live : projection s r v d x ≠ 0)
    (bad : Finset F) (zeros : ∀ z ∈ bad, projection s r v d (update x j z) = 0) :
    bad.card ≤ 1 := by
  refine atMostOne (fun z => projection s r v d (update x j z)) ?_ (x j) ?_ bad zeros
  · exact addLines s (fun i z => eval (update x j z) (weight (r i) (channel (v i) (d i))))
      fun i hi => bracket (r i) (v i) (ok i hi) (d i) x j
  · simpa using live

def reveal (x y : J → F) : List J → J → F
  | [] => x
  | j :: rest => reveal (update x j (y j)) y rest

omit [Field F] in
/--
id: F1376
from: [I0205]
keywords: [random tape, ordered reveal, completion]

After a list of coordinates has been revealed, the actual values occupy exactly the visited coordinates.
-/
theorem finish (x y : J → F) (path : List J) (j : J) :
    reveal x y path j = if j ∈ path then y j else x j := by
  induction path generalizing x with
  | nil => simp [reveal]
  | cons a path ih =>
    rw [reveal,ih]
    by_cases eq : j = a
    · subst a
      simp
    · simp [eq]

/--
id: F1377
from: [I0205]
keywords: [conditional event, transcript, ordered reveal]

A change from nonzero to zero over a list of individual updates entails a transition from nonzero to zero at a specific step.
-/
theorem firstZero (f : (J → F) → F) (x y : J → F) (path : List J)
    (a : f x ≠ 0) (b : f (reveal x y path) = 0) :
    ∃ l j u, path = l ++ j :: u ∧
      f (reveal x y l) ≠ 0 ∧ f (update (reveal x y l) j (y j)) = 0 := by
  induction path generalizing x with
  | nil => exact (a b).elim
  | cons j rest ih =>
    by_cases eq : f (update x j (y j)) = 0
    · exact ⟨[],j,rest,rfl,a,eq⟩
    obtain ⟨l,k,u,split,live,dead⟩ := ih _ eq b
    exact ⟨j::l,k,u,congrArg (j :: ·) split,live,dead⟩

/--
id: F1378
from: [I0205, F1374, F1375, F1376, F1377]
keywords: [live fiber, conditional soundness, fixed prefix, checkpoint]

A vanishing nonempty fiber along a complete tape incurs an exceptional response from a set determined by a prefix and containing at most one element.
-/
theorem hidden {p : ℕ} [CharP F p] [Fintype F] [DecidableEq F] (h : (2:F) ≠ 0) (s : Finset I) (hs : s.Nonempty)
    (r : I → Read J) (v : I → Fin 7 → J) (d : I → (Fin 7 → Bool) → F)
    (M : ℕ) (size : ∀ i ∈ s, (r i).width ≤ M) (small : s.card * 2^M < p)
    (ok : ∀ i ∈ s, Layout (r i) (v i)) (path : List J) (complete : ∀ j, j ∈ path)
    (y : J → F) (dead : projection s r v d y = 0) :
    ∃ l j u, path = l ++ j :: u ∧
      let x := reveal (fun _ => (2:F)⁻¹) y l
      let bad := univ.filter fun z => projection s r v d (update x j z) = 0
      projection s r v d x ≠ 0 ∧ bad.card ≤ 1 ∧ y j ∈ bad := by
  let x := fun _ : J => (2:F)⁻¹
  have e : reveal x y path = y := funext fun j => by rw [finish,if_pos (complete j)]
  obtain ⟨l,j,u,split,live,zero⟩ := firstZero (projection s r v d) x y path
    (start h s hs r v d M size small) (by rw [e]; exact dead)
  exact ⟨l,j,u,split,live,localLoss s r v d ok _ j live _
    (fun _ hz => (mem_filter.mp hz).2),mem_filter.mpr ⟨mem_univ _,zero⟩⟩

omit [DecidableEq J] in
/--
id: F1379
from: [I0205, F1369]
keywords: [correction coefficient, affine offset, sparse gap]

An optional independent additive correction can erase a surviving coefficient for at most one value of its own mixer.
-/
theorem offset (a k : F) (live : a ≠ 0) (s : Finset F) (roots : ∀ b ∈ s, a + b*k = 0) :
    s.card ≤ 1 :=
  atMostOne (fun b => a+b*k) ⟨k,a,fun z => by ring⟩ 0 (by simpa using live) s roots
end Tape

section Boundary
variable [DecidableEq F]

def fault (s t : Finset I) (u w : I → F) (d : Finset F) (e : F → F) (v : F) : Prop :=
  (∃ i ∈ t, u i ≠ 0) ∨ (∃ i ∈ s, u i ∉ d) ∨ (∑ i ∈ s, w i * e (u i)) ≠ v

def visible (s : Finset I) (u w : I → F) (d : Finset F) : Prop :=
  (∀ i ∈ s, u i ∈ d) ∨ (∃ i ∈ s, u i ∉ d ∧ bins s u w (u i) ≠ 0)

/--
id: F1380
from: [I0205, F1378]
keywords: [late commitment, loss of visibility, missing key]

If the visibility premise fails, every offending key fixed in advance has some single-coordinate transition with at most one exceptional response.
-/
theorem invisible {p : ℕ} [CharP F p] [Fintype F] [DecidableEq J]
    (h : (2:F) ≠ 0) (s : Finset I) (u : I → F) (domain : Finset F)
    (r : I → Read J) (v : I → Fin 7 → J) (d : I → (Fin 7 → Bool) → F)
    (M : ℕ) (size : ∀ i ∈ s, (r i).width ≤ M) (small : s.card * 2^M < p)
    (ok : ∀ i ∈ s, Layout (r i) (v i)) (path : List J) (complete : ∀ j, j ∈ path)
    (y : J → F)
    (miss : ¬ visible s u (fun i => eval y (weight (r i) (channel (v i) (d i)))) domain) :
    (∃ i ∈ s, u i ∉ domain) ∧
    ∀ i ∈ s, u i ∉ domain →
      let f := projection (fiber s u (u i)) r v d
      ∃ l j t, path = l ++ j :: t ∧
        let x := reveal (fun _ => (2:F)⁻¹) y l
        let bad := univ.filter fun z => f (update x j z) = 0
        f x ≠ 0 ∧ bad.card ≤ 1 ∧ y j ∈ bad := by
  constructor
  · by_contra! all
    exact miss (.inl all)
  intro i hi out
  have nonempty : (fiber s u (u i)).Nonempty := ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩
  have sub : fiber s u (u i) ⊆ s := filter_subset _ _
  refine hidden h _ nonempty r v d M (fun k hk => size k (sub hk))
    (lt_of_le_of_lt (Nat.mul_le_mul_right _ (card_le_card sub)) small)
    (fun k hk => ok k (sub hk)) path complete y ?_
  by_contra nz
  exact miss (.inr ⟨i,hi,out,nz⟩)

omit [Field F] in
/--
id: F1381
from: [I0205]
keywords: [conditional soundness, shared challenge, union bound]

When the same fresh coordinate drives another check with at most d exceptional values, adding a singleton costs at most d plus one.
-/
theorem shared (primary extra : Finset F) (d : ℕ)
    (a : primary.card ≤ d) (b : extra.card ≤ 1) : (primary ∪ extra).card ≤ d+1 :=
  (card_union_le _ _).trans (Nat.add_le_add a b)

omit [DecidableEq F] in
/--
id: F1382
from: [I0205]
keywords: [public scalar, checkpoint, weighted histogram]

Once the public sum is authenticated against the late table, the fault stated only with early data and the public sum is exactly the late discrepancy.
-/
theorem sameFault (s t : Finset I) (u w : I → F) (d : Finset F)
    (c e : F → F) (v : F) (eq : v = ∑ a ∈ d, c a * e a) :
    fault s t u w d e v ↔ wrong s t u w d c e := by
  subst v
  rfl

/--
id: F1383
from: [I0205, F1343, F1382]
keywords: [Akita, late commitment, guard, checkpoint, LogUp]

A visible false boundary can pass genuine scalar and rational checks only within the conditional rate for each fixed late candidate.
-/
theorem survives {p : ℕ} [CharP F p] [Fintype F]
    (s t : Finset I) (u w : I → F) (d : Finset F) (c e : F → F) (v : F)
    (small : t.card < p) (zero : 0 ∈ d) (vis : visible s u w d)
    (bad : fault s t u w d e v)
    (accept : Finset (F × F)) (off : ∀ y ∈ accept, y.1 ∉ world s t u d)
    (ok : ∀ y ∈ accept, test s t u w d c y.1 y.2)
    (out : ∀ y ∈ accept, v = ∑ a ∈ d, c a * e a)
    {loss b g : ℕ} (le : (world s t u d).card ≤ loss)
    (price : ShiftWork.priced (Q F) loss b g) :
    bound (2^b) 1 (ShiftWork.allowed accept g) :=
  ShiftWork.secondQuery s t u w d c e small zero vis accept off ok
    (fun y hy => (sameFault s t u w d c e v (out y hy)).mp bad) le price

omit [DecidableEq F] in
/--
id: F1384
from: [I0205]
keywords: [commitment order, pole, adaptive residue]

A coefficient chosen after seeing the pole can shift a residue between two distinct locations off that pole.
-/
theorem lateChoice (z a b : F) (ha : z ≠ a) (hb : z ≠ b) (x : F) :
    x / (z-a) = (x * (z-b) / (z-a)) / (z-b) := by
  have h₁ := sub_ne_zero.mpr ha
  have h₂ := sub_ne_zero.mpr hb
  field_simp

end Boundary

/--
id: F1385
from: [I0205, F1057, F1374]
keywords: [adaptive histogram, zero mixer, degree, impossibility]

The exact histogram entry for any qualifying nonempty fiber cannot be the same constant on every early tape.
-/
theorem noEarlyTable {p : ℕ} [CharP F p] (h : (2:F) ≠ 0) (s : Finset I) (hs : s.Nonempty)
    (r : I → Read J) (v : I → Fin 7 → J) (d : I → (Fin 7 → Bool) → F)
    (M : ℕ) (size : ∀ i ∈ s, (r i).width ≤ M) (small : s.card * 2^M < p) :
    ¬ ∃ c : F, ∀ x, projection s r v d x = c := by
  rintro ⟨c,all⟩
  have z : projection s r v d (fun _ => 0) = 0 :=
    sum_eq_zero fun i _ => zeroMixer (r i) (channel (v i) (d i)) (fun _ => 0) rfl
  exact start h s hs r v d M size small ((all _).trans ((all _).symm.trans z))

/--
id: F1386
from: [I0205]
keywords: [quadratic extension, per-query rate, proof of work]

For the indicated quadratic field the individual loss one, a simultaneous loss three and the former total loss 28 have different zero-work targets. The live mass condition holds at the stated limit.
-/
theorem prices :
    let q := (2^64-59)^2
    ShiftWork.priced q 1 127 0 ∧ ¬ShiftWork.priced q 1 128 0 ∧
    ShiftWork.priced q 3 126 0 ∧ ShiftWork.priced q 3 128 2 ∧
    ShiftWork.priced q 28 123 0 ∧ ¬ShiftWork.priced q 28 124 0 ∧
    234881024 * 2^20 < (2^64-59:ℕ) := by unfold ShiftWork.priced; decide

end Akita.BinCheckpoint
