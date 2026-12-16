import Akita.DirectGaps
import Akita.ProjectedFractions
import Akita.AffineLookup

/-! I0426. Fold the functions applied to a common gap alphabet.
The unit weight faces a zero function at the all-false address. -/
namespace Akita.UnitColumns
open Finset LateResidues Suffix
noncomputable section
variable {F I J : Type*} [Field F] {n : ℕ}

abbrev Slot (n : ℕ) := Fin n → Bool
def first (n : ℕ) : Slot n := fun _ => false
def part {X : Type*} (w : Slot (n+1) → X) (b : Bool) (j : Slot n) := w (Fin.cons b j)
def mix (a b : I → F) (t : F) (i : I) := a i + t*b i
def left (w : Slot (n+1) → I → F) (t : F) (j : Slot n) :=
  mix (part w false j) (part w true j) t
def right (f : Slot (n+1) → F → F) (t : F) (j : Slot n) :=
  mix (part f true j) (part f false j) t
def total (s : Finset I) (u : I → F) (w : Slot n → I → F) (f : Slot n → F → F) :=
  ∑ j, ∑ i ∈ s, w j i * f j (u i)
def step (l v r t : F) := l + t*v + t^2*r

/--
id: F2893
from: [I0426, I0272, E02246]
keywords: [guarded column, inner product, cross terms, reverse fold]

The target is the middle coefficient even at unequal or signed weights.
Neither side of the fold needs a division by its challenge. -/
theorem middle (s : Finset I) (u : I → F) (w : Slot (n+1) → I → F)
    (f : Slot (n+1) → F → F) (t : F) :
    total s u (left w t) (right f t) =
      step (total s u (part w false) (part f true)) (total s u w f)
        (total s u (part w true) (part f false)) t := by
  have split : total s u w f = total s u (part w true) (part f true) +
      total s u (part w false) (part f false) := by
    unfold total
    rw [← Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (n+1) => Bool)),
      Fintype.sum_prod_type, Fintype.sum_bool]
    rfl
  rw [split,step]
  simp only [total, ← sum_add_distrib, mul_sum]
  refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
  unfold left right mix
  ring

variable [DecidableEq F]

/--
id: F2894
from: [I0426, F0949]
keywords: [weighted histogram, column product, local table, grouping]

Both cross sums can be computed on the local histograms. -/
theorem localRead (s : Finset I) (u : I → F) (D : Finset F)
    (w : Slot n → I → F) (f : Slot n → F → F) (cover : ∀ i ∈ s, u i ∈ D) :
    total s u w f = ∑ j, ∑ x ∈ D, bins s u (w j) x * f j x :=
  sum_congr rfl fun j _ => regroup s u (w j) D cover (f j)

/--
id: F2895
from: [I0426]
keywords: [weighted histogram, fusion, repeated keys, column fold]

One in-place fold of the uncommitted bin arrays suffices per round. -/
theorem merge (s : Finset I) (u a b : I → F) (t x : F) :
    bins s u (mix a b t) x = bins s u a x + t * bins s u b x := by
  simp only [bins, mix, sum_add_distrib, mul_sum]

/--
id: F2896
from: [I0426]
keywords: [unit column, first address, repeated key, constant term]

The surviving first column retains the old first column at zero. -/
theorem anchor {X : Type*} (w : Slot (n+1) → X) :
    part w false (first n) = w (first (n+1)) := by
  unfold part
  exact congrArg w (Fin.cons_self_tail (first (n+1)))

def bad (s : Finset I) (u : I → F) (D : Finset F) (w : Slot n → I → F)
    (f : Slot n → F → F) (v : F) :=
  (∃ i ∈ s, u i ∉ D ∧ bins s u (w (first n)) (u i) ≠ 0) ∨
  ((∀ i ∈ s, u i ∈ D) ∧ v ≠ total s u w f)

/--
id: F2897
from: [I0426, F0666, F1808]
keywords: [missing key, guarded column, characteristic, multiplicity]

One absent key suffices at the initial node. -/
theorem start {p : ℕ} [CharP F p] (s : Finset I) (u : I → F) (D : Finset F)
    (w : Slot n → I → F) (f : Slot n → F → F) (v : F)
    (unit : ∀ i ∈ s, w (first n) i = 1) (small : s.card < p)
    (wrong : (∃ i ∈ s, u i ∉ D) ∨ v ≠ total s u w f) : bad s u D w f v := by
  by_cases cover : ∀ i ∈ s, u i ∈ D
  · exact .inr ⟨cover,wrong.resolve_left (fun ⟨i,hi,no⟩ => no (cover i hi))⟩
  push Not at cover
  obtain ⟨i,hi,no⟩ := cover
  refine .inl ⟨i,hi,no,?_⟩
  have pos : ((fiber s u (u i)).card : F) ≠ 0 := Poles.missing (p:=p) _
    ⟨card_pos.mpr ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩,lt_of_le_of_lt (card_filter_le _ _) small⟩
  have h : bins s u (w (first n)) (u i) = ∑ _ ∈ fiber s u (u i), (1:F) :=
    sum_congr rfl fun k hk => unit k (mem_filter.mp hk).1
  simpa only [h, sum_const, nsmul_eq_mul, mul_one] using
    (show (∑ _ ∈ fiber s u (u i), (1:F)) ≠ 0 by simpa using pos)

section
variable [Fintype F]

/--
id: F2898
from: [I0426, F2006, F2893, F2895, F2896]
keywords: [adaptive cross terms, quadratic test, missing key, column challenge]

A bad state ceases to be bad at at most two challenges, for arbitrary
fixed cross messages and even if several missing keys cancel. -/
theorem advance (s : Finset I) (u : I → F) (D : Finset F)
    (w : Slot (n+1) → I → F) (f : Slot (n+1) → F → F) (v l r : F)
    (wrong : bad s u D w f v) (e : Finset F)
    (rescued : ∀ t ∈ e, ¬ bad s u D (left w t) (right f t) (step l v r t)) :
    bound (Q F) 2 e := by
  rcases wrong with ⟨i,hi,no,ne⟩ | ⟨cover,ne⟩
  · refine ProjectedFractions.project
      (bins s u (w (first (n+1))) (u i),bins s u (part w true (first n)) (u i),0)
      (.inl ne) e ?_
    intro t ht
    have eq : bins s u (left w t (first n)) (u i) = 0 := by
      by_contra h
      exact rescued t ht (.inl ⟨i,hi,no,h⟩)
    simpa only [ProjectedFractions.form,mul_zero,add_zero,left,merge,anchor] using eq
  · refine ProjectedFractions.project
      (l-total s u (part w false) (part f true),v-total s u w f,
       r-total s u (part w true) (part f false)) (.inr (sub_ne_zero.mpr ne)) e ?_
    intro t ht
    have eq : step l v r t = total s u (left w t) (right f t) := by
      by_contra h
      exact rescued t ht (.inr ⟨cover,h⟩)
    rw [middle] at eq
    simp only [ProjectedFractions.form,mul_sub]
    unfold step at eq
    linear_combination eq

/--
id: F2899
from: [I0426, F1809, F1811, F2894]
keywords: [late commitment, weighted table, repeated pole, invalid key]

At height zero a passing table must leave a nonzero discrepancy
unless the state has already been rescued. -/
theorem leaf (s : Finset I) (u : I → F) (D : Finset F)
    (w : Slot 0 → I → F) (f : Slot 0 → F → F) (v : F)
    (wrong : bad s u D w f v) (c : F → F)
    (table : v = ∑ x ∈ D, c x * f (first 0) x)
    (a : Finset (F × F)) (ok : ∀ y ∈ a,
      ColumnLookup.passes s u (w (first 0)) D c y.1 ∧
      ColumnLookup.passes s u (w (first 0)) D c y.2) :
    bound (Q F * Q F) ((s.card+D.card-1)*(s.card+D.card-1)) a := by
  refine ColumnLookup.both s u (w (first 0)) D c ?_ a ok
  rcases wrong with ⟨i,hi,no,ne⟩ | ⟨cover,ne⟩
  · exact ⟨u i,mem_union_left _ (mem_image_of_mem u hi),by simp [pad,no,ne]⟩
  by_contra! h
  apply ne
  rw [table,localRead s u D w f cover,
    show (univ : Finset (Slot 0)) = {first 0} by
      ext j
      simp only [mem_univ,mem_singleton,true_iff]
      exact Subsingleton.elim j _,sum_singleton]
  refine sum_congr rfl fun x hx => ?_
  rw [sub_eq_zero.mp (h x (mem_union_right _ hx)),pad,if_pos hx]

inductive Plan (K : Type*) : ℕ → Type _ where
  | stop (c : K → K) : Plan K 0
  | send {d : ℕ} (l r : K) (later : K → Plan K d) : Plan K (d+1)

def passes (s : Finset I) (u : I → F) (D : Finset F) :
    {d : ℕ} → Plan F d → (Slot d → I → F) → (Slot d → F → F) →
      F → (V F d × F × F) → Prop
  | _, .stop c, w, f, v, y =>
    v = (∑ x ∈ D, c x * f (first 0) x) ∧
    ColumnLookup.passes s u (w (first 0)) D c y.2.1 ∧
    ColumnLookup.passes s u (w (first 0)) D c y.2.2
  | _, .send l r later, w, f, v, y =>
    passes s u D (later (y.1 0)) (left w (y.1 0)) (right f (y.1 0))
      (step l v r (y.1 0)) (Fin.tail y.1,y.2)

/--
id: F2900
from: [I0426, I0236, F0534, F1591, F2898, F2899]
keywords: [adaptive lookup, column fold, quadratic risk, independent poles, binary tree]

The cross terms at each round may depend on all preceding answers.
Only the single late vector must precede both pole draws. -/
theorem risk (s : Finset I) (u : I → F) (D : Finset F) (p : Plan F n)
    (w : Slot n → I → F) (f : Slot n → F → F) (v : F)
    (wrong : bad s u D w f v) (a : Finset (V F n × F × F))
    (ok : ∀ y ∈ a, passes s u D p w f v y) :
    bound (Q F * Q F) (2*n*Q F+(s.card+D.card-1)*(s.card+D.card-1)) a := by
  classical
  induction p generalizing v with
  | stop c =>
    let e : F × F ≃ V F 0 × F × F :=
      ⟨fun z => (0,z), Prod.snd,fun _ => rfl,fun y => Prod.ext (Subsingleton.elim _ _) rfl⟩
    let b := a.map e.symm.toEmbedding
    have h : ∀ z ∈ b, passes s u D (.stop c) w f v (0,z) := by
      intro z hz
      obtain ⟨y,hy,he⟩ := mem_map.mp hz
      change e.symm y = z at he
      rw [← he]
      exact ok (e (e.symm y)) (by simpa)
    by_cases ht : v = ∑ x ∈ D, c x * f (first 0) x
    · have hb := leaf s u D w f v wrong c ht b (fun z hz => (h z hz).2)
      unfold bound at *
      rw [← Fintype.card_congr e]
      simpa only [b,card_map,mul_zero,zero_mul,zero_add] using hb
    · have ha : a = ∅ := eq_empty_iff_forall_notMem.mpr fun y hy => ht (ok y hy).1
      simp [ha,bound]
  | @send k l r later ih =>
    let e : F × V F k × F × F ≃ V F (k+1) × F × F :=
      (Equiv.prodAssoc F (V F k) (F × F)).symm.trans
        (Equiv.prodCongr (Fin.consEquiv (fun _ => F)) (Equiv.refl _))
    let b := a.map e.symm.toEmbedding
    have goes : ∀ y ∈ b, passes s u D (later y.1) (left w y.1) (right f y.1)
        (step l v r y.1) y.2 := by
      intro y hy
      have h : e y ∈ a := by
        obtain ⟨z,hz,he⟩ := mem_map.mp hy
        change e.symm z = y at he
        simpa [← he]
      simpa [e,passes,Fin.consEquiv] using ok (e y) h
    let ex := univ.filter fun t : F => ¬ bad s u D (left w t) (right f t) (step l v r t)
    have firstBound : bound (Q F * Q F) (2 * Q F) ex := by
      have h := advance s u D w f v l r wrong ex fun _ ht => (mem_filter.mp ht).2
      unfold bound at *
      rw [← mul_assoc]
      exact Nat.mul_le_mul_right _ h
    have hb := Suffix.join b ex _ _ (2*k*Q F+(s.card+D.card-1)*(s.card+D.card-1))
      firstBound (by
        intro t ht
        have remains : bad s u D (left w t) (right f t) (step l v r t) := by
          by_contra no
          exact ht (mem_filter.mpr ⟨mem_univ _,no⟩)
        exact ih t _ _ _ remains _ fun z hz => goes (t,z) (mem_filter.mp hz).2)
    unfold bound at *
    rw [← Fintype.card_congr e,show 2*(k+1)*Q F+(s.card+D.card-1)*(s.card+D.card-1) =
      2*Q F+(2*k*Q F+(s.card+D.card-1)*(s.card+D.card-1)) by ring]
    simpa only [b,card_map] using hb

end

section
omit [DecidableEq F]

/--
id: F2901
from: [I0426, I0328, I0337]
keywords: [typed gap, heterogeneous scale, row weight, displaced cell, exponential]

All functions can use the same keys. Only one exponential weight
is live at any given occurrence. The zero test is common. -/
theorem typed [Fintype J] [DecidableEq J] (s : Finset I) (u : I → F) (kind : I → J)
    (w d a : I → F) (f : J → F → F) (z : F → F) (t b : F) :
    (∑ j, ∑ i ∈ s, (if kind i = j then w i + t*d i else 0)*f j (u i)) +
        (∑ i ∈ s, (b*a i)*z (u i)) =
      (∑ i ∈ s, w i * f (kind i) (u i)) +
        t*(∑ i ∈ s, d i * f (kind i) (u i)) + b*(∑ i ∈ s, a i * z (u i)) := by
  rw [sum_comm]
  simp only [mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [ite_mul,zero_mul,sum_ite_eq,mem_univ,if_true]
  ring

/--
id: F2902
from: [I0426, F2901]
keywords: [typed mask, terminal projection, linear read, multiple units]

An arbitrary final linear combination still selects one factor
per occurrence in addition to the row and unit terms. -/
theorem terminal [Fintype J] [DecidableEq J] (g : J) (p : J → F) (w d a t b c : F) :
    c + b*a + ∑ j, p j * (if g=j then w+t*d else 0) = c+b*a+p g*(w+t*d) := by
  simp [mul_ite]

end

open DirectGaps
omit [DecidableEq F]

/--
id: F2903
from: [I0426, F2311, F2312, F2313, F2314, F2901]
keywords: [typed exponential, zero plateau, shifting, true maximum, integer lift]

Different functions may have different last positive labels.
A single displaced sum and the same product of row counts suffice. -/
theorem recover [DecidableEq I] {p : ℕ} [CharP F p] (r : Finset I) (s : Finset J)
    (row : J → I) (score : J → ℤ) (m : I → F) (d x : J → ℕ) (e : J → ℕ → ℕ)
    (top : ∀ j ∈ s, e j 0 ≠ 0) (absorb : ∀ j ∈ s, ∀ a b, e j a=0 → e j (a+b)=0)
    (len : ∀ i ∈ r, #{j ∈ s | row j=i} < p)
    (key : ∀ j ∈ s, m (row j) - (score j:F) - (d j:F) = (x j:F))
    (room : ∀ a ∈ s, ∀ j ∈ s, row a=row j →
      |score a-score j| + d j + x j < (p:ℤ))
    (bd : ∑ j ∈ s, (if d j=0 then 0 else e j (x j)) < p)
    (van : ∑ j ∈ s, (if d j=0 then 0 else (e j (x j):F)) = 0)
    (hit : (∏ i ∈ r, (zeros s row x i:F)) ≠ 0) :
    ∀ i ∈ r, ∃ a ∈ s, row a=i ∧ m i=(score a:F) ∧ ∀ j ∈ s, row j=i →
      score j ≤ score a ∧ (score j=score a ↔ x j=0) ∧
        e j (score a-score j).toNat=e j (x j) := by
  have ok := mask (F:=F) s _ bd (by simpa using van)
  have off : ∀ j ∈ s, d j ≠ 0 → e j (x j)=0 := by
    intro j hj nz
    simpa [nz] using ok j hj
  have orig : ∀ j ∈ s, x j=0 → d j=0 := by
    intro j hj z
    by_contra nz
    exact top j hj (z ▸ off j hj nz)
  intro i hi
  obtain ⟨a,ha,ra,za⟩ := (product r s row _ len).mp hit i hi
  change x a=0 at za
  have ma : m i=(score a:F) := by
    have h := key a ha
    rw [ra,orig a ha za,za,Nat.cast_zero,sub_zero] at h
    exact sub_eq_zero.mp h
  refine ⟨a,ha,ra,ma,?_⟩
  intro j hj rj
  have h := key j hj
  rw [rj,ma] at h
  have liftj := lift h (room a ha j hj (ra.trans rj.symm))
  have fromj := orig j hj
  have gap : (score a-score j).toNat=x j+d j := by omega
  refine ⟨by omega,by omega,?_⟩
  rw [gap]
  by_cases none : d j=0
  · simp [none]
  · exact (absorb j hj _ _ (off j hj none)).trans (off j hj none).symm

end
end Akita.UnitColumns
