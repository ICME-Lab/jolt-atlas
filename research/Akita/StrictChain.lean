import Akita.RegisteredRow
import Akita.ReadoutGrid
import Akita.VocabularyProof
import Akita.ConnectedClaim

/-! I0602. The public scaled query may depend on the exact scores.
The registered vocabulary and the modular causal trace share one model. -/
namespace Akita.StrictChain
open HeadCover PolicyPrefix LowEnergy RegisteredRow Causal ConnectedClaim
noncomputable section
variable {I : Type} [LinearOrder I]

structure Model (I : Type) where
  weight : I → Row
  radius : I → ℤ
  gain : Row
  ok : ∀ i, 0 ≤ radius i ∧ radius i ≤ 2048
  cover : ∀ i, HeadCover.sq (weight i) ≤ radius i ^ 2
  gainBound : ∀ k, |gain k| ≤ 15680

def gained (m : Model I) (h : Row) : Row := fun k => m.gain k*h k
def raw (m : Model I) (h : Row) (i : I) := dot (m.weight i) (gained m h)
def score (m : Model I) (h : Row) (i : I) := round 1048576 (raw m h i)
def cut (v : ℤ) := v*1048576-524289
def margin (w q : Row) (s R e v : ℤ) := cut v / s - R*e - dot w q

/--
id: F4026
from: [I0602, F3804, F3951, F3955, F3956, F3817, F3776]
keywords: [integer vocabulary, signed displacement, outsider, projection error, adaptive scale]

The threshold comes from a genuine pivot. A nonnegative displacement
therefore certifies a strictly worse rounded score even when the step
is selected after seeing the scores. No statistical slack is used.
-/
theorem coarse (pivot w y q : Row) (s R e v k l : ℤ)
    (hp : HeadCover.sq pivot ≤ 2048^2) (hw : HeadCover.sq w ≤ R^2) (hr : 0 ≤ R ∧ R ≤ 2048)
    (hs : 8192 ≤ s) (he : 0 ≤ e ∧ e ≤ 16) (hq : HeadCover.sq q ≤ 1024^2)
    (hy : HeadCover.sq (diff 1 s y q) ≤ (s*e)^2)
    (value : v = round 1048576 (dot pivot y))
    (hk : 0 ≤ k ∧ k ≤ 127) (hl : 0 ≤ l ∧ l < 65536)
    (eq : (margin w q s R e v : Z) = (l : Z) + 65536*(k : Z)) :
    round 1048576 (dot w y) < v := by
  have pos : 0 < s := by omega
  have hv := ReadoutGrid.leader pivot y q s pos hp hq
    (hy.trans (pow_le_pow_left₀ (mul_nonneg pos.le he.1) (mul_le_mul_of_nonneg_left he.2 pos.le) 2))
  have prod := VocabularyBlocks.product w q
    (hw.trans (pow_le_pow_left₀ hr.1 hr.2 2)) hq
  rw [abs_le] at prod
  have ed : 0 ≤ R*e ∧ R*e ≤ 32768 :=
    ⟨mul_nonneg hr.1 he.1,mul_le_mul hr.2 he.2 he.1 (by decide)⟩
  have range : -128 ≤ margin w q s R e v / 65536 ∧ margin w q s R e v / 65536 ≤ 127 := by
    rw [value]
    exact ReadoutGrid.byteFits _ s _ _ hs hv ed prod
  have mag : |margin w q s R e v| ≤ 2^23+2^21 := by rw [abs_le]; omega
  have good := (VocabularyProof.direct _ _ _ mag (by rw [abs_le];omega) hl eq).2 hk.1
  have hi := (ReadoutGrid.sandwich w y q s R e (cut v) pos hr.1 he.1 hw hy).2
  have rel : 0 ≤ (cut v-dot w y)/s := good.trans hi
  rw [Int.le_ediv_iff_mul_le pos,zero_mul] at rel
  have cap := (atMost (dot w y) 1048576 (v-1) (by decide)).mpr
    (by unfold cut at rel; omega)
  omega

omit [LinearOrder I] in
/--
id: F4027
from: [I0602, F3802, F3816]
keywords: [modular dot product, signed leader, integer lift, vocabulary]

A bound on the actual gained row follows from the final direction
and the registered gain. An exact score claim has a unique lift.
-/
theorem liftScore (m : Model I) (h : Row) (i : I) (v : ℤ)
    (hn : HeadCover.sq h ≤ 32786^2) (hv : |v| ≤ 2^40)
    (eq : (v : Z) = (raw m h i : Z)) : v = raw m h i := by
  have u := (m.cover i).trans (pow_le_pow_left₀ (m.ok i).1 (m.ok i).2 2)
  exact VocabularyProof.original _ _ _ u
    (VocabularyBlocks.gained _ _ m.gainBound hn) hv eq

structure Read (m : Model I) (h : Row) (f : ℕ → I) (v : ℕ → ℤ) (n : ℕ) where
  q : Row
  s : ℤ
  e : ℤ
  count : 0 < n
  hn : HeadCover.sq h ≤ 32786^2
  hs : 8192 ≤ s
  he : 0 ≤ e ∧ e ≤ 16
  hq : HeadCover.sq q ≤ 1024^2
  hy : HeadCover.sq (diff 1 s (gained m h) q) ≤ (s*e)^2
  leaders : ∀ a < n, |v a| ≤ 2^40 ∧ (v a : Z) = (raw m h (f a) : Z)
  inside : ∀ a, a+1 < n →
    round 1048576 (v (a+1)) < round 1048576 (v a) ∨
    (round 1048576 (v a) = round 1048576 (v (a+1)) ∧ f a < f (a+1))
  outsiders : ∀ i, (∀ a < n, f a ≠ i) →
    (∃ x : ℤ, |x| ≤ 2^40 ∧ (x : Z) = (raw m h i : Z) ∧
      (round 1048576 x < round 1048576 (v (n-1)) ∨
       (round 1048576 (v (n-1)) = round 1048576 x ∧ f (n-1) < i))) ∨
    ∃ k l : ℤ, (0 ≤ k ∧ k ≤ 127) ∧ (0 ≤ l ∧ l < 65536) ∧
      (margin (m.weight i) q s (m.radius i) e (round 1048576 (v (n-1))) : Z) =
        (l : Z) + 65536*(k : Z)

/--
id: F4028
from: [I0602]
keywords: [top K, tie break, increasing token ID, transitive order]

Composing adjacent checks preserves the decreasing-score and increasing-ID order.
-/
theorem trans (s : I → ℤ) {x y z : I}
    (a : TopSet.precedes s x y) (b : TopSet.precedes s y z) : TopSet.precedes s x z := by
  unfold TopSet.precedes at *
  rcases a with a|⟨a,i⟩ <;> rcases b with b|⟨b,j⟩
  · exact Or.inl (by omega)
  · exact Or.inl (by omega)
  · exact Or.inl (by omega)
  · exact Or.inr ⟨a.trans b,lt_trans i j⟩

/--
id: F4029
from: [I0602, F4026, F4027, F4028]
keywords: [exact leader, registered vocabulary, ordered prefix, tie breaking, outsider]

Both outsider branches and just the adjacent comparisons imply an
ordered prefix of the full registered scores. This includes a single
greedy leader as well as a top-twenty list.
-/
theorem ranking {m : Model I} {h : Row} {f : ℕ → I} {v : ℕ → ℤ} {n : ℕ}
    (r : Read m h f v n) : ordered (score m h) f n := by
  have exactAt (a : ℕ) (ha : a < n) :=
    liftScore m h (f a) (v a) r.hn (r.leaders a ha).1 (r.leaders a ha).2
  have next (a : ℕ) (ha : a+1 < n) : TopSet.precedes (score m h) (f a) (f (a+1)) := by
    have t := r.inside a ha
    rw [exactAt a (by omega),exactAt _ ha] at t
    exact t
  have inside (a b : ℕ) (ab : a < b) (bn : b < n) :
      TopSet.precedes (score m h) (f a) (f b) := by
    induction b,ab using Nat.le_induction with
    | base => exact next a bn
    | succ b _ ih => exact trans _ (ih (by omega)) (next b bn)
  have hn := r.count
  have pivot := exactAt (n-1) (by omega)
  refine ⟨inside,fun i outside a ha => ?_⟩
  have last : TopSet.precedes (score m h) (f (n-1)) i := by
    rcases r.outsiders i outside with ⟨x,hx,ex,lt⟩|⟨k,l,hk,hl,eq⟩
    · rw [liftScore m h i x r.hn hx ex,pivot] at lt
      exact lt
    · rw [pivot] at eq
      exact Or.inl (coarse (m.weight (f (n-1))) _ _ _ _ _ _ _ _ _
        ((m.cover _).trans (pow_le_pow_left₀ (m.ok _).1 (m.ok _).2 2)) (m.cover i) (m.ok i)
        r.hs r.he r.hq r.hy rfl hk hl eq)
  by_cases eq : a = n-1
  · rwa [eq]
  exact trans _ (inside a (n-1) (by omega) (by omega)) last

def values (f : ℕ → I) (v : ℕ → ℤ) (n : ℕ) : Fin n → I × ℤ :=
  fun j => (f j,round 1048576 (v j))

def reference (m : Model I) (h : Row) (g : ℕ → I) (n : ℕ) : Fin n → I × ℤ :=
  fun j => (g j,score m h (g j))

/--
id: F4030
from: [I0602, F3780, F4027, F4029]
keywords: [top twenty, exposed prefix, policy tape, deterministic choice]

A selector of the exposed ID and score pairs receives exactly the same
input as it would from any correct ordering extending that prefix.
-/
theorem choose {m : Model I} {h : Row} {f : ℕ → I} {v : ℕ → ℤ} {n k : ℕ}
    (r : Read m h f v n) (g : ℕ → I) (nk : n ≤ k) (correct : ordered (score m h) g k)
    (pick : (Fin n → I × ℤ) → I) :
    pick (values f v n) = pick (reference m h g n) := by
  apply congrArg pick
  funext j
  have eq := PolicyPrefix.unique _ _ _ _ _ nk (ranking r) correct j j.isLt
  have rawAt := liftScore m h _ _ r.hn (r.leaders j j.isLt).1 (r.leaders j j.isLt).2
  simp only [values,reference,rawAt,eq,score]

def firstScale (p : Point) (x : Row) (R : ℤ) :=
  DiscreteRadius.level x eps R p.d ≤ 0 ∧
  ∀ t : Point, t.d < p.d → 0 < DiscreteRadius.level x eps R t.d

open Classical in
def direction (R : ℤ) (x : Row) : Row :=
  if h : ∃ p, firstScale p x R then DiscreteRadius.code x h.choose.d else 0

/--
id: F4031
from: [I0602, F4021, F4022]
keywords: [integer direction, canonical choice, causal induction]

The first-scale function has a witness at every certified state.
Its arbitrary fallback is unreachable there.
-/
theorem directionAt (r : Certificate) : direction r.R r.x = r.h := by
  have e : ∃ p, firstScale p r.x r.R := ⟨r.p,crossing r⟩
  rw [direction,dif_pos e]
  have y := e.choose_spec
  have x := crossing r
  have same : e.choose.d = r.p.d :=
    le_antisymm (le_of_not_gt fun h => (not_lt_of_ge x.1) (y.2 _ h))
      (le_of_not_gt fun h => (not_lt_of_ge y.1) (x.2 _ h))
  rw [same]
  exact (lifts r).1

def start (m : Model I) (i : I) : Row := fun j => 2^24 * m.weight i j
def radius (l : ℕ) : ℤ := if l%2 = 0 then 32768 else 8192
def layer (op : ℕ → Layer Row) (l : ℕ) : Layer Row := fun i prev =>
  prev (Fin.last i) + op l i (fun j => direction (radius l) (prev j))
def increment (r : ℕ → ℕ → Certificate) (op : ℕ → Layer Row) (l i : ℕ) : Row :=
  op l i (fun j => (r l j.val).h)

structure Trace (m : Model I) (op : ℕ → Layer Row) (ids : ℕ → I) (t : ℕ)
    (r : ℕ → ℕ → Certificate) : Prop where
  radii : ∀ l ≤ 56, ∀ i < t, (r l i).R = radius l
  initial : ∀ i < t, ∀ k, (start m (ids i) k : Z) = ((r 0 i).x k : Z)
  bound : ∀ l < 56, ∀ i < t, ∀ k, |increment r op l i k| ≤ 2^61
  step : ∀ l < 56, ∀ i < t, ∀ k,
    (increment r op l i k : Z) = (((r (l+1) i).x k - (r l i).x k : ℤ) : Z)

omit [LinearOrder I] in
/--
id: F4032
from: [I0602, F4023, F4031, F3770]
keywords: [causal induction, modular updates, embedding, normalized row, strict domain]

Starting from a tied integer embedding, 56 bounded causal additions
checked modulo the prime determine the exact states and directions of
all 57 rows. Updates may use the entire normalized prefix at their layer.
-/
theorem rectangle {m : Model I} {op : ℕ → Layer Row} {ids : ℕ → I} {t : ℕ}
    {r : ℕ → ℕ → Certificate} (c : Trace m op ids t r) :
    ∀ l ≤ 56, ∀ i < t,
      let x := forward (layer op) (start m ∘ ids) l i
      x = (r l i).x ∧ (∀ k, |x k| < 2^55) ∧ direction (radius l) x = (r l i).h := by
  let rep (l i : ℕ) (x : Row) :=
    x = (r l i).x ∧ (∀ k, |x k| < 2^55) ∧ direction (radius l) x = (r l i).h
  have put (l i : ℕ) (hl : l ≤ 56) (hi : i < t) (x : Row)
      (e : ∀ k, (r l i).x k = x k ∧ |(r l i).x k| < 2^55) :
      rep l i x := by
    have eq : x = (r l i).x := funext fun k => (e k).1.symm
    refine ⟨eq,by rw [eq]; exact fun k => (e k).2,?_⟩
    rw [eq,← c.radii l hl i hi]
    exact directionAt _
  refine carry (layer op) (start m ∘ ids) rep 56 t ?_ ?_
  · intro i hi
    have b (k : Fin 1024) : |start m (ids i) k| ≤ 2^61 := by
      have hw : (m.weight (ids i) k)^2 ≤ (2048:ℤ)^2 :=
        (Finset.single_le_sum (f:=fun j => (m.weight (ids i) j)^2)
          (fun _ _ => sq_nonneg _) (Finset.mem_univ k)).trans
          ((m.cover _).trans (pow_le_pow_left₀ (m.ok _).1 (m.ok _).2 2))
      have hk : |m.weight (ids i) k| ≤ 2048 := by
        rw [abs_le]
        constructor <;> nlinarith only [hw]
      unfold start
      rw [abs_le] at hk ⊢
      omega
    have u := update (r 0 i) 0 (start m (ids i)) (by intro k; simp) b
      (by intro k; simpa using c.initial i hi k)
    refine put 0 i (by decide) hi _ fun k => ?_
    simpa using u k
  · intro l hl i hi w agree
    have now : w (Fin.last i) = (r l i).x := (agree (Fin.last i)).1
    have short : ∀ k, |(r l i).x k| < 2^55 := by
      rw [← now]
      exact (agree (Fin.last i)).2.1
    have norm : (fun j => direction (radius l) (w j)) = fun j => (r l j.val).h :=
      funext fun j => (agree j).2.2
    have u := update (r (l+1) i) (r l i).x (increment r op l i)
      short (c.bound _ hl _ hi) (c.step _ hl _ hi)
    refine put (l+1) i hl hi _ fun k => ?_
    rw [layer,now,norm]
    exact u k

def boundary (stop : I → Prop) (p r limit : ℕ) (ids : ℕ → I) :=
  0 < r ∧ r ≤ limit ∧ (stop (ids (p+r-1)) ∨ r = limit) ∧
    ∀ i, p ≤ i → i < p+r-1 → ¬stop (ids i)

def decideAt (m : Model I) (k : ℕ) (g : Row → ℕ → I)
    (pick : ℕ → (Fin k → I × ℤ) → I) (j : ℕ) (x : Row) : I :=
  let h := direction (radius 56) x
  pick j (reference m h (g h) k)

/--
id: F4033
from: [I0602, F3772, F4030, F4032]
keywords: [strict response, generation limit, teacher forcing, public policy, causal prefix]

Conditional on the modular trace and the readout evidence, accepting
every prediction and the exact boundary implies sequential reproduction
of the full supplied response. Either a last stop or the declared limit
can satisfy the boundary. Earlier stops in the response are excluded.
-/
theorem strict {m : Model I} {op : ℕ → Layer Row} {ids : ℕ → I}
    {p n k : ℕ} {r : ℕ → ℕ → Certificate}
    (c : Trace m op ids (p+n-1) r)
    (hp : 0 < p) (initial : ℕ → I) (prompt : ∀ i < p, initial i = ids i)
    (g : Row → ℕ → I) (hk : k ≤ 20)
    (sort : ∀ h, ordered (score m h) (g h) 20)
    (f : ℕ → ℕ → I) (v : ℕ → ℕ → ℤ)
    (votes : ∀ j < n, Read m (r 56 (p+j-1)).h (f j) (v j) k)
    (pick : ℕ → (Fin k → I × ℤ) → I)
    (matchesAll : ∀ j < n, pick j (values (f j) (v j) k) = ids (p+j))
    (stop : I → Prop) (limit : ℕ) (ending : boundary stop p n limit ids) :
    let generated := generate (layer op) (start m) (decideAt m k g pick) p 56 initial n
    (∀ i < p+n, generated i = ids i) ∧ boundary stop p n limit generated := by
  intro generated
  have eq : ∀ i < p+n, generated i = ids i := by
    apply (batch (layer op) (start m) (decideAt m k g pick) p 56 n initial ids hp prompt).mp
    intro j hj
    have h := (rectangle c 56 le_rfl (p+j-1) (by omega)).2.2
    unfold decideAt
    rw [h]
    exact (choose (votes j hj) _ hk (sort _) (pick j)).symm.trans (matchesAll j hj)
  refine ⟨eq,ending.1,ending.2.1,?_,?_⟩
  · rw [eq _ (by omega)]
    exact ending.2.2.1
  · intro i hi before
    rw [eq i (by omega)]
    exact ending.2.2.2 i hi before
end
end Akita.StrictChain
