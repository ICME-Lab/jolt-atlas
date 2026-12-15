import Akita.HeadThreshold
import Akita.EmbeddingLink
import Akita.Parity

/-! I0204. A cover with two input matrices retained inside the existing state proof.
The integer facts assume authenticated signed coordinates and registered radii. -/
namespace Akita.FoldedCover
open Finset HeadCover Causal

abbrev P : ℕ := 2^64-59
abbrev Row := Fin 1024 → ℤ

/--
id: F1353
from: [I0204]
keywords: [integer range, Gram matrix, Cauchy-Schwarz, signed 24-bit]

A 1024-coordinate dot product of two signed rows is bounded in magnitude by 2⁵⁶ under the given coordinate bounds.
-/
theorem magnitude (x a : Row) (hx : ∀ j, |x j| ≤ 2^23) (ha : ∀ j, |a j| ≤ 2^23) :
    |HeadCover.dot a x| ≤ 2^56 := by
  unfold HeadCover.dot
  calc
    _ ≤ ∑ j, |a j * x j| := abs_sum_le_sum_abs ..
    _ ≤ ∑ _ : Fin 1024, (2^23:ℤ)*2^23 := by
      refine sum_le_sum fun j _ => ?_
      rw [abs_mul]
      exact mul_le_mul (ha j) (hx j) (abs_nonneg _) (by norm_num)
    _ = _ := by norm_num

/--
id: F1354
from: [I0204, F0058, F1353]
keywords: [signed lifting, modular wraparound, norm, cross product]

An authenticated field product determines its canonical signed integer throughout this interval.
-/
theorem liftDot (x a : Row) (hx : ∀ j, |x j| ≤ 2^23) (ha : ∀ j, |a j| ≤ 2^23)
    (c : ℤ) (hc : |c| ≤ 2^56)
    (e : (c : ZMod P) = (HeadCover.dot a x : ZMod P)) : c = HeadCover.dot a x :=
  Parity.no_wrap hc (magnitude x a hx ha) (by decide) e

/--
id: F1355
from: [I0204, F1354]
keywords: [winner gap, rounding margin, output head, integer bound]

A 27-bit gap and a threshold with the stated bound certify the integer inequality after the field check.
-/
theorem marginLift (x a : Row) (hx : ∀ j, |x j| ≤ 2^23) (ha : ∀ j, |a j| ≤ 2^23)
    (u m : ℤ) (hu : |u| ≤ 2^52) (hm : 0 ≤ m ∧ m < 2^27)
    (e : ((u-m:ℤ) : ZMod P) = (HeadCover.dot a x : ZMod P)) :
    u-m = HeadCover.dot a x ∧ HeadCover.dot a x ≤ u := by
  have z := liftDot x a hx ha (u-m) (by rw [abs_le] at hu ⊢; omega) e
  exact ⟨z,by omega⟩

/--
id: F1356
from: [I0204, F1354, F0563]
keywords: [Gram matrix, distance, representative cover, integer lift]

Three lifted scalar products determine the scaled distance exactly, even if the distance exceeds the modulus.
-/
theorem decode (x a : Row) (hx : ∀ j, |x j| ≤ 2^23) (ha : ∀ j, |a j| ≤ 2^23)
    (u v c : ℤ) (hu : |u| ≤ 2^56) (hv : |v| ≤ 2^56) (hc : |c| ≤ 2^56)
    (xx : (u : ZMod P) = (HeadCover.dot x x : ZMod P))
    (aa : (v : ZMod P) = (HeadCover.dot a a : ZMod P))
    (ax : (c : ZMod P) = (HeadCover.dot a x : ZMod P)) (p h : ℤ) :
    p^2*u+h^2*v-2*p*h*c = HeadCover.sq (diff p h x a) := by
  rw [liftDot x x hx hx u hu xx,liftDot a a ha ha v hv aa,
    liftDot x a hx ha c hc ax, HeadThreshold.distance]
  simp only [HeadCover.dot,HeadCover.sq,pow_two]

/--
id: F1357
from: [I0204]
keywords: [large distance, modular wraparound, representative positions]

Opposite constant rows of magnitude 2²² with equal scale 1024 can have a squared distance exceeding the prime.
-/
theorem largeDistance :
    (P:ℤ) < 1024 * (1024 * (2^22:ℤ) - 1024 * (-(2^22:ℤ)))^2 := by decide

/--
id: F1358
from: [I0204, F0550]
keywords: [greedy decoding, winner binding, representative, tie breaking]

The exact gap on the winner and inequalities on the known rows, with signed geometric bounds on the others, suffice for the smallest-ID greedy result.
-/
theorem safeTransfer (x a : Row) (w : ℕ → Row) (known : ℕ → Prop)
    (winner : ℕ) (hw : winner < 151936) (seen : known winner)
    (y p h : ℤ) (hp : 0 < p) (hh : 0 ≤ h)
    (u r : ℕ → ℤ) (dist : ℤ) (exactDistance : dist = HeadCover.sq (diff p h x a))
    (actual : ∀ i < 151936, known i → 0 ≤ gap (logit y) (HeadCover.dot (w i) x) i winner)
    (pin : gap (logit y) (HeadCover.dot (w winner) x) winner winner =
           gap (logit y) y winner winner)
    (cert : ∀ i < 151936, ¬ known i →
      HeadCover.sq (w i) ≤ r i ∧ HeadCover.dot (w i) a ≤ u i ∧
      0 ≤ p*(1024*logit y + 511 - 1024) - h*u i ∧
      r i * dist ≤ (p*(1024*logit y + 511 - 1024) - h*u i)^2) :
    y = HeadCover.dot (w winner) x ∧
    (∀ i < 151936, logit (HeadCover.dot (w i) x) ≤ logit y) ∧
    (∀ i < winner, logit (HeadCover.dot (w i) x) < logit y) := by
  have e : y = HeadCover.dot (w winner) x := by unfold gap at pin; omega
  rw [exactDistance] at cert
  exact ⟨e,HeadCover.covered w x a winner known hw seen _ p h hp hh u r actual
    (congrArg logit e) cert⟩

/--
id: F1359
from: [I0204]
keywords: [digit planes, capacity, vocabulary tiles]

The 132-table layout with one short tile per further prediction fits through 712 roots.
-/
theorem capacity (m : ℕ) (h : m ≤ 1001) :
    28*42*1024+9*(149*m+(1001-m)) ≤ 132*16384 ↔ m ≤ 712 := by omega

/--
id: F1360
from: [I0204]
keywords: [memory, LLM vocabulary, gap digits, number of products]

At 693 representatives the short path occupies the stated number of additional digit cells and leaves 26,379 planes.
-/
theorem traffic :
    132*16384-(28*42*1024+9*(149*693+308)) = (26379:ℕ) ∧
    308*132*1024 = (41631744:ℕ) ∧
    6*1024*1024 = (6291456:ℕ) ∧
    9*308*1024 = (2838528:ℕ) := by decide

section algebra
variable {I J D F : Type*} [Fintype I] [Fintype J] [Fintype D] [Field F]

def ip (x y : D → F) := ∑ j, x j * y j
def draw (b : I → F) (x : I → D → F) (k : D) := ∑ i, b i * x i k
def tied (a : J → F) (slot : J → I) (e : I → D → F) :=
  draw a (fun j => e (slot j))

/--
id: F1361
from: [I0204]
keywords: [tied weights, embedding, short vocabulary tile]

The weighted scores for all exception columns reduce to one projection of the initial residual.
-/
theorem compact (x e : I → D → F) (a : J → F) (slot : J → I) (v : I → F) :
    ∑ i, v i * ip (x i) (tied a slot e) =
      ∑ i, v i * ∑ j, a j * ip (x i) (e (slot j)) := by
  refine sum_congr rfl fun i _ => congrArg (v i * ·) ?_
  simp only [ip,tied,draw,mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by ring

def second (x : I → D → F) (owner : I → I) (s t v : I → F) (h : D → F)
    (i : I) (k : D) := s i*x i k+t i*x (owner i) k+v i*h k

/--
id: F1362
from: [I0204]
keywords: [Gram matrix, bilinear sumcheck, linear combination]

The short-tile claim, diagonal and owner products form one sum of pointwise products.
-/
theorem merge (x : I → D → F) (owner : I → I) (s t v : I → F) (h : D → F) :
    ∑ i, ip (x i) (second x owner s t v h i) =
      (∑ i, v i * ip (x i) h) + ∑ i, (s i*ip (x i) (x i)+t i*ip (x (owner i)) (x i)) := by
  simp only [ip,second,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun i _ => sum_congr rfl fun k _ => by ring

variable [DecidableEq I]
def scatter (slot : J → I) (a : J → F) (i : I) := ∑ j, if slot j = i then a j else 0

/--
id: F1363
from: [I0204, F0435]
keywords: [owner assignment, occurrence, scatter, projection]

Repeated owner and occurrence references move to their source rows by adding the weights.
-/
theorem transpose (slot : J → I) (a : J → F) (x : I → F) :
    (∑ j, a j*x (slot j)) = ∑ i, scatter slot a i*x i :=
  WeightBasis.repeated univ slot a x univ (by simp)

omit [Fintype D] in
/--
id: F1364
from: [I0204, F1363]
keywords: [terminal linear forms, transpose, time selector]

A projection of the second factor separates into one projected final table and one projected embedding table.
-/
theorem combine (x e : I → D → F) (owner : I → I) (slot : J → I)
    (s t v w : I → F) (a : J → F) (k : D) :
    draw w (second x owner s t v (tied a slot e)) k =
      draw (fun i => w i*s i + scatter owner (fun j => w j*t j) i) x k +
      draw (fun i => (∑ j, w j*v j)*scatter slot a i) e k := by
  have a₁ := transpose owner (fun j => w j*t j) (fun i => x i k)
  have a₂ := transpose slot a (fun i => e i k)
  simp only [draw,second,tied,mul_add,add_mul,sum_add_distrib,← mul_assoc]
  rw [← a₁,← sum_mul]
  simp only [mul_assoc, ← mul_sum]
  rw [a₂]

omit [DecidableEq I] in
/--
id: F1365
from: [I0204]
keywords: [Akita, shared point, residual projection, batching]

Two terminal values at the same channel point give one additive linear contribution on each of two existing residual tables.
-/
theorem collapse (x e : I → D → F) (w b c : I → F) (g : D → F) (r l : F) :
    r*ip (draw w x) g + l*(ip (draw b x) g + ip (draw c e) g) =
      ∑ i, ∑ k, (((r*w i+l*b i)*g k)*x i k+((l*c i)*g k)*e i k) := by
  simp only [ip,draw,sum_mul,mul_sum,← sum_add_distrib]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun k _ => by ring

/--
id: F1366
from: [I0204]
keywords: [error cancellation, independent coin, linear projection]

Two unequal ordered pairs can agree under at most one linear mixing coefficient.
-/
theorem noCross (a b c d : F) (bad : a ≠ b ∨ c ≠ d) (x y : F)
    (hx : a + x*c = b + x*d) (hy : a + y*c = b + y*d) : x = y := by
  have z : (x-y)*(c-d)=0 := by linear_combination hx - hy
  rcases mul_eq_zero.mp z with ok|ok
  · exact sub_eq_zero.mp ok
  · have e := sub_eq_zero.mp ok
    rw [e] at hx
    exact False.elim (bad.elim (fun h => h (add_right_cancel hx)) (fun h => h e))

/--
id: F1367
from: [I0204]
keywords: [binding order, adaptive message, cancellation]

An unfixed scalar can cancel a wrong second value for any revealed coefficient.
-/
theorem afterCoins (a b r : F) : ∃ u, u + r*a = b + r*(a+1) := by
  exact ⟨b+r,by ring⟩

end algebra
end Akita.FoldedCover
