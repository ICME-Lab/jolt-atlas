import Akita.PackedForest
import Akita.ProductLeaves
import Akita.Multiplicities
import Akita.GateFold
import Akita.Suffix

/-! I0175. Project the individual roots before starting the weighted
rounds. A histogram boundary separates shifts even at the last layer. -/
namespace Akita.MultipleRoots
open Finset LowProjection RowCheck QuotientReads
local notation "ev" => QuotientReads.bind
variable {F I J : Type*} [Field F] {n : ℕ}

section Roots
open MvPolynomial Fintype
noncomputable def high (e : Row n → F) : MvPolynomial (Fin n) F :=
  ∑ i, C (e i) * ∏ k, if i k then X k else 1-X k

/--
id: F0976
from: [I0175, F0171, F0231]
keywords: [Schwartz-Zippel, multilinear evaluation, ordered product roots, interactive soundness]

A false ordered list of 2^n roots or count planes is missed at most n/|S| of the time at the fresh high point. The roots are fixed before all n draws.
-/
theorem rootRisk [DecidableEq F] (e : Row n → F) (j : Row n) (bad : e j ≠ 0) (S : Finset F) :
    #{r ∈ piFinset (fun _ : Fin n => S) | ∑ i, e i * eqWeight r i = 0} /
      (#S ^ n : ℚ≥0) ≤ (n : ℚ≥0) / #S := by
  have form (x : Fin n → F) : eval x (high e) = ∑ i, e i * eqWeight x i := by
    simp only [high,eqWeight,map_sum,map_mul,map_prod,eval_C,apply_ite (eval x),
      eval_X,map_sub,map_one]
  have ne : high e ≠ 0 := by
    intro z
    have b := form (fun k => if j k then 1 else 0)
    simp only [z,map_zero,corner] at b
    exact bad (by simpa using b.symm)
  have deg : (high e).totalDegree ≤ n := by
    refine (totalDegree_finset_sum _ _).trans (Finset.sup_le fun i _ => ?_)
    refine (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C,zero_add]
    refine (totalDegree_finset_prod _ _).trans ?_
    calc
      _ ≤ ∑ _ : Fin n, 1 := by
        refine sum_le_sum fun k _ => ?_
        split
        · simp
        · exact (totalDegree_sub _ _).trans (by simp)
      _ = _ := by simp
  have h := schwartz_zippel_totalDegree ne S
  simp only [form] at h
  exact h.trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr deg) (by positivity))

end Roots

/--
id: F0977
from: [I0175]
keywords: [counterexample, histogram permutation, product roots]

Multiplying adjacent roots cannot bind which histogram contained which product.
-/
theorem exchange :
    let l : ℚ := 5
    let r : ℚ := 7
    l*r = r*l ∧ ∀ x : ℚ, mix x l r = mix x r l → x = 1/2 := by
  dsimp only [mix]
  constructor
  · ring
  · intro x h
    linarith

/--
id: F0978
from: [I0175, F0406]
keywords: [weighted interpolation, endpoint reuse, equality projection]

Interpolate the odd and even sublists first to recover the two endpoints of the first transmitted quadratic.
-/
theorem endpoints (s : Finset I) (w l r : I → F) (x : F) :
    (∑ i ∈ s, w i * mix x (l i) (r i)) =
    mix x (∑ i ∈ s, w i * l i) (∑ i ∈ s, w i * r i) := by
  exact commute s w l r x

/--
id: F0979
from: [I0175, F0890]
keywords: [grand product, histogram, dummy powers, degree bound]

Check the unmodified product of one fixed false histogram after the dummy powers cancel. The degree uses that histogram alone.
-/
theorem component (a b : I → Polynomial F) (j : I) (k bound : ℕ)
    (ha : (a j).natDegree ≤ bound) (hb : (b j).natDegree ≤ bound)
    (bad : a j ≠ b j) (zs : Finset F)
    (nz : ∀ z ∈ zs, z ≠ 0)
    (ok : ∀ z ∈ zs, (a j).eval z * z^k = (b j).eval z * z^k) :
    zs.card ≤ bound :=
  Multiplicities.risk _ _ _ _ ha hb bad zs nz ok

open TreeEndpoints WeightedRound
open ProductLeaves (bend delta mixed)

/--
id: F0980
from: [I0175, F0734]
keywords: [weighted update, high coordinate, sumcheck]

An update on the projected parent, slope and curvature is the projection of the individual updates, for arbitrary common weights.
-/
theorem mergeUpdate (s : Finset I) (w old d k : I → F) (x t : F) :
    update x (∑ i ∈ s, w i * old i) (∑ i ∈ s, w i * d i) (∑ i ∈ s, w i * k i) t =
    ∑ i ∈ s, w i * update x (old i) (d i) (k i) t := by
  unfold update
  rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F0981
from: [I0175, F0720, F0835, F0978, F0980]
keywords: [two rounds, separate shifts, mixed moments, 16-bit words]

In a joined call, each shifted block contributes its own nine low-word moments. High weights combine them before the two new low coordinates are drawn.
-/
theorem finish (s : Finset I) (w z : I → F) (a b c d : I → F × F) (x y r t : F) :
    let u i := mix y (ProductLeaves.prod (z i) (a i)) (ProductLeaves.prod (z i) (c i))
    let v i := mix y (ProductLeaves.prod (z i) (b i)) (ProductLeaves.prod (z i) (d i))
    let p := update x (∑ i ∈ s, w i * ((1-x)*u i+x*v i)) (∑ i ∈ s, w i * (v i-u i))
      (mix y (∑ i ∈ s, w i * bend (a i) (b i)) (∑ i ∈ s, w i * bend (c i) (d i))) r
    update y p
      (quad r (∑ i ∈ s, w i * delta (z i) (a i) (c i)) (∑ i ∈ s, w i * delta (z i) (b i) (d i))
        (∑ i ∈ s, w i * (bend (c i) (d i) - bend (a i) (b i))))
      (quad r (∑ i ∈ s, w i * bend (a i) (c i)) (∑ i ∈ s, w i * bend (b i) (d i))
        (∑ i ∈ s, w i * mixed (a i) (b i) (c i) (d i))) t =
    ∑ i ∈ s, w i * ProductLeaves.prod (z i) (line t (line r (a i) (b i)) (line r (c i) (d i))) := by
  dsimp only
  rw [← endpoints, ← accumulate, ← accumulate, mergeUpdate, mergeUpdate]
  exact sum_congr rfl fun i _ => congrArg (w i * ·) (ProductLeaves.finish (z i) x y r t (a i) (b i) (c i) (d i))

/--
id: F0982
from: [I0175, F0836]
keywords: [local shift, factor recovery, weighted sum]

After both rounds, restore the two factors with the local shift. The high coordinates have not been bound yet.
-/
theorem restore (z a b c d : I → F) (r t : F) (i : I) :
    mix t (mix r (z i - a i) (z i - b i)) (mix r (z i - c i) (z i - d i)) =
    z i - ((1-r)*(1-t)*a i + r*(1-t)*b i + (1-r)*t*c i + r*t*d i) :=
  ProductLeaves.restore _ _ _ _ _ _ _

/--
id: F0983
from: [I0175, F0832]
keywords: [counterexample, different shifts, slope, pointwise multiplication]

Projecting shifts separately from the word sums in a second slope loses their row pairing.
-/
theorem wrongSlope :
    let l : ℚ × ℚ := (0,0)
    let r : ℚ × ℚ := (1,0)
    mix (1/2) (delta 3 l l) (delta 5 l r) ≠
      mix (1/2) (delta 4 l l) (delta 4 l r) := by
  norm_num [mix, delta]

/--
id: F0984
from: [I0175, F0784]
keywords: [local call, partial fold, constant table]

A shift constant on one call survives arbitrary bindings on that call, without a nonzero weight assumption.
-/
theorem localShift (z : ℕ → F) (xs : List F) (k : ℕ) (a : F)
    (h : ∀ i < 2^xs.length, z (2^xs.length*k+i) = a) :
    ev xs z k = a := by
  have c : ev xs (fun _ => a) k = a := by
    clear h
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      rw [QuotientReads.bind]
      simpa only [mix, sub_self, mul_zero, add_zero] using ih
  refine Eq.trans ?_ c
  rw [dense, dense]
  refine sum_congr rfl fun i hi => ?_
  rw [h i (mem_range.mp hi)]

/--
id: F0985
from: [I0175, F0922, F0924, F0984]
keywords: [high address, multiple shifts, terminal read, dyadic partition]

The verifier can subtract all the high-addressed shifts from the single leaf evaluation before issuing its original local queries.
-/
theorem read (z a : ℕ → F) (x : List F) (cs : List (PackedForest.Call F))
    (ok : PackedForest.layout x 0 cs) (u : PackedForest.Call F → F)
    (h : ∀ c ∈ cs, ∀ i < 2^c.lo.length, z (2^c.lo.length*c.index+i) = u c) :
    ev x (fun i => z i - a i) 0 =
      (cs.map (fun c => weight c.hi c.index * u c)).sum - (cs.map (PackedForest.read a)).sum := by
  have hz : ev x z 0 = (cs.map (fun c => weight c.hi c.index * u c)).sum := by
    rw [PackedForest.stitch z x cs ok]
    apply congrArg List.sum
    exact List.map_congr_left fun c hc => congrArg (weight c.hi c.index * ·) (localShift z _ _ _ (h c hc))
  have b := PackedForest.affine z a 1 0 x 0
  simpa only [one_mul, add_zero, hz, PackedForest.stitch a x cs ok] using b

/--
id: F0986
from: [I0175]
keywords: [multiplicity panel, shared target, count bit, table projection]

The same scalar multiplies all pieces of the joined table read. All other row constraints retain their independent coefficients.
-/
theorem table (s : Finset I) (w z a rest : I → F) (v α : F) :
    (∑ i ∈ s, (α * w i * a i + rest i)) - α * ((∑ i ∈ s, w i * z i) - v) =
      (∑ i ∈ s, rest i) + α * (v - ∑ i ∈ s, w i * (z i - a i)) := by
  simp only [sum_add_distrib, mul_sub, sum_sub_distrib, mul_sum, mul_assoc]
  ring

/--
id: F0987
from: [I0175, F0757]
keywords: [interactive error, table mixture, count consistency]

Fixing the rest of the row constraint first leaves a one-field-unit bound for an incorrect joined table read.
-/
theorem tableRisk [Fintype F] [DecidableEq F] (rest v want : F) (bad : v ≠ want)
    (accepted : Finset F) (ok : ∀ α ∈ accepted, rest + α*(v - want) = 0) :
    Suffix.bound (Suffix.Q F) 1 accepted := by
  refine PairedTrees.twoClaims rest (v-want) 0 0 (Or.inr (sub_ne_zero.mpr bad)) accepted ?_
  exact fun α h => by simpa using ok α h

/--
id: F0988
from: [I0175]
keywords: [counterexample, late binding, challenge order]

For a single known mixing coefficient, two unequal count values can conceal one another. The count arrays must be fixed first.
-/
theorem early (a b u : F) :
    (a+u) + u*(b-1) = a + u*b ∧ b-1 ≠ b := by
  constructor
  · ring
  · simp

def joined (k n : ℕ) := 2^k + ∑ d ∈ Ico k n, (2*d+1)

/--
id: F0989
from: [I0175, F0932]
keywords: [GKR, weighted sumcheck, multiple roots, field count]

Starting at depth k≥1 drops the earlier weighted rounds. Each remaining depth d sends 2d−1 round elements and two children.
-/
theorem length (k n : ℕ) (hk : 1 ≤ k) (h : k ≤ n) :
    joined k n + k^2 = 2^k+n^2 ∧ ∀ d ∈ Ico k n, 2*d-1+2 = 2*d+1 := by
  have f (m : ℕ) : (∑ d ∈ range m, (2*d+1)) = m^2 := by
    induction m with
    | zero => simp
    | succ m ih => rw [sum_range_succ, ih]; ring
  constructor
  · have j := sum_range_add_sum_Ico (fun d => 2*d+1) h
    rw [f, f] at j
    unfold joined
    rw [add_assoc, add_comm _ (k^2)]
    exact congrArg (2^k + ·) j
  · intro d hd
    have := (mem_Ico.mp hd).1
    omega

/--
id: F0990
from: [I0175, F0932, F0989]
keywords: [Qwen3-0.6B, short trees, count panel, proof size, workspace]

At 1,024 rows the 16 short calls and four count tables lose exactly this many bytes before PCS length changes. The largest new extent fits the old workspace.
-/
theorem cost :
    let s := PackedForest.fields 1
    let small := 4 * (s 25 + s 22 + s 21 + s 20)
    let reduced := 2 * joined 1 26 + joined 2 24 + joined 2 23 + joined 2 22
    small = 7832 ∧ reduced = 2943 ∧
    4 * joined 5 21 = 1792 ∧ joined 7 23 = 608 ∧
    (small + 4 * joined 5 21 - reduced - joined 7 23)*16 = 97168 ∧
    (4 * (2^25+2^22+2^21+2^20+2^21) : ℕ) = 2*2^26+2^24+2^23+2^22+2^23 := by
  decide

end Akita.MultipleRoots
