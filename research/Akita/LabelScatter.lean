import Akita.DummyProduct
import Akita.OrdinalMarks

/-! I0753. Authenticate the two aggregate labels per site. A sparse
record has no semantic obligation by itself. -/
namespace Akita.LabelScatter
open Finset Suffix
noncomputable section
variable {B I J K F : Type*}

def site (e : B × B → F) (h : B → F) (x a b : B) := (e (x,a),h b)
def actual (e : B × B → F) (h : B → F) (s : Finset I) (g a b : I → B) :=
  s.val.map fun i => site e h (g i) (a i) (b i)
def expected (e : B × B → F) (h : B → F) (d : Multiset B) (u v : B → B) :=
  d.map fun x => site e h x (u x) (v x)
def good (s : Finset I) (g a b : I → B) (d : Multiset B) (u v : B → B) :=
  ∀ i ∈ s, g i ∈ d ∧ a i = u (g i) ∧ b i = v (g i)

/--
id: F5597
from: [I0753, F5592]
keywords: [label pair, actual aggregate, multiset, arbitrary coefficients]

Every site sees a true key and both of its labels. No assumption
on unique destinations or on the number of records is needed.
-/
theorem force (e : B × B → F) (h : B → F)
    (he : Function.Injective e) (hh : Function.Injective h)
    (s : Finset I) (g a b : I → B) (d : Multiset B) (u v : B → B)
    (eq : actual e h s g a b = expected e h d u v) : good s g a b d u v := by
  intro i hi
  have mem : site e h (g i) (a i) (b i) ∈ expected e h d u v := by
    rw [← eq]
    exact Multiset.mem_map.mpr ⟨i,hi,rfl⟩
  obtain ⟨x,hx,c⟩ := Multiset.mem_map.mp mem
  have l : (x,u x) = (g i,a i) := he (congrArg Prod.fst c)
  have r : v x = b i := hh (congrArg Prod.snd c)
  obtain rfl : x = g i := congrArg Prod.fst l
  exact ⟨hx,(congrArg Prod.snd l).symm,r.symm⟩

variable [Field F]

/--
id: F5598
from: [I0753, F5597, F2443]
keywords: [one joint draw, slope, pole, labelled product, degree]

The two coordinates of the actual pair have to be fixed before
both draws. The degree charge uses the larger bag size.
-/
theorem risk [Fintype F] [DecidableEq F] (e : B × B → F) (h : B → F)
    (he : Function.Injective e) (hh : Function.Injective h)
    (s : Finset I) (g a b : I → B) (d : Multiset B) (u v : B → B)
    (bad : ¬ good s g a b d u v) (ok : Finset (DummyProduct.Draw F))
    (test : ∀ z ∈ ok, DummyProduct.test (actual e h s g a b) z =
                    DummyProduct.test (expected e h d u v) z) :
    bound (Q F) (max s.card d.card) ok := by
  have ne := mt (force e h he hh s g a b d u v) bad
  simpa [actual,expected] using DummyProduct.once _ _ ne ok test

/--
id: F5599
from: [I0753, F5597, F2444]
keywords: [independent queries, two slopes, two poles, sparse label]

Two complete trials on the same fixed data square the conditional
exception fraction.
-/
theorem twice [Fintype F] [DecidableEq F] (e : B × B → F) (h : B → F)
    (he : Function.Injective e) (hh : Function.Injective h)
    (s : Finset I) (g a b : I → B) (d : Multiset B) (u v : B → B)
    (bad : ¬ good s g a b d u v)
    (ok : Finset (DummyProduct.Draw F × DummyProduct.Draw F))
    (test : ∀ z ∈ ok, ∀ x ∈ ({z.1,z.2} : Set (DummyProduct.Draw F)),
        DummyProduct.test (actual e h s g a b) x =
        DummyProduct.test (expected e h d u v) x) :
    bound (Q F * Q F) (max s.card d.card * max s.card d.card) ok := by
  have ne := mt (force e h he hh s g a b d u v) bad
  have result := DummyProduct.twice _ _ ne ok (fun z hz =>
    ⟨test z hz z.1 (by simp),test z hz z.2 (by simp)⟩)
  simpa [actual,expected] using result

variable [CommRing B]

def matrix (t : Finset J) (a : J → B) (l : J → I → B) (r : J → K → B)
    (i : I) (k : K) := ∑ j ∈ t, a j * l j i * r j k

/--
id: F5600
from: [I0753, F5590]
keywords: [bilinear contraction, base-field selector, rectangular scatter, sparse addresses]

Two selector reads per record suffice for a factored weight.
Boolean selectors are unnecessary. The selectors and labels
must define the same base-field matrix for every read.
-/
theorem contract (s : Finset I) (v : Finset K) (t : Finset J) (a : J → B)
    (l : J → I → B) (r : J → K → B) (e : B →+* F) (x : I → F) (y : K → F) :
    (∑ i ∈ s, ∑ k ∈ v, x i*y k*e (matrix t a l r i k)) =
      ∑ j ∈ t, e (a j) * (∑ i ∈ s, x i * e (l j i)) * ∑ k ∈ v, y k*e (r j k) := by
  simp only [matrix,map_sum,map_mul,mul_sum]
  calc
    _ = ∑ i ∈ s, ∑ j ∈ t, ∑ k ∈ v, x i*y k*(e (a j)*e (l j i)*e (r j k)) :=
      sum_congr rfl fun _ _ => sum_comm
    _ = _ := by
      rw [sum_comm]
      refine sum_congr rfl fun j _ => ?_
      simp only [sum_mul]
      rw [sum_comm]
      exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F5601
from: [I0753, F5600]
keywords: [pair of selectors, honest completeness, sparse support, zero sites]

One record per nonzero entry realizes the desired matrix.
Additional records at silent positions are harmless.
-/
theorem point [DecidableEq I] [DecidableEq K] (t : Finset (I × K))
    (a : I × K → B) (i : I) (k : K) (cover : a (i,k) ≠ 0 → (i,k) ∈ t) :
    matrix t a (fun j x => if j.1=x then 1 else 0)
      (fun j y => if j.2=y then 1 else 0) i k = a (i,k) := by
  have h (j : I × K) : a j * (if j.1=i then 1 else 0) * (if j.2=k then 1 else 0) =
      if j=(i,k) then a j else 0 := by
    by_cases x : j.1 = i <;> by_cases y : j.2 = k <;> simp [Prod.ext_iff,x,y]
  simp only [matrix,h,sum_ite_eq']
  split
  · rfl
  · exact (by_contra fun ne => ‹(i,k) ∉ t› (cover (Ne.symm ne)))

/--
id: F5602
from: [I0753, F5510, F5600]
keywords: [row intercept, value coefficient, predecessor, query block, linear uses]

With authenticated rows, value and label sums, all remaining
reads in the affine row expression contract separately.
-/
theorem affine (s : Finset J) (e f x y : J → F) (a b c d : F) :
    (∑ j ∈ s, (e j * (a*x j+b*x j*y j) + f j * (c*x j+d))) =
    a*(∑ j ∈ s, e j*x j) + b*(∑ j ∈ s, e j*x j*y j) +
      c*(∑ j ∈ s, f j*x j) + d*(∑ j ∈ s, f j) := by
  simp only [mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

end
end Akita.LabelScatter
