import Akita.PowerRound
import Akita.ProjectedFractions

/-! I0348. The two private power weights leave one projected
product per row and one guarded lookup of both digits. -/
namespace Akita.PowerRows
open Finset PowerRound SplitGaps Suffix
open ProjectedFractions (form project)
noncomputable section
variable {F I J : Type*} [Field F] {p W H h d : ℕ}

/--
id: F2429
from: [I0348, F2353, F2425, E02614]
keywords: [padded alphabet, denominator cap, virtual quotient, auxiliary bound]

Allow both digits in the same W-entry table. A cap on the true
row sum forces the tighter high bound after the integer lift. -/
theorem tighten [CharP F p] (nz : (W:F)≠0) (w : 0<W) (hd : d<W) (hh : h<W)
    (z : ℤ) (hz : 0<z) (cap : z≤(H:ℤ)*W) (small : z+(W:ℤ)*W ≤ (p:ℤ))
    (eq : upper W (z:F) d=h) : h<H := by
  have e := row nz w hd hh z hz small eq
  have b : combine W h d < H*W := by
    have a : (combine W h d:ℤ)<(H:ℤ)*W := by omega
    exact_mod_cast a
  have l := (split (H:=H) w _).1.mp b
  rwa [((split (H:=W) w 0).2.2.2 _ _ hd hh).2.1] at l

/--
id: F2430
from: [I0348, F2419, E02614]
keywords: [channel sum, repeated weights, row projection, independent channel mask]

The numerator read at any channel weights only needs the
total mask per row. A rank-one mask is unnecessary here. -/
theorem contract (s : Finset I) (c : Finset J) (B : I → J → F) (m : I → ℕ)
    (r u t g : F) :
    (∑ i ∈ s, ∑ j ∈ c, B i j*(r^(m i)+t*u^(m i)+g)) =
    (∑ i ∈ s, (∑ j ∈ c, B i j)*(r^(m i)+t*u^(m i))) + g*∑ i ∈ s, ∑ j ∈ c, B i j := by
  simp only [mul_sum,← sum_add_distrib,sum_mul]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  ring

def lo (r u y : F) (d : ℕ) := r^d+y*u^d
def hi (r u t y : F) (W h : ℕ) := y*(r^W)^h+t*(u^W)^h

def diagonal (s : Finset I) (B : I → F) (d h : I → ℕ) (W : ℕ) (r u t : F) :=
  ∑ i ∈ s, B i*(r^(combine W (h i) (d i))+t*u^(combine W (h i) (d i)))

def leftCross (s : Finset I) (B : I → F) (d h : I → ℕ) (W : ℕ) (r u t : F) :=
  ∑ i ∈ s, B i*(r^(d i)*(t*(u^W)^(h i)))

def rightCross (s : Finset I) (B : I → F) (d h : I → ℕ) (W : ℕ) (r u : F) :=
  ∑ i ∈ s, B i*(u^(d i)*(r^W)^(h i))

/--
id: F2431
from: [I0348, F2005, F2423, E02614]
keywords: [rank one projection, digit powers, product sumcheck, cross totals]

The desired row scalar is the middle coefficient. Public row
weights can be placed entirely on the low operand. -/
theorem merge (s : Finset I) (B : I → F) (d h : I → ℕ) (W : ℕ) (r u t y : F) :
    (∑ i ∈ s, (B i*lo r u y (d i))*hi r u t y W (h i)) =
    form (leftCross s B d h W r u t,diagonal s B d h W r u t,rightCross s B d h W r u) y := by
  have a := ProjectedFractions.combine s B (fun i => r^(d i)) (fun i => t*(u^W)^(h i))
    (fun i => u^(d i)) (fun i => (r^W)^(h i)) y
  simp only [form,leftCross,diagonal,rightCross,lo,hi,powers,mul_assoc]
  simp only [mul_assoc] at a
  convert a using 2
  · ring
  · congr 2
    exact sum_congr rfl fun i _ => by ring

/--
id: F2432
from: [I0348, F2006, F2431, E02614]
keywords: [bad power read, fresh projection, degree two, adaptive cross totals]

Once all three claims are fixed, incorrect power weights pass
at most two projections, even with arbitrary cross totals. -/
theorem risk [Fintype F] [DecidableEq F] (s : Finset I) (B : I → F)
    (d h : I → ℕ) (W : ℕ) (r u t P T R : F)
    (bad : T≠diagonal s B d h W r u t) (a : Finset F)
    (ok : ∀ y ∈ a, form (P,T,R) y=∑ i ∈ s, (B i*lo r u y (d i))*hi r u t y W (h i)) :
    bound (Q F) 2 a := by
  refine project (P-leftCross s B d h W r u t, T-diagonal s B d h W r u t,
    R-rightCross s B d h W r u) (.inr (sub_ne_zero.mpr bad)) a ?_
  intro y hy
  have e := (ok y hy).trans (merge ..)
  simp only [form] at e ⊢
  linear_combination e

def key (d h : I → ℕ) (a : Bool × I) := if a.1 then h a.2 else d a.2
def mask (b : Bool) (w : I → F) (a : Bool × I) := if a.1=b then w a.2 else 0

/--
id: F2433
from: [I0348, F1964, F2422, F2431, E02614]
keywords: [zero extension, common digit table, low parity, high power, cross terms]

The two product endpoints and parity are ordinary directions
on one disjoint occurrence domain with one common alphabet. -/
theorem restrict (s : Finset I) (d h : I → ℕ) (f : ℕ → F) (w : I → F) (b : Bool) :
    (∑ a ∈ (univ ×ˢ s), f (key d h a)*mask b w a) =
    ∑ i ∈ s, f (if b then h i else d i)*w i := by
  cases b <;> simp [sum_product,key,mask]

/--
id: F2434
from: [I0348, F1966, F2433, E02614]
keywords: [unit direction, small alphabet, repeated digits, guard count]

Use a single guard for both directions on two keys per row. -/
theorem guard (s : Finset I) (d h : I → ℕ) (W : ℕ) :
    (univ (α:=Bool) ×ˢ s).card=2*s.card ∧
    ((∀ a ∈ (univ ×ˢ s), key d h a<W) ↔ ∀ i ∈ s, d i<W ∧ h i<W) := by
  simp only [card_product,card_univ,Fintype.card_bool,mem_product,mem_univ,true_and]
  exact ⟨fun ok i hi => ⟨ok (false,i) hi,ok (true,i) hi⟩,by
    rintro h ⟨b,i⟩ hi
    cases b
    · exact (h i hi).1
    · exact (h i hi).2⟩

end
end Akita.PowerRows
