import Akita.RadixBarrier

/-! I0700. The first word can be partitioned in any order.
Unused digits are available for the compensation. -/
namespace Akita.RadixLayout
open RadixPrice RadixBarrier StripBits

def uses (n r : ℕ) (xs : List ℕ) :=
  ∃ u k : List ℕ, ∃ w : ℕ, w≤2 ∧ u.sum+k.sum=n ∧ u.length+k.length≤r+1 ∧
    xs.Perm (u++List.replicate w 1)

def fits (n : ℕ) (p q t : ℤ) (xs : List ℕ) :=
  xs.sum≤14 ∧ q≤2^xs.sum ∧ q ∣ 1+p*t ∧
  16385+price q t 0 xs+|mid q (t*StripGrid.jump xs.sum p q)| ≤ q*2^(n+2-xs.sum)

/--
id: F5020
from: [I0699, I0700, F5013, E04959, E04964, E04966, E04968]
keywords: [fixed digit functions, implicit digit, arbitrary permutation, compensation]

A word wider than the active residue needs at least one idle
block. At most r blocks from that word and the two extra bits
can contribute to the residue, even allowing zero-width blocks.
-/
theorem counts (n r : ℕ) (xs : List ℕ) (small : xs.sum<n) (u : uses n r xs) :
    xs.length≤r+2 ∧ wide xs≤r := by
  have perm {x y : List ℕ} (p : x.Perm y) : wide x=wide y := by
    induction p with
    | nil => rfl
    | cons _ _ ih => simp only [wide,ih]
    | swap => simp only [wide]; omega
    | trans _ _ l g => exact l.trans g
  have cap (u : List ℕ) (w : ℕ) : wide (u++List.replicate w 1)≤u.length := by
    induction u with
    | nil =>
      simp only [List.nil_append,List.length_nil]
      induction w with
      | zero => decide
      | succ w ih => simp only [List.replicate_succ,wide,if_true,zero_add]; exact ih
    | cons j u ih =>
      simp only [List.cons_append,wide,List.length_cons]
      split <;> omega
  obtain ⟨ys,k,w,hw,sz,len,order⟩ := u
  have l := order.length_eq
  rw [List.length_append,List.length_replicate] at l
  have s := order.sum_eq
  rw [List.sum_append] at s
  have kn : 0<k.length := by
    cases k with
    | nil => rw [List.sum_nil] at sz; omega
    | cons => simp
  rw [perm order]
  have := cap ys w
  omega

/--
id: F5021
from: [I0697, I0700, F4937, F5011, E04964, E04967]
keywords: [inverse choice, centered representative, shift invariance, digit price]

Every choice of negative inverse gives the same centered
step at every stride and hence the same positional prices.
-/
theorem invariant (p q s t : ℤ) (hq : 0<q) (hs : q ∣ 1+p*s) (ht : q ∣ 1+p*t) :
    (∀ x, mid q (s*x)=mid q (t*x)) ∧
    ∀ xs i, price q s i xs=price q t i xs := by
  obtain ⟨j,sj⟩ := hs
  obtain ⟨k,tk⟩ := ht
  have d : s-t=q*(s*k-t*j) := by linear_combination s*tk-t*sj
  have h (x : ℤ) : mid q (s*x)=mid q (t*x) := by
    unfold mid RadiusCrossing.rn
    rw [show s*x+q/2=t*x+q/2+q*((s*k-t*j)*x) by linear_combination x*d,
      Int.add_mul_ediv_left _ _ hq.ne']
    linear_combination x*d
  refine ⟨h,?_⟩
  intro xs i
  induction xs generalizing i with
  | nil => rfl
  | cons d xs ih =>
    simp only [price,cost,step,h,ih]

/--
id: F5022
from: [I0697, I0699, I0700, F5016, F5019, F5020, F5021, E04966, E04968]
keywords: [shared functions, column lower bound, positional layout, signed stride]

One representative requires four additional first-word returns
at sixteen bits and eight at fifteen bits under the same span
test. Each plan may choose its own partition and permutation.
-/
theorem minimum (r : ℕ) (t : ℤ) (xs : List ℕ) :
    (uses 16 r xs → fits 16 a b t xs → 4≤r) ∧
    (uses 15 r xs → fits 15 a b t xs → 8≤r) := by
  have need (n : ℕ) (f : fits n a b t xs) :
      xs.sum=14 ∧ 16385+price b v 0 xs+|mid b (v*StripGrid.jump 14 a b)|≤
        b*2^(n+2-14) := by
    obtain ⟨hi,lo,unit,room⟩ := f
    have eq : xs.sum=14 := by
      by_contra bad
      have := pow_le_pow_right₀ (by decide : (1:ℤ)≤2) (show xs.sum≤13 by omega)
      norm_num [b] at this lo
      omega
    obtain ⟨stride,pay⟩ := invariant a b t v (by decide) unit (by decide)
    rw [eq,stride,pay] at room
    exact ⟨eq,room⟩
  constructor
  · intro u f
    obtain ⟨sz,room⟩ := need 16 f
    obtain ⟨len,cap⟩ := counts 16 r xs (by omega) u
    by_contra! bad
    have bound := RadixBarrier.first xs sz (by omega) (by omega)
    change _ ≤ b*16 at room
    linarith only [room,bound,abs_nonneg (mid b (v*StripGrid.jump 14 a b))]
  · intro u f
    obtain ⟨sz,room⟩ := need 15 f
    have len := (counts 15 r xs (by omega) u).1
    by_contra! bad
    have bound := RadixBarrier.second xs sz (by omega)
    change _ ≤ b*8 at room
    linarith only [room,bound]

end Akita.RadixLayout
