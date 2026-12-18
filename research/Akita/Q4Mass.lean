import Akita.Q4Head
import Akita.CenteredMass
import Akita.MassIsolation

/-! I0783. An accepted gap is a true integer address. The semantic
shift exists on a nonempty row even outside the 17-bit proof format. -/
namespace Akita.Q4Mass
open Finset Q4Digits Q4Head SquaredRadius SharedDivisor
open MassIsolation (mass)
noncomputable section

structure Table where
  w : ℤ → ℤ
  dec : Antitone w
  limits : ∀ g, 0≤w g ∧ w g≤4097
  bad : w (-1)=4097
  tail : ∀ g, 17230≤g → w g=0

abbrev Time (n : ℕ) := Fin (n+1)
variable {n : ℕ}
def Crossing (r : Table) (s : Time n → ℤ) (t : ℤ) :=
  mass r.w s t≤4096 ∧ 4096<mass r.w s (t-1)

/--
id: F5866
from: [I0783, F3797, O0417]
keywords: [mass threshold, absolute shift, causal prefix, nonempty, existence]

The absolute shift lies between the maximum score and that
score plus 17230. No bounded score or depth assumption is needed.
-/
theorem existsShift (r : Table) (s : Time n → ℤ) :
    ∃ t, Crossing r s t ∧ (∀ j, s j≤t) ∧ ∃ j, t≤s j+17230 := by
  classical
  obtain ⟨i,_,m⟩ := exists_max_image univ s univ_nonempty
  have endpt : mass r.w s (s i+↑(17230:ℕ))≤4096 := by
    have h (j : Time n) : r.w (s i+↑(17230:ℕ)-s j)=0 :=
      r.tail _ (by have := m j (mem_univ _); omega)
    simp only [mass,h,sum_const_zero]
    decide
  have ex : ∃ k : ℕ, mass r.w s (s i+k)≤4096 := ⟨17230,endpt⟩
  have top := Nat.find_min' ex endpt
  refine ⟨s i+↑(Nat.find ex),⟨Nat.find_spec ex,?_⟩,?_,i,by omega⟩
  · by_cases h : Nat.find ex=0
    · rw [h,Nat.cast_zero,add_zero]
      have k : r.w (s i-1-s i)≤mass r.w s (s i-1) :=
        single_le_sum (f:=fun j => r.w (s i-1-s j)) (fun _ _ => (r.limits _).1) (mem_univ i)
      rw [show s i-1-s i= -1 by ring,r.bad] at k
      omega
    · have k := Nat.find_min ex (show Nat.find ex-1<Nat.find ex by omega)
      rw [Nat.cast_sub (by omega : 1≤Nat.find ex),Nat.cast_one,← add_sub_assoc] at k
      exact lt_of_not_ge k
  · intro j
    have := m j (mem_univ j)
    omega

def shift (r : Table) (s : Time n → ℤ) := Classical.choose (existsShift r s)
def piece (r : Table) (s : Time n → ℤ) (j : Time n) := r.w (shift r s-s j)
def last (n : ℕ) : Time n := ⟨n,by omega⟩
def fill (r : Table) (s : Time n → ℤ) (j : Time n) :=
  piece r s j+if j=last n then 4096-∑ k, piece r s k else 0

def Address (r : Table) (key u v : Z) :=
  ∃ g, low 131072 g ∧ (g:Z)=key ∧ u=(r.w g:Z) ∧ v=(r.w (g-1):Z)

def RowTest (r : Table) (s : Time n → ℤ) (u : Time n → Z) :=
  ∃ (l h a b : ℤ) (v : Time n → Z),
    low B l ∧ low B h ∧ low B a ∧ low B b ∧
    (∀ j, Address r ((l+B*h-2^31-s j:ℤ):Z) (u j) (v j)) ∧
    (∑ j, u j)=((4096-a:ℤ):Z) ∧ (∑ j, v j)=((4097+b:ℤ):Z)

/--
id: F5867
from: [I0783, E05524, F0058, F5865]
keywords: [signed score, gap, sentinel, integer lift, absolute shift]

Even a maximally misaligned pair of signed words has a dot
small enough to lift the biased shift against a marked key.
-/
theorem address (r : Table) (q k : Head) (l h : ℤ) (u v : Z)
    (x : ∀ i, |q i|≤32768) (y : ∀ i, |k i|≤32768)
    (lo : low B l) (hi : low B h)
    (e : Address r ((l+B*h-2^31-dot q k:ℤ):Z) u v) :
    let t := l+B*h-2^31
    low 131072 (t-dot q k) ∧ u=(r.w (t-dot q k):Z) ∧ v=(r.w (t-1-dot q k):Z) := by
  have m : |dot q k|≤2^37 := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    refine le_trans (b:=∑ _ : J, (32768:ℤ)*32768) (sum_le_sum ?_) (by norm_num [J])
    intro i _
    rw [abs_mul]
    exact mul_le_mul (x i) (y i) (abs_nonneg _) (by decide)
  obtain ⟨g,hg,f,d,b⟩ := e
  have eq := Parity.no_wrap (M:=2^38) (by unfold low at hg; rw [abs_le]; omega)
    (by unfold low B at lo hi; unfold B; rw [abs_le] at m ⊢; omega) (by decide) f
  subst g
  refine ⟨hg,d,?_⟩
  rw [b]
  congr 2
  ring

/--
id: F5868
from: [I0783, F2957, F4134, F5866, F5867]
keywords: [shift, common mass, causal scores, predecessor, gap coverage, two slacks]

Two checked sums determine every current mass, even at a flat
part of the table. Width bounds are needed only for the sum lift.
-/
theorem recover (r : Table) (q : Head) (k : Time n → Head) (u : Time n → Z)
    (hn : n<1024) (x : ∀ i, |q i|≤32768) (y : ∀ j i, |k j i|≤32768)
    (e : RowTest r (fun j => dot q (k j)) u) :
    ∀ j, u j=(piece r (fun t => dot q (k t)) j:Z) := by
  obtain ⟨l,h,a,b,v,lo,hi,p,d,c,f,g⟩ := e
  let t := l+B*h-2^31
  let s := fun j => dot q (k j)
  have z (j : Time n) := (address r q (k j) l h _ _ x (y j) lo hi (c j)).2
  have first : ((mass r.w s t):Z)=((4096-a:ℤ):Z) := by
    unfold mass
    rw [Int.cast_sum,← f]
    exact sum_congr rfl fun j _ => (z j).1.symm
  have second : ((mass r.w s (t-1)):Z)=((4097+b:ℤ):Z) := by
    unfold mass
    rw [Int.cast_sum,← g]
    exact sum_congr rfl fun j _ => (z j).2.symm
  have w := CenteredMass.recover (fun j => r.w (t-s j)) (fun j => r.w (t-1-s j))
    a b (by rw [Fintype.card_fin]; omega) (fun _ => r.limits _) (fun _ => r.limits _)
    p d first second
  have ant : Antitone (mass r.w s) :=
    fun _ _ a => sum_le_sum fun j _ => r.dec (sub_le_sub a (le_refl (s j)))
  have ref : Crossing r s (shift r s) := (Classical.choose_spec (existsShift r s)).1
  have eq := CommonMass.first _ ant 4096 t (shift r s) w.2.2 ref
  intro j
  change u j=(r.w (shift r s-s j):Z)
  rw [← eq]
  exact (z j).1

/--
id: F5869
from: [I0783, F4135, F5866]
keywords: [diagonal fill, centered Value, causal mass, exact integer update]

Filling the deficit at the current position gives a nonnegative
total of 4096 and the centered expression used by the lookup.
-/
theorem diagonal (r : Table) (s v : Time n → ℤ) :
    (∀ i, 0≤fill r s i) ∧ (∑ i, fill r s i)=4096 ∧
    (∑ i, fill r s i*v i)=4096*v (last n)+∑ i, piece r s i*(v i-v (last n)) := by
  have pass : (∑ j, piece r s j)≤4096 := (Classical.choose_spec (existsShift r s)).1.1
  refine ⟨fun i => add_nonneg (r.limits _).1 ?_,?_,?_⟩
  · split <;> omega
  · simp [fill,sum_add_distrib]
  · rw [← CenteredMass.diagonal]
    simp [fill,add_mul,sum_add_distrib,ite_mul]

end
end Akita.Q4Mass
