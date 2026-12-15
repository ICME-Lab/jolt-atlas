import Akita.DiagonalRouter

/-! I0280. Integer lifts let us change which quadratics are necessary.
All field keys are tested on the Boolean table before interpolation. -/
namespace Akita.FourRouter
open Finset RoundTie RouterRanges
noncomputable section

def key (x : ZMod P) := ∃ a : ℤ, small a ∧ (a : ZMod P) = x
def word (x : ℤ) := -32768 ≤ x ∧ x < 32768
def bounded (s : ℤ) := -16376 ≤ s ∧ s ≤ 16383
variable {R : Type*} [CommRing R]

/--
id: F1898
from: [I0280, F0058, F1671, E02301]
keywords: [saturation, complementarity, nonnegative integer, clamp]

After lifting the two virtual distances, a single equality forces a
clamp. The modulus bound is explicit and works at other widths. -/
theorem complement {q : ℕ} (C B k a b : ℤ) (hc : 0 < C) (hk : -C ≤ k ∧ k ≤ C)
    (ha : 0 ≤ a ∧ a ≤ B) (hb : 0 ≤ b ∧ b ≤ B) (size : 16*C*B < (q : ℤ))
    (e : ((4*(C*(a+b)-k*(a-b)) : ℤ) : ZMod q) = 0) :
    k = min C (max (-C) (k+a-b)) ∧ a+b = |k+a-b-k| := by
  have a0 : 0 ≤ (C-k)*a := mul_nonneg (by omega) ha.1
  have b0 : 0 ≤ (C+k)*b := mul_nonneg (by omega) hb.1
  have a1 := mul_le_mul_of_nonneg_left ha.2 (show 0 ≤ C-k by omega)
  have b1 := mul_le_mul_of_nonneg_left hb.2 (show 0 ≤ C+k by omega)
  have eq : 4*(C*(a+b)-k*(a-b)) = 0 := by
    apply Parity.no_wrap (p:=q) (M:=8*C*B)
    · rw [abs_le]
      constructor <;> nlinarith
    · rw [abs_zero]
      exact mul_nonneg (by omega) (by omega)
    · linarith
    · simpa only [Int.cast_zero] using e
  have x : (C-k)*a=0 := by nlinarith
  have y : (C+k)*b=0 := by nlinarith
  rw [abs_eq_max_neg]
  rcases mul_eq_zero.mp x with h|h <;> rcases mul_eq_zero.mp y with g|g <;> omega

/--
id: F1899
from: [I0280, F1670]
keywords: [paired range, short integer, lift]

Complementary keys certify their shared value with no independent
range promise on a polynomial coefficient. -/
theorem interval (x : ZMod P) (l r : ℤ) (h : small (r-l))
    (a : key (x-l)) (b : key (r-x)) :
    ∃ i : ℤ, l ≤ i ∧ i ≤ r ∧ (i : ZMod P) = x := by
  obtain ⟨u,hu,eu⟩ := a
  obtain ⟨v,hv,ev⟩ := b
  obtain ⟨_,m,n⟩ := RouterRanges.pair u v _ hu hv h (by push_cast; rw [eu,ev]; ring)
  exact ⟨u+l,by omega,by omega,by push_cast; rw [eu]; ring⟩

/--
id: F1900
from: [I0280, F0058, F1898, F1899, E02304]
keywords: [virtual lookup, diagonal square, signed quotient, clip]

The four identities defining k,l and the two distances can be
enforced by substitution. Seven accepted keys recover the full
preclamp quotient, low bits, score and raw word. -/
theorem recover (y z s k l a b : ZMod P)
    (hz : z=y-2*k) (hl : l=s-8*k) (hu : y=k+a-b)
    (hd : y^2-z^2=8188*(a+b))
    (ka : key (k-(-2047 : ℤ))) (kb : key ((2047 : ℤ)-k))
    (la : key (l-(0 : ℤ))) (lb : key ((7 : ℤ)-l))
    (pa : key a) (pb : key b) (hy : key (2*(y+32768))) :
    ∃ i j : ℤ, word i ∧ 0 ≤ j ∧ j ≤ 7 ∧ (i : ZMod P)=y ∧ (j : ZMod P)=l ∧
      (sat i : ZMod P)=k ∧ ((8*sat i+j : ℤ) : ZMod P)=s ∧
      ((8*i+j : ℤ) : ZMod P)=8*(y-k)+s := by
  obtain ⟨m,m0,m1,em⟩ := interval k (-2047) 2047 (by unfold small; decide) ka kb
  obtain ⟨j,j0,j1,ej⟩ := interval l 0 7 (by unfold small; decide) la lb
  obtain ⟨u,hu',eu⟩ := pa
  obtain ⟨v,hv',ev⟩ := pb
  obtain ⟨t,ht,et⟩ := hy
  unfold small at hu' hv' ht
  let i := m+u-v
  have ei : (i : ZMod P)=y := by dsimp [i]; push_cast; rw [em,eu,ev,hu]
  have e : 2*(i+32768) = t := by
    apply Parity.no_wrap (p:=P) (M:=400000)
    · dsimp [i]; rw [abs_le]; omega
    · rw [abs_le]; omega
    · decide
    · push_cast; rw [ei,et]
  have ce : ((4*(2047*(u+v)-m*(u-v)) : ℤ) : ZMod P)=0 := by
    push_cast
    rw [em,eu,ev]
    rw [hz,hu] at hd
    linear_combination -hd
  have ek : (sat i : ZMod P)=k := by
    have c := complement (q:=P) 2047 131071 m u v (by decide) ⟨m0,m1⟩
      (by omega) (by omega) (by decide) ce
    have mc : m = sat i := c.1
    exact mc ▸ em
  refine ⟨i,j,?_,j0,j1,ei,ej,ek,?_,?_⟩
  · unfold word; omega
  · push_cast; rw [ek,ej,hl]; ring
  · push_cast; rw [ei,ej,hl]; ring

/--
id: F1901
from: [I0280, F1894, E02300, E02304]
keywords: [diagonalization, polarization, simultaneous selector, difference of squares]

Both quadratics use only squares of individual shifted sources.
The linear parts can be folded into the same projected reads. -/
theorem identities (y k s r v : R) :
    let a := s-32767*r+16384
    let b := s-32769*r+16384
    let z := y-2*k
    y^2-z^2=4*k*(y-k) ∧ y-z=2*k ∧
    a-b=2*r ∧ a+b-32768+65536*r=2*s ∧
    4*r*(v-s+32768*(r-1))=4*(v-32768)*r-(a-16384)^2+(b-16384)^2 := by
  dsimp only
  refine ⟨?_,?_,?_,?_,?_⟩ <;> ring

/--
id: F1902
from: [I0280, F1672, E02300, E02304]
keywords: [completeness, honest width, selector, clip distance]

All four signed source words and seven keys fit. The two positive
parts have the required sum of squares relation. -/
theorem fits (y l r : ℤ) (hy : word y) (hl : 0 ≤ l ∧ l ≤ 7) (hr : r=0 ∨ r=1) :
    let k := sat y
    let u := y-k
    let a := max u 0
    let b := max (-u) 0
    let s := 8*k+l
    word y ∧ word (y-2*k) ∧ word (s-32767*r+16384) ∧ word (s-32769*r+16384) ∧
    small (k+2047) ∧ small (2047-k) ∧ small a ∧ small b ∧ small (2*(y+32768)) ∧
    small l ∧ small (7-l) ∧ bounded s ∧ y=k+a-b ∧ y^2-(y-2*k)^2=8188*(a+b) := by
  dsimp only
  unfold sat word small bounded at *
  by_cases hp : 2047 < y
  · rw [max_eq_right (show -2047 ≤ y by omega),min_eq_left hp.le,
        max_eq_left (show 0 ≤ y-2047 by omega),max_eq_right (show -(y-2047) ≤ 0 by omega)]
    refine ⟨hy,by omega,by omega,by omega,by omega,by omega,by omega,by omega,
      by omega,by omega,by omega,by omega,by omega,by ring⟩
  by_cases hm : y < -2047
  · rw [max_eq_left hm.le,min_eq_right (by decide : (-2047:ℤ) ≤ 2047),
        max_eq_right (show y- -2047 ≤ 0 by omega),max_eq_left (show 0 ≤ -(y- -2047) by omega)]
    refine ⟨hy,by omega,by omega,by omega,by omega,by omega,by omega,by omega,
      by omega,by omega,by omega,by omega,by omega,by ring⟩
  rw [max_eq_right (show -2047 ≤ y by omega),min_eq_right (show y ≤ 2047 by omega)]
  simp only [sub_self,neg_zero,max_self]
  refine ⟨hy,by omega,by omega,by omega,by omega,by omega,by omega,by omega,
    by omega,by omega,by omega,by omega,by omega,by ring⟩

def tail (n : ℕ) (r : ℕ → ZMod P) (i : ℕ) :=
  ∑ j ∈ range n, if i ≤ j then r j else 0

/--
id: F1903
from: [I0280, F1896, E02300]
keywords: [strict suffix, projected lookup, prefix sum, transpose]

The tie weights transpose before knowing whether the input
contains a valid selector. Include the mass in the recurrence. -/
theorem transpose (n : ℕ) (r w : ℕ → ZMod P) :
    tail n r 0 = ∑ j ∈ range n, r j ∧
    (∀ i < n, tail n r i = r i + tail n r (i+1)) ∧
    (∑ i ∈ range n, w i * tail n r (i+1)) =
      ∑ j ∈ range n, (∑ i ∈ range n, if i < j then w i else 0) * r j := by
  refine ⟨by simp [tail],?_,?_⟩
  · intro i hi
    have ri : r i = ∑ j ∈ range n, if i=j then r j else 0 := by simp [hi]
    unfold tail
    conv => rhs; lhs; rw [ri]
    rw [← sum_add_distrib]
    apply sum_congr rfl
    intro j _
    rcases lt_trichotomy i j with a|a|a
    · simp [a.le,a.ne,show i+1 ≤ j by omega]
    · subst j; simp
    · simp [not_le.mpr a,Ne.symm a.ne,show ¬ i+1 ≤ j by omega]
  · simp only [tail,mul_sum,sum_mul,mul_ite,ite_mul,mul_zero,zero_mul,Nat.succ_le_iff]
    rw [sum_comm]

/--
id: F1904
from: [I0280, F1903, E02300]
keywords: [first maximum, integer lift, adjacent differences, tie correction]

Even before imposing the selector equation each adjacent tail
difference is short. The end at zero uses the unit mass. -/
theorem lift (n : ℕ) (s : ℕ → ℤ) (r : ℕ → ZMod P) (v : ℤ)
    (hs : ∀ i < n, bounded (s i)) (hv : bounded v)
    (mass : ∑ j ∈ range n, r j = 1)
    (gap : ∀ i < n, key (v-s i-tail n r (i+1))) :
    ∀ i < n, ∃ m : ℤ, |m| ≤ 196589 ∧ (m : ZMod P)=r i := by
  have h := transpose n r r
  have short (j : ℕ) (hj : j ≤ n) :
      ∃ m : ℤ, -163830 ≤ m ∧ m ≤ 32759 ∧ (m : ZMod P) = tail n r j := by
    cases j with
    | zero => exact ⟨1,by decide,by decide,by rw [h.1,mass,Int.cast_one]⟩
    | succ a =>
      obtain ⟨g,hg,eg⟩ := gap a hj
      have sm := hs a hj
      unfold small at hg
      unfold bounded at hv sm
      exact ⟨v-s a-g,by omega,by omega,by push_cast; rw [eg]; ring⟩
  intro i hi
  obtain ⟨a,am,ap,ea⟩ := short i hi.le
  obtain ⟨b,bm,bp,eb⟩ := short (i+1) hi
  exact ⟨a-b,by rw [abs_le]; omega,by push_cast; rw [ea,eb,h.2.1 i hi]; ring⟩

/--
id: F1905
from: [I0280, F0058, E02300]
keywords: [selector, mixed radix, marked equality, short product]

One quadratic on a lifted selector enforces bitness and the
marked score equality. A full product lift avoids a division. -/
theorem bit (m s v : ℤ) (hm : |m| ≤ 196589) (hs : bounded s) (hv : bounded v)
    (e : (m : ZMod P)*(v-s+32768*((m : ZMod P)-1))=0) :
    m = 0 ∨ (m=1 ∧ s=v) := by
  unfold bounded at hs hv
  have eq : m*(v-s+32768*(m-1)) = 0 := by
    apply Parity.no_wrap (p:=P) (M:=196589*7000000000)
    · rw [abs_mul]
      apply mul_le_mul hm _ (abs_nonneg _) (by decide)
      rw [abs_le] at hm ⊢
      omega
    · decide
    · decide
    · push_cast; exact e
  rcases mul_eq_zero.mp eq with h|h
  · exact Or.inl h
  · right; omega

/--
id: F1906
from: [I0280, F0058, F1861, F1904, F1905, E02300]
keywords: [first maximum, canonical routing, field soundness, selector]

The original last key, unit mass and one new identity certify the
first maximum for any row shorter than the characteristic. -/
theorem first (n : ℕ) (hn : n < P) (s : ℕ → ℤ) (r : ℕ → ZMod P) (v : ℤ)
    (hs : ∀ i < n, bounded (s i)) (hv : bounded v)
    (mass : ∑ j ∈ range n, r j = 1)
    (gap : ∀ i < n, key (v-s i-tail n r (i+1)))
    (e : ∀ i < n, r i*(v-s i+32768*(r i-1))=0) :
    ∃ w < n, s w=v ∧ (∀ i < n, r i=if i=w then 1 else 0) ∧
      (∀ i < n, s i ≤ v) ∧ ∀ i < w, s i < v := by
  classical
  have nz : (0:ZMod P) ≠ 1 := by decide
  have hb (i : ℕ) (hi : i < n) : r i=0 ∨ (r i=1 ∧ s i=v) := by
    obtain ⟨m,hm,em⟩ := lift n s r v hs hv mass gap i hi
    have h := bit m (s i) v hm (hs i hi) hv (by rw [em]; exact e i hi)
    rcases h with h|⟨h,a⟩
    · left; rw [← em,h,Int.cast_zero]
    · right; exact ⟨by rw [← em,h,Int.cast_one],a⟩
  let hit := fun i => r i=1
  have count : (((range n).filter hit).card : ZMod P)=1 := by
    calc
      _ = ∑ _i ∈ (range n).filter hit, (1 : ZMod P) := by simp
      _ = ∑ i ∈ range n, r i := by
        rw [sum_filter]
        apply sum_congr rfl
        intro i hi
        rcases hb i (mem_range.mp hi) with h|h
        · simp [h,nz]
        · simp [h.1]
      _ = 1 := mass
  have zero : ∑ i ∈ (range n).filter hit, ((v : ZMod P)-s i) = 0 := by
    apply sum_eq_zero
    intro i hi
    obtain ⟨hi,h⟩ := mem_filter.mp hi
    rcases hb i (mem_range.mp hi) with g|g
    · exact absurd (g.symm.trans h) nz
    · rw [g.2,sub_self]
  obtain ⟨w,hw,rw1,_,only⟩ := MarkedMaximum.anchor (p:=P) (by decide) (range n)
    (by simpa using hn) hit (fun i => (s i : ZMod P)) v count zero
  have hw' := mem_range.mp hw
  change r w=1 at rw1
  have sel (i : ℕ) (hi : i<n) : r i=if i=w then 1 else 0 := by
    split_ifs with h
    · rwa [h]
    rcases hb i hi with g|g
    · exact g
    · exact absurd (only i (mem_range.mpr hi) g.1) h
  have le (i : ℕ) (hi : i<n) : s i + (if i<w then 1 else 0) ≤ v := by
    obtain ⟨g,hg,eg⟩ := gap i hi
    have suf : tail n r (i+1) = if i<w then 1 else 0 := by
      unfold tail
      rw [sum_eq_single_of_mem w hw]
      · simp [rw1]
      · intro j hj ne; simp [sel j (mem_range.mp hj),ne]
    have hh := hs i hi
    unfold bounded at hh hv
    unfold small at hg
    have gg : g=v-s i-(if i<w then 1 else 0) := by
      apply Parity.no_wrap (p:=P) (M:=131072)
      · rw [abs_le]; omega
      · rw [abs_le]; split_ifs <;> omega
      · decide
      · rw [eg,suf]; split_ifs <;> push_cast <;> rfl
    omega
  have sw : s w=v := ((hb w hw').resolve_left (by rw [rw1]; exact Ne.symm nz)).2
  exact ⟨w,hw',sw,sel,fun i hi => by have := le i hi; split_ifs at this <;> omega,
    fun i hi => by have := le i (hi.trans hw'); rw [if_pos hi] at this; omega⟩

/--
id: F1907
from: [I0280, E02305]
keywords: [affine dimension, unimodular, router sources, fixed score]

The honest points (y,k,s,r) at v=16383 admit no common
nontrivial affine equation. Only five instances are needed. -/
theorem span (a b c d e : R) (p : e=0) (q : c+e=0)
    (t : a+b+8*c+e=0) (u : 2048*a+2047*b+16376*c+e=0)
    (v : 2047*a+2047*b+16383*c+d+e=0) : a=0 ∧ b=0 ∧ c=0 ∧ d=0 ∧ e=0 := by
  have h : c=0 := by linear_combination q-p
  have i : a=0 := by linear_combination u-2047*t+2046*p
  have j : b=0 := by linear_combination t-i-8*h-p
  exact ⟨i,j,h,by linear_combination v-2047*i-2047*j-16383*h-p,p⟩

end
end Akita.FourRouter
