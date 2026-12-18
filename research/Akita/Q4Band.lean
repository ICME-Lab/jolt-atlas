import Akita.Q4Digits

/-! I0781. Header checks for the 17-variable direction row. -/
namespace Akita.Q4Band
open Finset SharedDivisor Q4Digits RadiusLadder
open RegisteredRow (Point grid)
abbrev I := Fin 13
def band (i : I) : ℤ := 2^(8+i.val)
def mix (a f : I → ℤ) := ∑ i, a i*f i
def first (a : I → ℤ) := mix a (initial ∘ band)
def half : Z := 9223372036854775779

/--
id: F5846
from: [I0781, E05512, F0058]
keywords: [one-hot, selector mass, range word, uniqueness, inactive rows]

With range membership already established the bit equations on
the selectors can even be omitted from this implication.
-/
theorem select (a : I → ℤ) (e : ℤ) (he : 0≤e ∧ e≤1)
    (ha : ∀ i, low B (a i)) (t : ((∑ i, a i : ℤ):Z)=(e:Z)) :
    (e=0 → ∀ i, a i=0) ∧ (e=1 → ∃ i, ∀ f, mix a f=f i) := by
  have lo (i : I) (_ : i ∈ univ) := (ha i).1
  have s := sum_nonneg lo
  have h : (∑ i, a i) ≤ 13*65536 := by
    refine le_trans (b:=∑ _ : I, (65536:ℤ)) (sum_le_sum ?_) (by norm_num [I])
    exact fun i _ => (ha i).2.le
  have u := Parity.no_wrap (M:=2^20) (by rw [abs_le]; omega)
    (by rw [abs_le]; omega) (by decide) t
  constructor
  · intro z i
    exact (sum_eq_zero_iff_of_nonneg lo).mp (u.trans z) i (mem_univ i)
  intro z
  obtain ⟨i,p⟩ : ∃ i, a i≠0 := by
    by_contra! r
    simp [r] at u
    omega
  have pos := (ha i).1
  have hi := single_le_sum lo (mem_univ i)
  have one : a i=1 := by omega
  have rem := add_sum_erase univ a (mem_univ i)
  have zero : ∑ j ∈ univ.erase i, a j=0 := by omega
  refine ⟨i,fun f => ?_⟩
  unfold mix
  rw [sum_eq_single i,one,one_mul]
  · intro j _ ne
    rw [(sum_eq_zero_iff_of_nonneg (fun j _ => (ha j).1)).mp zero j
      (mem_erase.mpr ⟨ne,mem_univ _⟩),zero_mul]
  · simp

/--
id: F5847
from: [I0781, F0058, E05512]
keywords: [parity lift, half-up quotient, modular half, exponent]

The public constant HALF is the modular inverse of two. The bit
test forces the integer floor, including odd c.
-/
theorem parity (k : ℕ) (c q : ℤ) (hk : 1≤k)
    (hc : 1≤c ∧ c≤B) (hq : low B q)
    (t : (((c-2*q)*(c-2*q-1):ℤ):Z)=0) :
    q=c/2 ∧ half*(((valueAt (2^k) c-c):ℤ):Z)+(q:Z)=
      (((valueAt (2^k) c)/2:ℤ):Z) := by
  have mag : |(c-2*q)*(c-2*q-1)|≤2^36 := by
    rw [abs_mul]
    unfold low B at *
    exact mul_le_mul (show |c-2*q|≤2^18 by rw [abs_le]; omega)
      (show |c-2*q-1|≤2^18 by rw [abs_le]; omega) (abs_nonneg _) (by decide)
  have eq := Parity.no_wrap mag (show |(0:ℤ)|≤2^36 by decide)
    (by decide : 2*(2:ℤ)^36<RoundTie.P) (by simpa using t)
  have bit := mul_eq_zero.mp eq
  obtain ⟨j,rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : k≠0)
  let w := 32768+((2:ℤ)^j-1)*c
  have de : valueAt (2^(j+1)) c = 2*w+c := by unfold w valueAt; ring
  have hh : half*2=1 := by decide
  rw [de,add_sub_cancel_right,Int.cast_mul,Int.cast_ofNat,← mul_assoc,hh,one_mul,
    ← Int.cast_add]
  exact ⟨by omega,congrArg _ (by omega : w+q=(2*w+c)/2)⟩

structure Header where
  a : I → ℤ
  j : ℤ
  gap : ℤ
  q : ℤ
  d : ℤ
  words : (∀ i, low B (a i)) ∧ low B j ∧ low B gap ∧ low B q ∧ low (2^48) d

def Conditions (r : Header) (e : ℤ) :=
  ((∑ i, r.a i:ℤ):Z)=(e:Z) ∧
  (r.j:Z)=((first r.a+r.gap:ℤ):Z) ∧
  (r.d:Z)=((e*B+(r.j+e)*(mix r.a band-e):ℤ):Z) ∧
  (((r.j+e-2*r.q)*(r.j+e-2*r.q-1):ℤ):Z)=0

def Regular (p : Point) :=
  8≤p.k ∧ p.k≤20 ∧ initial p.m<p.c ∧ p.a=p.d-(p.m-1)

def Matches (r : Header) (p : Point) :=
  Regular p ∧ mix r.a band=p.m ∧ r.j+1=p.c ∧ r.d=p.d ∧
    half*(((r.d-(r.j+1)):ℤ):Z)+(r.q:Z)=((p.d/2:ℤ):Z)

/--
id: F5848
from: [I0781, F3509, F0058, F5846, F5847]
keywords: [private band, trimmed breakpoint, first stride, hidden divisor]

The decoded private header is an interior registered point with
the exact parity correction. Its predecessor is one full step away.
-/
theorem regular (r : Header) (t : Conditions r 1) : ∃ p, Matches r p := by
  obtain ⟨a,hj,hg,hq,hd⟩ := r.words
  obtain ⟨i,key⟩ := (select r.a 1 (by decide) a t.1).2 rfl
  obtain ⟨_,f,d,b⟩ := t
  unfold first at f
  rw [key,Function.comp_apply] at f
  rw [key,one_mul] at d
  let m := band i
  let c := r.j+1
  have k : 8+i.val≤20 := by have : i.val<13 := i.isLt; omega
  have lo : 2≤m := by
    exact pow_le_pow_right₀ (m:=1) (n:=8+i.val) (by decide : (1:ℤ)≤2) (by omega)
  have hi : m≤2^20 := pow_le_pow_right₀ (by decide : (1:ℤ)≤2) k
  have g := start m lo
  have hc : 1≤c ∧ c≤65536 := by unfold c; unfold low B at hj; omega
  have step : initial m<c := by
    change (r.j:Z)=((initial m+r.gap:ℤ):Z) at f
    unfold low B at hj hg
    have := Parity.no_wrap (M:=2^18) (by rw [abs_le]; omega)
      (by rw [abs_le]; omega) (by decide) f
    unfold c
    omega
  have u : valueAt m c≤2^36 := by
    have := mul_le_mul (show m-1≤2^20-1 by omega) hc.2 (by omega) (by decide)
    unfold valueAt
    omega
  have v : 0≤valueAt m c := by
    have := mul_nonneg (show 0≤m-1 by omega) (show 0≤c by omega)
    unfold valueAt
    omega
  have de : r.d=valueAt m c := by
    rw [mul_comm (r.j+1)] at d
    exact Parity.no_wrap (M:=2^48) (by unfold low at hd; rw [abs_le]; omega)
      (by rw [abs_le]; omega) (by decide) d
  let p : Point := ⟨8+i.val,m,c,before m c,rfl,by omega,
    Or.inr ⟨lo,step.le,hc.2,rfl⟩,by omega⟩
  refine ⟨p,⟨by exact Nat.le_add_right _ _,k,step,?_⟩,key band,rfl,de,?_⟩
  · exact if_neg (ne_of_gt step)
  · rw [de]
    exact (parity _ c _ (by omega : 1≤8+i.val) hc hq b).2

/--
id: F5849
from: [I0781, F0058, F4225, F5846, E05512]
keywords: [inactive row, fallback, zero sum, hidden moment, padding]

Outside the private domain the direction tests force vanishing
hidden scale, floor, selected stride and both moment offsets.
-/
theorem inactive (r : Header) (s v w h l h' l' : ℤ) (t : Conditions r 0)
    (hs : 0≤s ∧ s≤65535*1025) (hv : DirectionSlack.quad v) (hw : DirectionSlack.quad w)
    (hh : low (2^25) h ∧ low (2^25) l ∧ low (2^25) h' ∧ low (2^25) l')
    (z : ((r.j+r.q+s+v+w+h+l+h'+l':ℤ):Z)=0) :
    mix r.a band=0 ∧ r.j=0 ∧ r.q=0 ∧ r.d=0 ∧
    s=0 ∧ v=0 ∧ w=0 ∧ h=0 ∧ l=0 ∧ h'=0 ∧ l'=0 := by
  obtain ⟨a,hj,_,hq,hd⟩ := r.words
  have ma : mix r.a band=0 := by
    have q := (select r.a 0 (by decide) a t.1).1 rfl
    simp [mix,q]
  have x := (DirectionSlack.four _).2 hv
  have y := (DirectionSlack.four _).2 hw
  unfold low B at hj hq
  unfold low at hh hd
  have eq := Parity.no_wrap
    (show |r.j+r.q+s+v+w+h+l+h'+l'|≤2^62+2^30 by rw [abs_le]; omega)
    (show |(0:ℤ)|≤2^62+2^30 by decide) (by decide : 2*((2:ℤ)^62+2^30)<RoundTie.P) (by simpa using z)
  have d := t.2.2.1
  rw [ma] at d
  simp at d
  have := Parity.no_wrap (M:=2^48) (show |r.d|≤2^48 by rw [abs_le]; omega)
    (show |(0:ℤ)|≤2^48 by decide) (by decide : 2*(2:ℤ)^48<RoundTie.P) (by simpa using d)
  exact ⟨ma,by omega⟩

end Akita.Q4Band
