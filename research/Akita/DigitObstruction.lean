import Akita.IntervalStride
import Mathlib.Data.Int.Interval
import Mathlib.Data.Finset.Max

/-! I0283. A long interval certified by two digits forces the
smaller digit coefficient to divide the scale. -/
namespace Akita.DigitObstruction
open SharedDivisor Finset
variable {B M a b S c d e n : ℤ} {h r : ℤ → ℤ}

def step (b S d : ℤ) := 0 < d ∧ b ∣ S*d ∧ ∀ i : ℤ, 0 < i → i < d → ¬ b ∣ S*i
def accepts (B a b S c x : ℤ) :=
  ∃ h r : ℤ, low B h ∧ low B r ∧ a*h+b*r=S*x+c
def walk (B M a b S c : ℤ) (h r : ℤ → ℤ) :=
  ∀ x, low M x → low B (h x) ∧ low B (r x) ∧ a*h x+b*r x=S*x+c
def left (B a b S c : ℤ) := ∀ x, -B ≤ x → accepts B a b S c x → 0 ≤ x

/--
id: F1929
from: [I0283, E02323]
keywords: [modular step, digit, arithmetic progression]

A least positive step returning a residue exists for every
positive coefficient, even without coprimality. -/
theorem least (b S : ℤ) (hb : 0 < b) : ∃ d, step b S d := by
  classical
  have ex : ∃ i : ℕ, 0 < (i : ℤ) ∧ b ∣ S*i :=
    ⟨b.toNat,by omega,by rw [Int.toNat_of_nonneg hb.le]; exact dvd_mul_left _ _⟩
  have f := Nat.find_spec ex
  refine ⟨Nat.find ex,f.1,f.2,?_⟩
  intro i hi lt hd
  exact Nat.find_min ex (m:=i.toNat) (by omega) ⟨by omega,by simpa [hi.le] using hd⟩

/--
id: F1930
from: [I0283, E02323]
keywords: [pigeonhole, modular step, digit spread]

For any prefix before the first modular return, distinct
indices have distinct first digits. Some two differ by n−1
or more, regardless of the representation chosen. -/
theorem extent (v : walk B M a b S c h r) (hd : step b S d)
    (hn : 0 < n) (nm : n ≤ M) (nd : n ≤ d) :
    ∃ i j : ℤ, low n i ∧ low n j ∧ n-1 ≤ h j-h i := by
  classical
  let w := Ico (0:ℤ) n
  have hw : w.Nonempty := ⟨0,mem_Ico.mpr ⟨le_rfl,hn⟩⟩
  have neq (i j : ℤ) (hi : i∈w) (hj : j∈w) (lt : i<j) (g : h i=h j) : False := by
    rw [show w=Ico (0:ℤ) n from rfl,mem_Ico] at hi hj
    have p := (v i ⟨hi.1,by omega⟩).2.2
    have q := (v j ⟨hj.1,by omega⟩).2.2
    apply hd.2.2 (j-i) (by omega) (by omega)
    refine ⟨r j-r i,?_⟩
    rw [g] at p
    linear_combination p-q
  obtain ⟨i,hi,mini⟩ := exists_min_image w h hw
  obtain ⟨j,hj,maxj⟩ := exists_max_image w h hw
  have ct : w.card ≤ (Icc (h i) (h j)).card := by
    apply card_le_card_of_injOn h (fun k hk => mem_Icc.mpr ⟨mini k hk,maxj k hk⟩)
    intro u hu t ht eq
    exact le_antisymm (le_of_not_gt (fun l => neq t u ht hu l eq.symm))
      (le_of_not_gt (fun l => neq u t hu ht l eq))
  unfold w at ct
  rw [Int.card_Ico,Int.card_Icc] at ct
  exact ⟨i,j,mem_Ico.mp hi,mem_Ico.mp hj,by omega⟩

/--
id: F1931
from: [I0283, F1930, E02323]
keywords: [return time, alphabet size, exact interval]

Once the interval is longer than the digit alphabet, both
least steps fit in that alphabet. -/
theorem returns (v : walk B M a b S c h r) (hd : step b S d)
    (pos : 0 < B) (long : B<M) : d ≤ B := by
  by_contra! bad
  obtain ⟨i,j,hi,hj,big⟩ := extent v hd (n:=B+1) (by omega) long bad
  unfold low at hi hj
  have p := (v i ⟨hi.1,by omega⟩).1
  have q := (v j ⟨hj.1,by omega⟩).1
  unfold low at p q
  omega

/--
id: F1932
from: [I0283, E02323, E02325]
keywords: [negative input, exact lift, endpoint, modular step]

Removing a full step of the second digit before the first
return would give a forbidden negative input. -/
theorem start (v : walk B M a b S c h r) (l : left B a b S c)
    (hb : 0 < b) (hs : 0 < S) (hd : step b S d)
    (db : d ≤ B) (dm : d ≤ M) (i : ℤ) (hi : low d i) :
    b*(r i+1) ≤ S*d := by
  obtain ⟨dp,⟨u,eq⟩,_⟩ := hd
  have up : 0 < u := pos_of_mul_pos_right (eq ▸ mul_pos hs dp) hb.le
  unfold low at hi
  obtain ⟨p,q,f⟩ := v i ⟨hi.1,by omega⟩
  have y : r i < u := by
    by_contra! z
    have fail : accepts B a b S c (i-d) := by
      refine ⟨h i,r i-u,p,?_,?_⟩
      · unfold low at q ⊢; omega
      · linear_combination f + eq
    have := l _ (by omega) fail
    omega
  rw [eq]
  exact mul_le_mul_of_nonneg_left (by omega) hb.le

/--
id: F1933
from: [I0283, F1929, F1930, F1931, F1932, E02323]
keywords: [two digit interval, common scale, least step, pigeonhole]

The smaller coefficient cannot exceed the scale. Choose the
shorter of the two steps and apply the other digit's spread. -/
theorem small (v : walk B M a b S c h r) (l : left B a b S c)
    (hb : 0 < b) (ba : b ≤ a) (hs : 0 < S) (pos : 0 < B) (long : B<M) : b ≤ S := by
  have ha : 0 < a := by omega
  have v' : walk B M b a S c r h := by
    intro i hi
    obtain ⟨u,t,f⟩ := v _ hi
    exact ⟨t,u,by rwa [add_comm]⟩
  have l' : left B b a S c := by
    rintro x bound ⟨u,t,g,j,f⟩
    exact l x bound ⟨t,u,j,g,by rwa [add_comm]⟩
  obtain ⟨d,hd⟩ := least b S hb
  obtain ⟨e,he⟩ := least a S ha
  have dm := (returns v hd pos long).trans long.le
  have em := (returns v' he pos long).trans long.le
  rcases le_total d e with de|ed
  · obtain ⟨i,j,hi,hj,g⟩ := extent v' he hd.1 dm de
    have ri := (v' i ⟨hi.1,hi.2.trans_le dm⟩).1.1
    have ub := start v l hb hs hd (returns v hd pos long) dm j hj
    exact le_of_mul_le_mul_right ((mul_le_mul_of_nonneg_left
      (show d ≤ r j+1 by omega) hb.le).trans ub) hd.1
  · obtain ⟨i,j,hi,hj,g⟩ := extent v hd he.1 em ed
    have lo := (v i ⟨hi.1,hi.2.trans_le em⟩).1.1
    have ub := start v' l' ha hs he (returns v' he pos long) em j hj
    exact ba.trans (le_of_mul_le_mul_right ((mul_le_mul_of_nonneg_left
      (show e ≤ h j+1 by omega) ha.le).trans ub) he.1)

/--
id: F1934
from: [I0283, F1929, F1930, F1931, F1932, F1933, E02323]
keywords: [coefficient sum, divisibility, bounded affine projection]

A nondividing second coefficient forces a small sum of
coefficients. This uses only the left exclusion. -/
theorem coefficients (v : walk B M a b S c h r) (l : left B a b S c)
    (hb : 0 < b) (ba : b ≤ a) (hs : 0 < S) (pos : 0 < B) (long : B<M)
    (bad : ¬ b ∣ S) : a+b ≤ 3*S := by
  have sb := small v l hb ba hs pos long
  obtain ⟨d,hd⟩ := least b S hb
  have dd : 2 ≤ d := by
    by_contra! q
    have := hd.1
    have o : d=1 := by omega
    exact bad (by simpa [o] using hd.2.1)
  have dm := (returns v hd pos long).trans long.le
  obtain ⟨i,j,hi,hj,big⟩ := extent v hd hd.1 dm le_rfl
  obtain ⟨_,_,ei⟩ := v i ⟨hi.1,hi.2.trans_le dm⟩
  obtain ⟨_,rj,ej⟩ := v j ⟨hj.1,hj.2.trans_le dm⟩
  have ub := start v l hb hs hd (returns v hd pos long) dm i hi
  have u := mul_le_mul_of_nonneg_left big (hb.le.trans ba)
  have t := mul_le_mul_of_nonneg_left (show j-i ≤ d-1 by unfold low at hi hj; omega) hs.le
  have f := mul_nonneg hb.le rj.1
  apply le_of_mul_le_mul_right _ (show 0 < d-1 by omega)
  nlinarith [mul_nonneg (show 0 ≤ S-b by omega) (show 0 ≤ d-2 by omega)]

/--
id: F1935
from: [I0283, F1934, E02323]
keywords: [stride necessity, two range tests, modulus, exact interval]

For an interval longer than 3B−2 the smaller coefficient must
divide the scale, even if some larger inputs would be accepted. -/
theorem forced (cover : ∀ x, low M x → accepts B a b S c x)
    (l : left B a b S c) (hb : 0 < b) (ba : b ≤ a)
    (hs : 0 < S) (pos : 0 < B) (long : 3*B-2 < M) : b ∣ S := by
  classical
  have bm : B<M := by omega
  have ex (x : ℤ) : ∃ u t, low M x → low B u ∧ low B t ∧ a*u+b*t=S*x+c := by
    by_cases g : low M x
    · obtain ⟨i,j,p,q,e⟩ := cover x g
      exact ⟨i,j,fun _ => ⟨p,q,e⟩⟩
    · exact ⟨0,0,fun h => False.elim (g h)⟩
  choose h r v using ex
  have p := coefficients (h:=h) (r:=r) (M:=M) (B:=B) (c:=c) v l hb ba hs pos bm
  by_contra bad
  have ub := mul_le_mul_of_nonneg_right (p bad) (show 0 ≤ B-1 by omega)
  obtain ⟨h0,r0,f⟩ := v 0 ⟨by omega,by omega⟩
  obtain ⟨h1,r1,g⟩ := v (M-1) ⟨by omega,by omega⟩
  unfold low at h0 r0 h1 r1
  have t := mul_le_mul_of_nonneg_left (show h (M-1)-h 0 ≤ B-1 by omega) (hb.le.trans ba)
  have u := mul_le_mul_of_nonneg_left (show r (M-1)-r 0 ≤ B-1 by omega) hb.le
  nlinarith [mul_pos hs (show 0 < M-(3*B-2) by omega)]

/--
id: F1936
from: [I0283, F1753, E02324]
keywords: [normal form, interval stride, Bezout, digit offset]

Once b divides the scale, a coprime equation with the indicated
offset and final block is exactly the earlier interval encoding. -/
theorem normal (t δ u q x : ℤ) (hb : 0 < b) (hu : low b u)
    (hq : b*q+u < B ∧ B ≤ b*(q+1)+u) (cop : ∃ m n, m*b+n*a=1) :
    accepts B a b (b*t) (a*u+b*δ) x ↔ IntervalStride.enc B q a (t*x+δ) := by
  have e := IntervalStride.twoReads b u q B 0 a (t*x+δ) hb hu hq cop
  rw [mul_zero,zero_add] at e
  unfold accepts
  rw [← e]
  refine exists_congr fun i => exists_congr fun j => ?_
  apply and_congr_right
  intro _
  apply and_congr_right
  intro _
  constructor <;> intro f
  · linear_combination -f
  · linear_combination -f

/--
id: F1937
from: [I0283, F1749, E02324]
keywords: [asymptotically sharp, nondivisibility, odd scale, interval encoding]

For B=3S+3 at odd S≥3 the projected interval can have length
3B−12 while the smaller coefficient two does not divide S. -/
theorem near (t : ℤ) (ht : 1 ≤ t) :
    let S := 2*t+1
    let B := 3*S+3
    let M := 9*S-3
    M=3*B-12 ∧ ¬(2:ℤ) ∣ S ∧
      ∀ x, accepts B (3*S-4) 2 S (2*(S-1)) x ↔ low M x := by
  let S := 2*t+1
  let B := 3*S+3
  let M := 9*S-3
  let a := 3*S-4
  have p : 3 ≤ S := by unfold S; omega
  have lower (x : ℤ) (i j : ℤ) (hi : low B i) (hj : low B j)
      (e : a*i+2*j=S*x+2*(S-1)) : 0 ≤ x := by
    unfold low at hi hj
    by_contra! bad
    have u := mul_nonneg (show 0 ≤ a by unfold a; omega) hi.1
    have y : x = -1 := by
      by_contra! nx
      nlinarith [mul_nonpos_of_nonneg_of_nonpos (show 0 ≤ S by omega)
        (show x+2 ≤ 0 by omega)]
    have z : i=0 := by
      by_contra! nz
      have f := mul_le_mul_of_nonneg_left (show 1 ≤ i by omega) (show 0 ≤ a by unfold a; omega)
      have g : a=3*S-4 := rfl
      nlinarith
    rw [z,mul_zero,zero_add,y,mul_neg_one] at e
    unfold S at e
    omega
  refine ⟨by ring,by omega,?_⟩
  intro x
  constructor
  · rintro ⟨i,j,hi,hj,e⟩
    have x0 := lower x i j hi hj e
    have rev := lower (M-1-x) (B-1-i) (B-1-j)
      (by unfold low at hi ⊢; omega) (by unfold low at hj ⊢; omega)
      (by unfold a B M; linear_combination -e)
    exact ⟨x0,by omega⟩
  · intro hx
    let y := x/2
    let k := x%2
    let z := S*y + (S-1)-(S-2)*k
    have u : 0 ≤ y ∧ y ≤ 9*t+2 := by
      change 0 ≤ x ∧ x < 9*(2*t+1)-3 at hx
      unfold y
      omega
    have kb : k=0 ∨ k=1 := by unfold k; omega
    have cover : low (B+a*(3*t+2)) z := by
      have hp := mul_nonneg (show 0 ≤ S by omega) u.1
      have hq := mul_le_mul_of_nonneg_left u.2 (show 0 ≤ S by omega)
      unfold low z a B
      have eq : S=2*t+1 := rfl
      rcases kb with g|g <;> rw [g] <;> constructor <;> nlinarith
    obtain ⟨j,j0,j1,rj⟩ := (IntervalStride.image B (3*t+2) a z (by omega)
      (by unfold a B; omega)).mpr cover
    refine ⟨2*j+k,z-a*j,?_,rj,?_⟩
    · change 0 ≤ 2*j+k ∧ 2*j+k < 3*(2*t+1)+3
      omega
    · have g : x=2*y+k := by unfold y k; omega
      change a*(2*j+k)+2*(z-a*j)=S*x+2*(S-1)
      unfold z a
      rw [g]
      ring

/--
id: F1938
from: [I0283, F1935, F1936, E02325]
keywords: [affine normal form, two digits, coprime slope, interval stride]

Every sufficiently long coprime certificate admits the earlier
stride parametrization. The start spacing need not be at most B. -/
theorem classify (cover : ∀ x, low M x → accepts B a b S c x)
    (l : left B a b S c) (hb : 0 < b) (ba : b ≤ a)
    (hs : 0 < S) (pos : 0 < B) (long : 3*B-2 < M) (cop : ∃ m n, m*b+n*a=1) :
    ∃ t u δ q : ℤ, 0<t ∧ low b u ∧ 0≤δ ∧ 0≤q ∧ b*q+u < B ∧ B ≤ b*(q+1)+u ∧
      S=b*t ∧ c=a*u+b*δ ∧ (∀ x, accepts B a b S c x ↔ IntervalStride.enc B q a (t*x+δ)) := by
  obtain ⟨t,et⟩ := forced cover l hb ba hs pos long
  have ht := pos_of_mul_pos_right (et ▸ hs : 0 < b*t) hb.le
  obtain ⟨i,j,hi,hj,f⟩ := cover 0 ⟨by omega,by omega⟩
  let u := i%b
  let δ := a*(i/b)+j
  let q := (B-1-u)/b
  have hu : low b u := ⟨Int.emod_nonneg _ hb.ne',Int.emod_lt_of_pos _ hb⟩
  have ei : u + b*(i/b) = i := Int.emod_add_mul_ediv _ _
  have vi := Int.ediv_nonneg hi.1 hb.le
  have ui : u ≤ i := by nlinarith [mul_nonneg hb.le vi]
  have hδ : 0 ≤ δ := add_nonneg (mul_nonneg (hb.le.trans ba) vi) hj.1
  have hq : 0 ≤ q := Int.ediv_nonneg (by have := hi.2; omega) hb.le
  have eq : (B-1-u)%b+b*q=B-1-u := Int.emod_add_mul_ediv _ _
  have g0 := Int.emod_nonneg (B-1-u) hb.ne'
  have g1 := Int.emod_lt_of_pos (B-1-u) hb
  have w : b*q+u < B ∧ B ≤ b*(q+1)+u := by rw [mul_add,mul_one];omega
  have ec : c=a*u+b*δ := by
    unfold δ
    linear_combination -f - a*ei
  refine ⟨t,u,δ,q,ht,hu,hδ,hq,w.1,w.2,et,ec,?_⟩
  rw [et,ec]
  exact fun x => normal t δ u q x hb hu w cop

/--
id: F1939
from: [I0283, F1749, E02325]
keywords: [gapless interval, first forbidden input, scaled offset]

With touching blocks the first forbidden input gives the
remaining upper bound on the offset. -/
theorem initial (t δ q : ℤ) (ht : 0 < t) (hq : 0 ≤ q) (ha : 0<a ∧ a≤B)
    (at0 : IntervalStride.enc B q a δ) (bad : ¬ IntervalStride.enc B q a (δ-t)) :
    low t δ := by
  rw [IntervalStride.image _ _ _ _ hq ha] at at0 bad
  unfold low at *
  omega

/--
id: F1940
from: [I0283, E02325]
keywords: [disconnected blocks, stride scale, skipped gap, alphabet width]

Two successive inputs using different starts limit how far
apart those starts can be. -/
theorem skip (t δ i k j : ℤ) (ht : 0 < t) (ha : 0 ≤ a)
    (p : low B (t*i+δ-a*k)) (q : low B (t*(i+1)+δ-a*j)) (ne : k≠j) :
    a < B+t := by
  unfold low at p q
  rcases lt_or_gt_of_ne ne with g|g
  · nlinarith [mul_le_mul_of_nonneg_left (show k+1 ≤ j by omega) ha]
  · nlinarith [mul_le_mul_of_nonneg_left (show j+1 ≤ k by omega) ha]

/--
id: F1941
from: [I0283, E02325]
keywords: [disconnected blocks, two digits, counterexample]

An arithmetic progression can avoid the holes between blocks. -/
theorem holes (x : ℤ) : accepts 9 10 1 2 0 x ↔ low 45 x := by
  constructor
  · rintro ⟨i,j,hi,hj,e⟩
    unfold low at *
    omega
  · intro h
    exact ⟨x/5,2*(x%5),by unfold low at *;omega,by unfold low;omega,by omega⟩

end Akita.DigitObstruction
