import Akita.StripGrid

/-! I0697. Two ordinary words and one low word. Only the
two public endpoint switches depend on the parity and error. -/
namespace Akita.StripAddress
open StripFrame StripGrid NearComparison
open SharedDivisor (low)

def B (m : ℕ) : ℤ := 2^(m-2)
def k (m : ℕ) (u : ℤ) := u/B m
def high (g : ℤ) : ℤ := if g=8190 then 0 else if g=8191 then 8189 else g
def branch (a E g : ℤ) : ℤ :=
  if g=8190 ∧ a%2=0 then -1 else if g=8191 ∧ a%2=0 ∧ E ≠ 0 then 1 else 0
def digit (m : ℕ) (u w l : ℤ) : Digit :=
  ⟨w%4+4*(u%B m),l+65536*high (w/8),w/4%2⟩
def small (u w l : ℤ) := low 65536 u ∧ low 65536 w ∧ low 65536 l

/--
id: F4947
from: [I0545, I0609, I0697, F3669, F4116, F4942, E04925, E04933]
keywords: [word packing, compensation value, dyadic split, digit reconstruction]

Given the public size, the first address simultaneously gives the
upper digits of the binary word and the compensation value.
-/
theorem sizes (m : ℕ) (l : 2 ≤ m) (h : m ≤ 15) :
    0 < B m ∧ 4*B m=2^m ∧ B m*K m=65536 := by
  unfold B K
  refine ⟨by positivity,?_,?_⟩
  · rw [show (4:ℤ)=2^2 by decide,← pow_add,show 2+(m-2)=m by omega]
  · rw [← pow_add,show m-2+(18-m)=16 by omega]
    decide

/--
id: F4948
from: [I0696, I0697, F4903, F4930, F4936, E04923, E04933]
keywords: [endpoint flag, unconditional decoding, inactive copy, signed half tie]

The first copy is enabled for every even numerator and the
second also requires nonzero error. Unused codes read ordinary data.
-/
theorem enabled (a E g : ℤ) : live a E (branch a E g) := by
  unfold live branch
  split
  · use if E<0 then 1 else 0
    rw [mark,(NearTable.bits E _).1]
    split <;> omega
  · split
    · use if E<0 then -1 else 0
      rw [mark,(NearTable.bits E _).2]
      split <;> omega
    · exact ⟨0,Or.inl rfl⟩

/--
id: F4949
from: [I0545, I0697, F3669, F4942, F4947, F4948, E04925, E04933]
keywords: [three words, full rectangle, direction digit, unconditional bounds]

All 48-bit strings decode to valid bank and compensation choices.
-/
theorem read (m : ℕ) (u w l : ℤ) (first : 2 ≤ m) (last : m ≤ 15)
    (h : small u w l) : ok m (digit m u w l) ∧ low (K m) (k m u) := by
  obtain ⟨pos,lim,size⟩ := sizes m first last
  obtain ⟨⟨hu,tu⟩,⟨hw,tw⟩,⟨hl,tl⟩⟩ := h
  have r := Int.emod_nonneg u pos.ne'
  have s := Int.emod_lt_of_pos u pos
  have top : low 8190 (high (w/8)) := by unfold high low; split_ifs <;> omega
  unfold low at top
  simp only [ok,low,digit,k,Q]
  exact ⟨⟨⟨by omega,by omega⟩,⟨by omega,by omega⟩,by omega,by omega⟩,
    Int.ediv_nonneg hu pos.le,(Int.ediv_lt_iff_lt_mul pos).mpr
      (by rw [mul_comm, size]; exact tu)⟩

/--
id: F4950
from: [I0697, F4903, F4932, F4933, F4944, F4948, E04923, E04933]
keywords: [high word, edge copy, spare digit, signed endpoint]

Every required copy has the correct high digit. The low
word stays independent, even for the two extra high codes.
-/
theorem encodeHigh (m : ℕ) (a b E e : ℤ) (i : Digit) (p : Shape m a b)
    (u : ok m i) (onCopy : live a E e) (need : extremal a e (val m a b i)) :
    ∃ g, low 8192 g ∧ high g=i.j/65536 ∧ branch a E g=e := by
  obtain ⟨h,hit⟩ := onCopy
  rw [mark,(NearTable.bits E h).1,(NearTable.bits E h).2] at hit
  have hj := u.2.1
  unfold extremal at need
  unfold low Q at hj
  by_cases z : e=0
  · refine ⟨i.j/65536,by unfold low; omega,?_,?_⟩
    · unfold high; split_ifs <;> omega
    · unfold branch; split_ifs <;> omega
  rcases (show e= -1 ∨ e=1 by omega) with rfl|rfl
  · have eq := (ends m a b p i u).1 (by unfold half; norm_num at need; omega)
    refine ⟨8190,by unfold low; decide,by rw [eq]; simp only; decide,?_⟩
    unfold branch; split_ifs <;> omega
  · have eq := (ends m a b p i u).2 (by unfold half; norm_num at need; omega)
    refine ⟨8191,by unfold low; decide,by rw [eq]; simp only; decide,?_⟩
    unfold branch; split_ifs <;> omega

/--
id: F4951
from: [I0545, I0609, I0697, F3669, F4116, F4947, F4949, F4950, E04925, E04933]
keywords: [full coverage, address encoding, unit low, three sixteen-bit words]

The three words recover the chosen bank position, the required
offset and every compensation value without a separate direction.
-/
theorem write (m : ℕ) (a b E e c : ℤ) (i : Digit) (p : Shape m a b)
    (v : ok m i) (onCopy : live a E e) (need : extremal a e (val m a b i))
    (hc : low (K m) c) :
    ∃ u w l, small u w l ∧ digit m u w l=i ∧ branch a E (w/8)=e ∧ k m u=c := by
  obtain ⟨g,⟨lg,ug⟩,eq,br⟩ := encodeHigh m a b E e i p v onCopy need
  obtain ⟨pos,lim,size⟩ := sizes m p.first p.last
  obtain ⟨⟨lr,ur⟩,_,⟨lt,ut⟩⟩ := v
  have r : low (B m) (i.r/4) := by unfold low; omega
  let u := i.r/4+B m*c
  let w := i.r%4+4*i.t+8*g
  have inside : low 65536 u := by
    rw [← size,DirectionCover.split _ _ _ pos]
    exact ⟨_,_,r,hc,rfl⟩
  have rem : u%B m=i.r/4 := by
    unfold u
    rw [Int.add_mul_emod_self_left,Int.emod_eq_of_lt r.1 r.2]
  have quot : u/B m=c := by
    unfold u
    rw [Int.add_mul_ediv_left _ _ pos.ne',Int.ediv_eq_zero_of_lt r.1 r.2,zero_add]
  have gw : w/8=g := by unfold w; omega
  refine ⟨u,w,i.j%65536,⟨inside,by unfold w low; omega,by unfold low; omega⟩,
    ?_,by rw [gw,br],quot⟩
  unfold digit
  rw [gw,eq,rem,Int.emod_add_mul_ediv,show w%4=i.r%4 by unfold w; omega,
    show w/4%2=i.t by unfold w; omega,Int.emod_add_mul_ediv]

end Akita.StripAddress
