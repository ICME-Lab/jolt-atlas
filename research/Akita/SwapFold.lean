import Akita.UpperBank
import Akita.PrefixTerminal

/-! I0657. Swap the implicit digit according to the public band.
Keep its coefficient on the chronological prefix equal to one. -/
namespace Akita.SwapFold
open SharedDivisor RegisteredRow Finset
local instance : Fact (Nat.Prime RoundTie.P) := ⟨Carrier.prime64⟩

/--
id: F4497
from: [I0657, F0049, F0058, F2277, F4311]
keywords: [non-base mark, tagged width, prime subfield, separation]

A single non-base direction separates all twenty-one widths even
when the unmarked virtual value is an arbitrary base field element.
-/
theorem separate {F : Type*} [Field F] (ι : Z →+* F) (κ : F)
    (out : ∀ t : Z, ι t ≠ κ) (x y : Z) (a b : ℤ)
    (ha : 0 ≤ a ∧ a ≤ 20) (hb : 0 ≤ b ∧ b ≤ 20)
    (eq : ι x+ι ((a-16:ℤ):Z)*κ=ι y+ι ((b-16:ℤ):Z)*κ) :
    a=b ∧ x=y := by
  have e : ι ((a:Z)-(b:Z))*κ=ι (y-x) := by
    push_cast at eq
    rw [map_sub,map_sub] at eq
    rw [map_sub,map_sub]
    linear_combination eq
  have ab : (a:Z)=(b:Z) := by
    by_contra h
    apply out ((y-x)/((a:Z)-(b:Z)))
    have ne : ι ((a:Z)-(b:Z)) ≠ 0 := by
      intro z
      exact sub_ne_zero.mpr h (ι.injective (by simpa using z))
    rw [map_div₀,div_eq_iff ne,← e,mul_comm]
  have r := Parity.no_wrap (M:=20) (by rw [abs_le]; omega) (by rw [abs_le]; omega)
    (by norm_num [RoundTie.P]) ab
  rw [r] at eq
  exact ⟨r,ι.injective (add_right_cancel eq)⟩

/--
id: F4498
from: [I0657, E04675]
keywords: [binary intervals, shared table, slab packing, dyadic dictionary]

The upper endpoint of one width equals the next start. The
ordinary and smaller tagged alphabets total two slabs minus one key.
-/
theorem slots (k i : ℕ) (hk : k ≤ 20) (hi : i < 2^k) :
    let a := 2^k-1+i
    2^k-1 ≤ a ∧ a < 2^(k+1)-1 ∧ a < 32*65536-1 ∧
    (k < 16 → a < 65536-1) ∧ (k=16 → 65536-1 ≤ a ∧ a < 2*65536-1) := by
  have p : 0 < (2:ℕ)^k := by positivity
  have t : (2:ℕ)^k ≤ 2^20 := Nat.pow_le_pow_right (by decide) hk
  dsimp only
  rw [pow_succ]
  refine ⟨by omega,by omega,by omega,?_,?_⟩
  · intro h
    have : (2:ℕ)^k ≤ 2^15 := Nat.pow_le_pow_right (by decide) (by omega)
    omega
  · rintro rfl
    omega

/--
id: F4499
from: [I0657, F1749, F3509, F4016]
keywords: [honest direction, mixed radix, overlapping intervals, zero stride]

The registered biased interval always has the two digits. This
includes the base point with a zero upper digit.
-/
theorem image (p : Point) (R : ℤ) :
    low p.d R ↔ ∃ u l, low p.m u ∧ low 65536 l ∧ R=p.c*u+l := by
  rcases p.band with ⟨hm,hc,_⟩|⟨hm,ha,hb,_⟩
  · rw [show p.d = 65536 by simp [Point.d,RadiusLadder.valueAt,hm,hc],hm,hc]
    constructor
    · intro h
      exact ⟨0,R,by unfold low; omega,h,by ring⟩
    · rintro ⟨_,l,_,hl,e⟩
      rw [e,zero_mul,zero_add]
      exact hl
  have step : 0 < p.c := lt_of_lt_of_le (RadiusLadder.start _ hm).1 ha
  rw [show p.d=65536+p.c*(p.m-1) by unfold Point.d RadiusLadder.valueAt; ring,
      ← IntervalStride.image _ _ _ _ (by omega) ⟨step,hb⟩]
  constructor
  · rintro ⟨u,l,r,h⟩
    exact ⟨u,_,⟨l,by omega⟩,h,by ring⟩
  rintro ⟨u,l,⟨a,b⟩,hl,eq⟩
  exact ⟨u,a,by omega,by rwa [eq,add_sub_cancel_left]⟩

/--
id: F4500
from: [I0657, F0049, F0058, F3509, F4016]
keywords: [invertible stride, public denominator, base field, wide direction]

The inverse used in a wide band exists already in the base field.
-/
theorem unit (p : Point) (wide : 16 < p.k) : (p.c:Z) ≠ 0 := by
  have big : 1 < p.m := by rw [p.exp]; exact one_lt_pow₀ (by decide) (by omega)
  obtain ⟨hm,ha,hb,_⟩ := p.band.resolve_left (by omega)
  have pos : 0 < p.c := lt_of_lt_of_le (RadiusLadder.start _ hm).1 ha
  intro h
  have e := Parity.no_wrap (a:=p.c) (b:=0) (p:=RoundTie.P) (M:=65536)
    (by rw [abs_le]; omega) (by decide) (by norm_num [RoundTie.P]) (by simpa using h)
  omega

def residual (p : Point) (h : ℤ) (X : Z) := X-((p.d*h-p.d/2:ℤ):Z)

noncomputable def accepted (p : Point) (h : ℤ) (X : Z) :=
  ∃ u l : ℤ, low p.m u ∧ low 65536 l ∧
    if p.k ≤ 16 then (l:Z) = residual p h X-p.c*(u:Z)
    else (u:Z) = (residual p h X-l)/(p.c:Z)

/--
id: F4501
from: [I0657, F0049, F4500, E04675]
keywords: [virtual quotient, virtual remainder, swap, short digit]

At most twenty bits are needed by the virtual word in the specified
bands. The complementary early word fits a physical unsigned slot.
-/
theorem digits (p : Point) (h : ℤ) (X : Z) (band : p.k ≤ 20) :
    accepted p h X ↔
      ∃ u l : ℤ, low p.m u ∧ low 65536 l ∧
        low 65536 (if p.k ≤ 16 then u else l) ∧
        low (2^20) (if p.k ≤ 16 then l else u) ∧
        residual p h X=((p.c*u+l:ℤ):Z) := by
  have cap : p.m ≤ 2^20 := by rw [p.exp]; exact pow_le_pow_right₀ (by decide) band
  have eq (u l : ℤ) :
      (if p.k ≤ 16 then (l:Z) = residual p h X-p.c*(u:Z)
       else (u:Z) = (residual p h X-l)/(p.c:Z)) ↔ residual p h X=((p.c*u+l:ℤ):Z) := by
    push_cast
    split
    · rw [eq_sub_iff_add_eq,add_comm,eq_comm]
    · rename_i a
      rw [eq_div_iff (unit _ (by omega)),eq_sub_iff_add_eq,mul_comm,eq_comm]
  constructor
  · rintro ⟨u,l,hu,hl,ok⟩
    refine ⟨u,l,hu,hl,?_,?_,(eq u l).mp ok⟩
    · split
      · rename_i a
        have r : p.m ≤ 2^16 := by rw [p.exp]; exact pow_le_pow_right₀ (by decide) a
        unfold low at *
        omega
      · exact hl
    · split <;> unfold low at * <;> omega
  rintro ⟨u,l,hu,hl,_,_,ok⟩
  exact ⟨u,l,hu,hl,(eq u l).mpr ok⟩

/--
id: F4502
from: [I0657, F0049, F3039, F4016, F4421, F4499, F4500, F4501]
keywords: [local lift, completeness, exact rounding, prefix source]

Passing the two selected memberships is equivalent to a short
integer preimage of the given coordinate with the promised rounding.
-/
theorem source (p : Point) (h : ℤ) (X : Z) (band : p.k ≤ 20) (short : |h| ≤ 98304) :
    accepted p h X ↔ ∃ x : ℤ, (x:Z)=X ∧ |x| < 2^57 ∧ RadiusCrossing.rn x p.d=h := by
  rw [digits _ _ _ band]
  constructor
  · rintro ⟨u,l,hu,hl,_,_,e⟩
    have cap := FinePrefix.candidate p h u l short hu hl
    refine ⟨_,?_,cap.1,cap.2.2⟩
    rw [show p.d*h+p.c*u+l-p.d/2=p.d*h-p.d/2+(p.c*u+l) by ring,Int.cast_add,← e]
    unfold residual
    ring
  rintro ⟨x,rfl,_,hr⟩
  have a := (RadiusCrossing.nearest x p.d h (by have := (grid p).1; omega)).mp hr
  obtain ⟨u,l,hu,hl,e⟩ := (image p (x+p.d/2-p.d*h)).mp (by unfold low; omega)
  rw [← digits _ _ _ band]
  by_cases k : p.k ≤ 16
  · refine ⟨u,l,hu,hl,?_⟩
    rw [if_pos k]
    unfold residual
    have t := congrArg (fun z : ℤ => (z:Z)) e
    push_cast at t ⊢
    linear_combination -t
  · refine ⟨u,l,hu,hl,?_⟩
    rw [if_neg k,eq_div_iff (unit _ (by omega))]
    unfold residual
    have t := congrArg (fun z : ℤ => (z:Z)) e
    push_cast at t ⊢
    linear_combination -t

section
open PrefixTerminal
variable {F I J S : Type} [Field F]

/--
id: F4503
from: [I0657, F3558, E04676]
keywords: [linear demand, scaled digit, cross term, energy, implicit residual]

Move the inverse into the linear weight before the row reduction.
The same T now participates in the cross and the linear demand.
-/
theorem fold (X H d q A T V β w₀ a b : F)
    (nz : β ≠ 0) (rest : T=β*V) (input : X=d*H-q+A+T) :
    T*(w₀/β+b*H)+H*(a*H+b*(A-q)) = w₀*V+a*H^2+b*H*(X-d*H) := by
  rw [input,rest]
  field_simp
  ring

/--
id: F4504
from: [I0657, F3562, F4503]
keywords: [chronological state, suffix weights, transpose, common point, mixed width]

A common terminal on T pays the original embedding and update
weights. The whole local correction must be evaluated as an array.
-/
theorem terminal [Fintype I] [Fintype J] [Fintype S] [LinearOrder S]
    (p : I → F) (c : J → F) (e : I → J → F) (n t a : S → I → J → F) (z : S → F)
    (ok : ∀ s i j, t s i j=state e n s i j-a s i j) :
    ∑ s, z s*cell p c (t s) =
      (∑ s, z s)*cell p c e + ∑ l, suffix z l*cell p c (n l) -
        ∑ s, z s*cell p c (a s) := by
  rw [← PrefixTerminal.transpose,← sum_sub_distrib]
  apply sum_congr rfl
  intro s _
  simp only [cell,ok,mul_sub,sum_sub_distrib]

/--
id: F4505
from: [I0657, E04675, E04676]
keywords: [stride reciprocal, hidden denominator, direction, parity]

A supplied reciprocal removes the product with the stride from
the wide virtual read. The parity parameter ε is the parity of d.
-/
theorem reciprocal (X H L d B m c v j ε : F)
    (scale : d=B+(m-1)*c) (unitC : v*c=1) :
    v*(X+j*(d-ε)-d*H-L) =
      v*(X+j*(B-ε)-B*H-L)+(m-1)*(j-H) := by
  rw [scale]
  linear_combination (m-1)*(j-H)*unitC
end

/--
id: F4506
from: [I0657, F4269, F4488, E04677]
keywords: [subalphabet, marked count columns, repeated keys, 4B, layout]

Charge one tagged key per narrow or middle row coordinate, none
at exactly sixteen bits, and three at each bank coordinate. This
excludes ordinary occurrences and any other non-base tags.
-/
theorem mass {I : Type*} (s : Finset I) (m : I → ℕ) (n tagged bank : ℕ)
    (shape : n ≤ 1024) (rows : tagged+bank ≤ 73*n)
    (total : ∑ i ∈ s, m i = 152064*n+2560*(tagged+3*bank)) :
    32+31*15 ≤ (512:ℕ) ∧ (∑ i ∈ s, m i/2^15) ≤ 22272 ∧
      (bank ≤ 204 → (∑ i ∈ s, m i) ≤ 348123136 ∧ (∑ i ∈ s, m i/2^15) ≤ 10623) := by
  have q := (CountPlanes.splitMass s m (2^15) (by decide)).1
  omega

end Akita.SwapFold
