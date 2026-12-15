import Akita.ReverseQuotient

/-! I0291. Keep one short quotient across many zero intervals.
A sum on a group of keys excludes all wrong fine addresses. -/
namespace Akita.TiledPlateau
open Finset RoundTie
noncomputable section
variable {I : Type*} {p : ℕ} {J L S K a q D : ℤ}

/-- L is the additional key on the first side. -/
def window (L S K a : ℤ) :=
  a=L ∨ ∃ t r : ℤ, 0 ≤ t ∧ t < K ∧ 0 ≤ r ∧ r < L ∧ a=t*(S*L)+r

/--
id: F2023
from: [I0291, F2015, E02367]
keywords: [residual windows, quantization, separated support, integer bound]

There are no residuals strictly between the mark and the
first high window. Include the mark when bounding every term. -/
theorem support (hl : 0 < L) (hs : 1 < S) (hk : 0 < K)
    (h : window L S K a) :
    0 ≤ a ∧ a < K*(S*L) ∧ (a ≤ L ∨ S*L ≤ a) := by
  have sep : L < S*L := by nlinarith
  have pos : 0 < S*L := by omega
  rcases h with rfl | ⟨t,r,lo,hi,u,v,rfl⟩
  · exact ⟨by omega,by nlinarith,.inl le_rfl⟩
  have lim := mul_le_mul_of_nonneg_right (show t+1 ≤ K by omega) pos.le
  refine ⟨add_nonneg (mul_nonneg lo pos.le) u,by linarith,?_⟩
  by_cases m : t=0
  · left; rw [m,zero_mul,zero_add];omega
  right
  have := mul_le_mul_of_nonneg_right (show 1 ≤ t by omega) pos.le
  linarith

/--
id: F2024
from: [I0291, F0058, F2023, E02368, E02375]
keywords: [tile sum, nonnegative separation, modular lift, fine address, one sided bound]

A checked two-word sum forces every contributor into the low
window or onto the exceptional bin. The set may contain all marks. -/
theorem tile (hl : 0 < L) (hs : 1 < S) (hk : 0 < K)
    (t : Finset I) (r : I → ℤ) (h : ∀ i ∈ t, window L S K (r i))
    (B H u v M : ℤ) (hu : 0 ≤ u ∧ u < B) (hv : 0 ≤ v ∧ v < H)
    (fit : H*B ≤ S*L) (small : 2*M < p)
    (size : (#t : ℤ)*(K*(S*L)) ≤ M) (bound : S*L ≤ M)
    (eq : (∑ i ∈ t, (r i : ZMod p)) = u + (v : ZMod p)*B) :
    ∀ i ∈ t, r i ≤ L := by
  have d (i : I) (hi : i ∈ t) := support hl hs hk (h i hi)
  have non (i : I) (hi : i ∈ t) := (d i hi).1
  have cap : (∑ i ∈ t, r i) ≤ M := by
    apply le_trans _ size
    simpa using sum_le_sum (g:=fun _ => K*(S*L)) fun i hi => (d i hi).2.1.le
  have pos : 0 < B := by omega
  have lo : 0 ≤ u+v*B := add_nonneg hu.1 (mul_nonneg hv.1 pos.le)
  have max : u+v*B < S*L := by
    have h' := mul_le_mul_of_nonneg_right (show v+1 ≤ H by omega) pos.le
    linarith
  have he : (∑ i ∈ t, r i)=u+v*B := by
    apply Parity.no_wrap (p:=p) (M:=M)
    · rw [abs_of_nonneg (sum_nonneg non)]
      exact cap
    · rw [abs_of_nonneg lo];omega
    · exact small
    · push_cast
      exact eq
  intro i hi
  have sub := single_le_sum non hi
  have alt := (d i hi).2.2
  omega

/--
id: F2025
from: [I0291, F2024, E02375]
keywords: [honest tile, mixed radix, virtual remainder, all mark case]

A strict cap above R times the fine width allows arbitrary
groups of up to R keys, including a partial or all-mark group. -/
theorem honestTile (hl : 0 < L) (t : Finset I) (r : I → ℤ)
    (h : ∀ i ∈ t, 0 ≤ r i ∧ r i ≤ L) (B H R : ℤ) (pos : 0 < B)
    (num : (#t : ℤ) ≤ R) (room : R*L < H*B) :
    ∃ u v : ℤ, 0 ≤ u ∧ u < B ∧ 0 ≤ v ∧ v < H ∧ (∑ i ∈ t, r i) = u+v*B := by
  let z := ∑ i ∈ t, r i
  have lo : 0 ≤ z := sum_nonneg fun i hi => (h i hi).1
  have lim : z ≤ (#t : ℤ)*L := by
    simpa using sum_le_sum (g:=fun _ => L) fun i hi => (h i hi).2
  have hi := lim.trans (mul_le_mul_of_nonneg_right num hl.le)
  refine ⟨z%B,z/B,Int.emod_nonneg z pos.ne',Int.emod_lt_of_pos z pos,
    Int.ediv_nonneg lo pos.le,(Int.ediv_lt_iff_lt_mul pos).mpr (hi.trans_lt room),?_⟩
  rw [mul_comm,Int.emod_add_mul_ediv]

/--
id: F2026
from: [I0291, F0058, F2013, F2023, E02367]
keywords: [plateau gap, modular recovery, untrusted quotient]

After anchoring the score, the residual and the small code
identify the integer gap. The original source width is irrelevant. -/
theorem lift (hl : 0 < L) (hs : 1 < S) (hk : 0 < K)
    (h : window L S K a) (hq : -1 ≤ q ∧ q < J+S)
    (M : ℤ) (hd : |D| ≤ M) (cap : K*(S*L)+(J+S)*L ≤ M)
    (low : L ≤ M) (size : 2*M < p)
    (eq : (a : ZMod p)+(q : ZMod p)*L=D) : a+q*L=D := by
  have ha := support hl hs hk h
  have u := mul_le_mul_of_nonneg_right hq.1 hl.le
  have v := mul_le_mul_of_nonneg_right hq.2.le hl.le
  apply Parity.no_wrap (p:=p) (M:=M) _ hd size
  · push_cast; exact eq
  rw [abs_le]; constructor <;> linarith

/--
id: F2027
from: [I0291, F2012, F2023, F2024, F2026, E02367, E02368]
keywords: [zero plateau, floor division, fine decoding, optional maximum, grouped range]

Every accepted gap is nonnegative. The label determined by
the code is exact even when the large quotient was discarded. -/
theorem decode (hl : 0 < L) (hs : 1 < S) (hk : 0 < K)
    (e : ℤ → ℤ) (tail : ∀ j, J ≤ j → e j=0)
    (h : window L S K a) (hq : -1 ≤ q ∧ q < J+S)
    (narrow : q<J → a ≤ L) (matchMark : a=L ↔ q= -1) (eq : a+q*L=D) :
    0 ≤ D ∧ (q= -1 → D=0) ∧
    (if q= -1 then e 0 else e q)=e (D/L) := by
  by_cases m : q= -1
  · have z : D=0 := by rw [matchMark.mpr m,m] at eq; linarith
    simp [m,z]
  have ha := support hl hs hk h
  have nz : 0 ≤ q := by omega
  refine ⟨by rw [← eq];exact add_nonneg ha.1 (mul_nonneg nz hl.le),
    fun z => (m z).elim,?_⟩
  rw [if_neg m]
  have low : q ≤ D/L := (Int.le_ediv_iff_mul_le hl).mpr (by omega)
  by_cases f : q < J
  · have step := narrow f
    have ne := mt matchMark.mp m
    have lt : a < L := by omega
    have high : D/L < q+1 := (Int.ediv_lt_iff_lt_mul hl).mpr (by linarith)
    rw [show D/L=q by omega]
  rw [tail q (by omega),tail (D/L) (by omega)]

/--
id: F2028
from: [I0291, F2016, F2023, F2025, E02367, E02368]
keywords: [complete coverage, plateau compression, quotient modulo, distinguished zero]

Every gap in the specified interval has an encoding. The
coarse residue class supplies a window number and a short code. -/
theorem encode (hl : 0 < L) (hj : 0 ≤ J) (hs : 1 < S) (hk : 0 < K)
    (hd : 0 ≤ D ∧ D < (J+K*S)*L) (chosen : Bool) (zero : chosen → D=0) :
    ∃ q a : ℤ, -1 ≤ q ∧ q < J+S ∧ window L S K a ∧ a+q*L=D ∧
      (q<J → a ≤ L) ∧ (a=L ↔ q= -1) ∧ (q= -1 ↔ chosen) := by
  cases chosen
  · let j := D/L
    let r := D%L
    have j0 : 0 ≤ j := Int.ediv_nonneg hd.1 hl.le
    have cap : j < J+K*S := (Int.ediv_lt_iff_lt_mul hl).mpr hd.2
    have lo : 0 ≤ r := Int.emod_nonneg D hl.ne'
    have hi : r < L := Int.emod_lt_of_pos D hl
    have eq : r+L*j=D := Int.emod_add_mul_ediv D L
    simp only [Bool.false_eq_true,iff_false]
    by_cases h : j < J
    · exact ⟨j,r,by omega,by omega,.inr ⟨0,r,le_rfl,hk,lo,hi,by ring⟩,
        by linarith,fun _ => hi.le,by omega,by omega⟩
    have spos : 0 < S := by omega
    let t := (j-J)/S
    let q := J+(j-J)%S
    have t0 : 0 ≤ t := Int.ediv_nonneg (by omega) spos.le
    have tk : t < K := (Int.ediv_lt_iff_lt_mul spos).mpr (by omega)
    have q0 : J ≤ q := le_add_of_nonneg_right (Int.emod_nonneg _ spos.ne')
    have qc : q < J+S := add_lt_add_right (Int.emod_lt_of_pos _ spos) _
    have je : q+S*t=j := by
      dsimp [q,t]
      have := Int.emod_add_mul_ediv (j-J) S
      omega
    have ne : t*(S*L)+r ≠ L := by
      by_cases n : t=0
      · rw [n,zero_mul,zero_add]; omega
      have sep : L < S*L := by nlinarith
      have := mul_le_mul_of_nonneg_right (show 1 ≤ t by omega) (show 0 ≤ S*L by omega)
      linarith
    refine ⟨q,_,by omega,qc,.inr ⟨t,r,t0,tk,lo,hi,rfl⟩,?_,by omega,by omega,by omega⟩
    linear_combination eq+L*je
  · exact ⟨-1,L,le_rfl,by omega,.inl rfl,by rw [zero rfl];ring,
      fun _ => le_rfl,iff_of_true rfl rfl,iff_of_true rfl rfl⟩

/--
id: F2029
from: [I0291, F2027, E02368]
keywords: [crossed windows, wrong exponential, missing tile, counterexample]

Pairing an allowed high residual with an ordinary fine code
would move a true zero onto a nonzero address without the group test. -/
theorem crossed (hl : 0 < L) (hs : 1 < S) (hk : 1 < K)
    (_hj : 0 < J) (e : ℤ → ℤ) (nz : e (J-1) ≠ 0) (tail : ∀ j, J ≤ j → e j=0) :
    window L S K (S*L) ∧ S*L≠L ∧ e (J-1)≠e ((S*L+(J-1)*L)/L) := by
  rw [← add_mul,Int.mul_ediv_cancel _ hl.ne',tail _ (by omega : J ≤ S+(J-1))]
  exact ⟨.inr ⟨1,0,by decide,hk,by decide,hl,by ring⟩,by nlinarith,nz⟩

/--
id: F2030
from: [I0291, F2023, F2024, F2025, F2026, F2028, E02368, E02375, E02376]
keywords: [Q10, signed byte, tile capacity, clipped attention, authenticated bound]

The two layouts fit the prime and their honest gap and tile
intervals, including all-mark tiles. Use 128 and 256 cells respectively. -/
theorem sizes :
    (2:ℤ)*2^54 < P ∧ 63+192=255 ∧ 2307+1788=4095 ∧
    (761179291:ℤ) < (63+4*192)*2^20 ∧
    (1072693504:ℤ) < (2307+4686*1788)*128 ∧
    128*(2:ℤ)^20 < 2049*65536 ∧ 2049*65536 ≤ 192*(2:ℤ)^20 ∧
    (256:ℤ)*128 < 65536 ∧ (65536:ℤ) ≤ 1788*128 ∧
    128*(4*(192*(2:ℤ)^20)) ≤ 2^54 ∧ 256*(4686*(1788*128 : ℤ)) ≤ 2^54 ∧
    4*(192*(2:ℤ)^20)+255*2^20 ≤ 2^54 ∧
    4686*(1788*128 : ℤ)+4095*128 ≤ 2^54 ∧
    (128:ℤ)+4095 < 1788*128 := by decide

/--
id: F2031
from: [I0291, F2028, E02378]
keywords: [packing bound, plateau separation, affine digit, fixed label]

Gaps with bins spaced S apart force distinct residual keys
even when all codes for zero are available at each gap. -/
theorem separate (hl : 0 < L) {t t' r r' q' : ℤ}
    (hr : 0 ≤ r ∧ r < L) (hr' : 0 ≤ r' ∧ r' < L)
    (hq : J ≤ q ∧ q < J+S) (hq' : J ≤ q' ∧ q' < J+S)
    (same : (t*S+J-q)*L+r=(t'*S+J-q')*L+r') :
    t=t' ∧ r=r' := by
  have step (u v x y : ℤ) (xy : x < y+S) (ord : v < u) :
      v*S+J-y+1 ≤ u*S+J-x := by
    have := mul_le_mul_of_nonneg_right (show v+1 ≤ u by omega) (show 0 ≤ S by omega)
    linarith
  rcases lt_trichotomy t t' with l|e|g
  · have h := step t' t q' q (by omega) l
    have := mul_le_mul_of_nonneg_right h hl.le
    exfalso; linarith
  · have u : t*S+J-q=t'*S+J-q' := by
      rcases lt_trichotomy (t*S+J-q) (t'*S+J-q') with i|i|i
      · have := mul_le_mul_of_nonneg_right (show t*S+J-q+1 ≤ t'*S+J-q' by omega) hl.le
        exfalso;linarith
      · exact i
      · have := mul_le_mul_of_nonneg_right (show t'*S+J-q'+1 ≤ t*S+J-q by omega) hl.le
        exfalso;linarith
    rw [u] at same
    exact ⟨e,by omega⟩
  · have h := step t t' q q' (by omega) g
    have := mul_le_mul_of_nonneg_right h hl.le
    exfalso; linarith

/--
id: F2032
from: [I0291, F1988, F2031, E02378]
keywords: [alphabet lower bound, attained minimum, consecutive codes, exceptional bin]

Any finite alphabet containing the ordinary residuals on just
the sampled grid and one unused mark must have at least KL+1 keys. -/
theorem minimum {k l : ℕ} (hl : 0 < (l:ℤ)) (A : Finset ℤ) (m : ℤ) (hm : m ∈ A)
    (c : Fin k × Fin l → ℤ) (bounds : ∀ i, J ≤ c i ∧ c i < J+S)
    (code : ∀ i : Fin k × Fin l,
      ((i.1:ℕ):ℤ)*S*(l:ℤ)+(J-c i)*l+(i.2:ℕ) ∈ A.erase m) :
    k*l+1 ≤ #A := by
  let f (i : Fin k × Fin l) : ↥(A.erase m) :=
    ⟨((i.1:ℕ):ℤ)*S*(l:ℤ)+(J-c i)*l+(i.2:ℕ),code i⟩
  have inj : Function.Injective f := by
    intro i j h
    have hi : (i.2 : ℕ) < l := i.2.isLt
    have hj : (j.2 : ℕ) < l := j.2.isLt
    have eq := congrArg Subtype.val h
    dsimp [f] at eq
    obtain ⟨lft,rgt⟩ := separate hl (t:=(i.1:ℕ)) (t':=(j.1:ℕ)) (r:=(i.2:ℕ))
      (r':=(j.2:ℕ)) (by omega) (by omega) (bounds i) (bounds j) (by linarith)
    exact Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))
  have h := Fintype.card_le_of_injective f inj
  rw [Fintype.card_prod,Fintype.card_fin,Fintype.card_fin,Fintype.card_coe,
    card_erase_of_mem hm] at h
  have := card_pos.mpr (show A.Nonempty from ⟨m,hm⟩)
  omega

end
end Akita.TiledPlateau
