import Akita.RadiusDigits

/-! I0449. Preserve the accepted vector while computing every low word
from a unit coefficient on its input. A nonzero pivot gets a shorter
ordinary interval. Exact energy makes the choice of time immaterial. -/
namespace Akita.RadiusPivot
open Finset SharedDivisor RadiusCrossing RadiusDigits

def slack (d z : ℤ) : ℤ :=
  if 0 < z then 65535 - (d/2 - (d-65535)/2) else d/2 - (d-65535)/2
def len (d z : ℤ) := 65535*|z|+slack d z
def offset (d z : ℤ) := if 0 < z then d-len d z else 0
def extra (d z h a : ℤ) := offset d z + (|z|-1)*h + (slack d z-1)*a
def special (d x z : ℤ) : Prop :=
  ∃ h a r : ℤ, low 65536 h ∧ low 2 a ∧ low 65536 r ∧
    (x : ZMod RoundTie.P) = ((d*z-d/2+extra d z h a+r : ℤ) : ZMod RoundTie.P)
def usual (d D x z : ℤ) : Prop :=
  ∃ h a r : ℤ, low 65536 h ∧ low 65536 a ∧ low 65536 r ∧
    (x : ZMod RoundTie.P) = ((D*z-D/2+stride d D*h+mid d*a+r : ℤ) : ZMod RoundTie.P)

def test (x z : I → ℤ) (t : ℕ) : Prop :=
  let d := divAt t 128
  let p := pivot t
  let E := ∑ i, (z i)^2
  t < last ∧ 1540000000 < d ∧ E ≤ budget ∧
    ((E = budget ∧ ∀ i, usual d (divAt t i) (x i) (z i)) ∨
     (0 < |z p| ∧ budget < E+2*|z p|+1 ∧ special d (x p) (z p) ∧
       ∀ i, i ≠ p → usual d (divAt t i) (x i) (z i)))

/--
id: F3058
from: [I0449, F3039, E03177]
keywords: [nearest rounding, sign preservation, signed division]

Every rounded nonzero code has the sign of its numerator. -/
theorem sign (x d : ℤ) (hd : 0 < d) :
    (0 ≤ x → 0 ≤ rn x d) ∧ (x ≤ 0 → rn x d ≤ 0) := by
  have h := (nearest x d _ hd).mp rfl
  constructor
  · intro hx
    by_contra! e
    linarith only [hx,h.2,hd,mul_le_mul_of_nonneg_left (show rn x d ≤ -1 by omega) hd.le]
  · intro hx
    by_contra! e
    linarith only [hx,h.1,hd,mul_le_mul_of_nonneg_left (show 1 ≤ rn x d by omega) hd.le]

/--
id: F3059
from: [I0449, F3040, F3041, F3058, E03177]
keywords: [energy plateau, uniqueness, coordinatewise monotonicity]

Equal energies at two ordered times imply identical signed codes. -/
theorem plateau (x : I → ℤ) {s t : ℕ} (st : s ≤ t) (ht : t ≤ last)
    (e : energy x s = energy x t) : code x s = code x t := by
  have h (i : I) : |code x s i| ≤ |code x t i| :=
    mag _ _ _ (lt_of_lt_of_le (by decide) (grid t ht i).1) (by unfold divAt; omega)
  have le (i : I) : (code x s i)^2 ≤ (code x t i)^2 := by
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (h i) 2
  funext i
  have eq : |code x s i| = |code x t i| := by
    by_contra ne
    have a := lt_of_le_of_ne (h i) ne
    have q : (code x s i)^2 < (code x t i)^2 := by
      rw [← sq_abs,← sq_abs (code x t i)]
      nlinarith only [a,abs_nonneg (code x s i)]
    have bad : energy x s < energy x t :=
      sum_lt_sum (fun j _ => le j) ⟨i,mem_univ i,q⟩
    exact (ne_of_lt bad) e
  have u := sign (x i) (divAt s i) (lt_of_lt_of_le (by decide) (grid s (st.trans ht) i).1)
  have v := sign (x i) (divAt t i) (lt_of_lt_of_le (by decide) (grid t ht i).1)
  unfold code at eq ⊢
  rcases le_total 0 (x i) with p|p
  · rwa [abs_of_nonneg (u.1 p),abs_of_nonneg (v.1 p)] at eq
  · rwa [abs_of_nonpos (u.2 p),abs_of_nonpos (v.2 p),neg_inj] at eq

/--
id: F3060
from: [I0449, F3039, F3058, E03173, E03177]
keywords: [pivot, nearest quotient, half tie, interval intersection]

The two adjacent nearest-quotient tests reduce to a single interval,
including both signs and both parities of the divisor. -/
theorem cut (d x z : ℤ) (hd : 1540000000 < d) (hz : 0 < |z| ∧ |z| ≤ 23170) :
    low (len d z) (x+d/2-d*z-offset d z) ↔
      rn x d = z ∧ |rn x (d-65535)| = |z|+1 := by
  have a : 0 < d-65535 := by omega
  have s := sign x d (by omega)
  have w := sign x (d-65535) a
  rcases lt_or_gt_of_ne (show z ≠ 0 from abs_pos.mp hz.1) with n|p
  · rw [show (rn x d = z ∧ |rn x (d-65535)| = |z|+1) ↔
          (rn x d = z ∧ rn x (d-65535) = z-1) by
            rw [abs_of_neg n]
            constructor
            · rintro ⟨e,b⟩
              have y := w.2 (by by_contra! bad; have := s.1 bad.le; omega)
              rw [abs_of_nonpos y] at b
              exact ⟨e,by omega⟩
            · rintro ⟨e,b⟩
              rw [b,abs_of_neg (show z-1<0 by omega)]
              exact ⟨e,by omega⟩]
    rw [nearest _ _ _ (by omega),nearest _ _ _ a]
    simp only [offset,len,slack,if_neg (not_lt.mpr n.le),abs_of_neg n,low] at hz ⊢
    rw [show (d-65535)*(z-1) = d*z-d-65535*z+65535 by ring]
    omega
  · rw [show (rn x d = z ∧ |rn x (d-65535)| = |z|+1) ↔
          (rn x d = z ∧ rn x (d-65535) = z+1) by
            rw [abs_of_pos p]
            constructor
            · rintro ⟨e,b⟩
              have y := w.1 (by by_contra! bad; have := s.2 bad.le; omega)
              rw [abs_of_nonneg y] at b
              exact ⟨e,b⟩
            · rintro ⟨e,b⟩
              rw [b,abs_of_pos (show 0<z+1 by omega)]
              exact ⟨e,rfl⟩]
    rw [nearest _ _ _ (by omega),nearest _ _ _ a]
    simp only [offset,len,slack,if_pos p,abs_of_pos p,low] at hz ⊢
    rw [show (d-65535)*(z+1) = d*z+d-65535*z-65535 by ring]
    omega

/--
id: F3061
from: [I0449, F1749, E03177]
keywords: [overlapping intervals, pivot, full limb, binary offset]

A short binary shift covers the extra slack. The outer stride
can vanish, including the case in which the current magnitude is one. -/
theorem cover (d z y : ℤ) (hz : 0 < |z| ∧ |z| ≤ 23170) :
    (∃ h a : ℤ, low 65536 h ∧ low 2 a ∧
      low 65536 (y-(|z|-1)*h-(slack d z-1)*a)) ↔ low (len d z) y := by
  have c : 32767 ≤ slack d z ∧ slack d z ≤ 32768 := by
    unfold slack
    split_ifs <;> omega
  let b := 65536+(slack d z-1)*1
  have inner (u : ℤ) : (∃ a, low 2 a ∧ low 65536 (u-(slack d z-1)*a)) ↔ low b u := by
    unfold b
    rw [← IntervalStride.image 65536 1 (slack d z-1) u (by decide) ⟨by omega,by omega⟩]
    unfold IntervalStride.enc
    exact ⟨fun ⟨a,⟨ha,hb⟩,hr⟩ => ⟨a,ha,by omega,hr⟩,
      fun ⟨a,ha,hb,hr⟩ => ⟨a,⟨ha,by omega⟩,hr⟩⟩
  have outer : IntervalStride.enc b 65535 (|z|-1) y ↔ low (len d z) y := by
    have e : len d z = b+(|z|-1)*65535 := by unfold len b; ring
    rw [e]
    by_cases h : |z|=1
    · simp only [h,sub_self,zero_mul,add_zero,IntervalStride.enc,sub_zero]
      exact ⟨fun ⟨_,_,_,p⟩ => p,fun p => ⟨0,le_rfl,by decide,p⟩⟩
    · exact IntervalStride.image _ _ _ _ (by decide) ⟨by omega,by unfold b; omega⟩
  rw [← outer]
  constructor
  · rintro ⟨h,a,⟨l,r⟩,ha,hr⟩
    exact ⟨h,l,by omega,(inner _).mp ⟨a,ha,hr⟩⟩
  · rintro ⟨h,l,r,v⟩
    obtain ⟨a,u,w⟩ := (inner _).mpr v
    exact ⟨h,a,⟨l,by omega⟩,u,w⟩

/--
id: F3062
from: [I0449, F3050, F3060, F3061, E03177]
keywords: [Akita fp64, pivot, modular lift, virtual remainder]

The pivot relation authenticates both neighboring quotients using only
one field equality involving the raw numerator. -/
theorem field (d x z : ℤ) (hd : 1540000000 < d) (hi : d ≤ 2^48)
    (hx : |x| ≤ 5000000*2^40) (hz : 0 < |z| ∧ |z| ≤ 23170) :
    special d x z ↔ rn x d = z ∧ |rn x (d-65535)| = |z|+1 := by
  rw [← cut d x z hd hz]
  constructor
  · rintro ⟨h,a,r,hh,ha,hr,m⟩
    have ok : low (len d z) (extra d z h a+r-offset d z) :=
      (cover _ _ _ hz).mp ⟨h,a,hh,ha,by
        rwa [show extra d z h a+r-offset d z-(|z|-1)*h-(slack d z-1)*a=r by unfold extra; ring]⟩
    have cap : |d*z| ≤ (2:ℤ)^48*23170 := by
      rw [abs_mul,abs_of_pos (show 0<d by omega)]
      exact mul_le_mul hi hz.2 (abs_nonneg _) (by decide)
    have narrow : 0 ≤ extra d z h a+r ∧ extra d z h a+r < d := by
      have l : len d z ≤ d := by unfold len slack; split_ifs <;> omega
      unfold low offset at ok
      split_ifs at ok <;> omega
    rw [ZMod.intCast_eq_intCast_iff_dvd_sub] at m
    rw [abs_le] at hx cap
    have := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs m (by norm_num [RoundTie.P]; omega)
    unfold low at ok ⊢
    omega
  · intro h
    obtain ⟨u,a,hu,ha,hr⟩ := (cover _ _ _ hz).mpr h
    refine ⟨u,a,_,hu,ha,hr,?_⟩
    unfold extra
    congr 1
    ring

/--
id: F3063
from: [I0449, F3041, F3046, E03177]
keywords: [pivot, energy jump, successor budget]

Once the pivot moves out by one the increase in energy is determined
by the old code alone. -/
theorem incr (x : I → ℤ) (t : ℕ) (ht : t < last)
    (b : |code x (t+1) (pivot t)| = |code x t (pivot t)|+1) :
    energy x (t+1) = energy x t + 2*|code x t (pivot t)|+1 := by
  let p := pivot t
  have same : ∀ i ∈ univ.erase p, (code x (t+1) i)^2 = (code x t i)^2 := by
    intro i hi
    have h : i ≠ pivot t := (mem_erase.mp hi).1
    rw [code,(grid t ht.le i).2.2.2.2.2,if_neg h]
    rfl
  have v : (code x (t+1) p)^2 = (code x t p)^2+2*|code x t p|+1 := by
    change |code x (t+1) p| = |code x t p|+1 at b
    rw [← sq_abs,b,← sq_abs (code x t p)]
    ring
  unfold energy
  rw [← sum_erase_add _ _ (mem_univ p), sum_congr rfl same,
      ← sum_erase_add _ (fun i => (code x t i)^2) (mem_univ p),v]
  change _ = _ + 2*|code x t p|+1
  ring

/--
id: F3064
from: [I0449, F3041, F3044, F3046, F3050, F3062, F3063, E03177]
keywords: [replacement check, signed quotient, scalar norm, radius crossing]

Characterize the entire reduced relation. Exact energy can certify an
earlier time. Every other accepted time must be the unique crossing. -/
theorem accepts (x z : I → ℤ) (t : ℕ) (hx : ∀ i, |x i| ≤ 5000000*2^40)
    (he : epsMin ≤ x 128) :
    test x z t ↔ t < last ∧ z = code x t ∧ (energy x t = budget ∨ pass x t) := by
  let p := pivot t
  let d := divAt t 128
  have cap (w : I → ℤ) (h : ∑ i, (w i)^2 ≤ budget) (i : I) : |w i| ≤ 23170 := by
    have b : (w i)^2 ≤ budget :=
      (single_le_sum (f:=fun j => (w j)^2) (fun _ _ => sq_nonneg _) (mem_univ i)).trans h
    by_contra! big
    have l := pow_le_pow_left₀ (by decide : (0:ℤ) ≤ 23171)
      (show 23171 ≤ |w i| by omega) 2
    rw [sq_abs] at l
    unfold budget at b
    omega
  have main (ht : t < last) (hd : 1540000000 < d)
      (b : ∑ i, (z i)^2 ≤ budget) (i : I) :
      usual d (divAt t i) (x i) (z i) ↔ code x t i = z i := by
    have u := grid t ht.le 128
    exact RadiusDigits.lift _ _ _ _ hd.le u.2.1 u.2.2.1 (grid t ht.le i).2.2.2.1
      (hx i) ((cap z b i).trans (by decide))
  have edge (ht : t < last) (hd : 1540000000 < d)
      (b : ∑ i, (z i)^2 ≤ budget) (nz : 0 < |z p|) :
      special d (x p) (z p) ↔
        code x t p = z p ∧ |code x (t+1) p| = |z p|+1 := by
    have fp : divAt t p = d := (grid t ht.le p).2.2.2.2.1
    unfold code
    rw [(grid t ht.le p).2.2.2.2.2,if_pos rfl,fp]
    exact field _ _ _ hd (grid t ht.le 128).2.1 (hx p) ⟨nz,cap z b p⟩
  constructor
  · rintro ⟨ht,hd,b,⟨eq,m⟩|⟨nz,o,j,m⟩⟩
    · have ez : z = code x t := funext fun i => ((main ht hd b i).mp (m i)).symm
      refine ⟨ht,ez,Or.inl ?_⟩
      unfold energy
      rwa [← ez]
    · obtain ⟨e,g⟩ := (edge ht hd b nz).mp j
      have ez : z = code x t := by
        funext i
        by_cases f : i=p
        · rw [f,e]
        · exact ((main ht hd b i).mp (m i f)).symm
      refine ⟨ht,ez,Or.inr ⟨ht,?_,?_⟩⟩
      · unfold energy
        rwa [← ez]
      · rw [← e] at g
        rw [incr _ _ ht g]
        unfold energy
        rw [← ez]
        exact o
  · rintro ⟨ht,ez,e⟩
    have b : ∑ i, (z i)^2 ≤ budget := by
      rw [ez]
      change energy x t ≤ budget
      exact e.elim (fun h => h.le) (fun h => h.2.1)
    have u : energy x t ≤ budget := by unfold energy; rwa [← ez]
    have hd := (room x t ht.le he u).1
    have m (i : I) := (main ht hd b i).mpr (by rw [ez])
    refine ⟨ht,hd,b,?_⟩
    by_cases h : energy x t = budget
    · exact Or.inl ⟨by rw [ez]; exact h,m⟩
    have a := e.resolve_left h
    have v := (deficit x t he a).2.2
    have j : budget < energy x t+2*|code x t p|+1 := by
      rw [← incr x t ht v]
      exact a.2.2
    have nz : 0 < |z p| := by rw [ez]; omega
    refine Or.inr ⟨nz,?_,(edge ht hd b nz).mpr ?_,fun i _ => m i⟩
    · rw [ez]
      exact j
    · rw [ez]
      exact ⟨rfl,v⟩

/--
id: F3065
from: [I0449, F3042, F3045, F3059, F3064, E03177]
keywords: [canonical output, virtual raw read, uniqueness, plateau]

The reduced relation accepts exactly the original output vector,
including a run of equal energies ending with a zero pivot. -/
theorem unique (x : I → ℤ) (hx : ∑ i, (x i)^2 ≤ (5000000*2^40)^2)
    (he : epsMin ≤ x 128) :
    ∃ t, pass x t ∧ ∀ z, (∃ s, test x z s) ↔ z = code x t := by
  obtain ⟨t,a,un⟩ := existsUnique x hx he
  have b (i : I) : |x i| ≤ 5000000*2^40 := by
    have q : (x i)^2 ≤ (5000000*2^40)^2 :=
      (single_le_sum (f:=fun j => (x j)^2) (fun _ _ => sq_nonneg _) (mem_univ i)).trans hx
    rw [← sq_abs] at q
    nlinarith only [q,abs_nonneg (x i)]
  refine ⟨t,a,fun z => ⟨?_,fun e => ⟨t,(accepts x z t b he).mpr ⟨a.1,e,Or.inr a⟩⟩⟩⟩
  rintro ⟨s,h⟩
  obtain ⟨hs,ez,eq|ok⟩ := (accepts x z s b he).mp h
  · have st : s ≤ t := by
      by_contra! bad
      have g := monotone x (show t+1 ≤ s by omega) hs.le
      have := a.2.2
      omega
    have g := monotone x st a.1.le
    have u := a.2.1
    exact ez.trans (plateau x st a.1.le (by omega))
  · rwa [un s ok] at ez

/--
id: F3066
from: [I0449, F3051, F3062, E03173, E03177]
keywords: [projected remainder, low digit, pivot correction, separability]

The change to the projected expression depends only on previously
committed scalars. The raw numerator disappears from the correction. -/
theorem correction (d x z h a : ℤ) (lo : 1540000000 ≤ d) (hi : d ≤ 2^48)
    (con : d%65535=1) :
    65535*(x+d/2-d*z-extra d z h a) =
      65535*(x+d/2-mid d*a)+width d*h-d*(65535*z+h) +
        65535*(stride d d*h+mid d*a-extra d z h a) := by
  rw [← RadiusDigits.clear _ _ _ _ _ _ lo hi con (Or.inl rfl)]
  ring

end Akita.RadiusPivot
