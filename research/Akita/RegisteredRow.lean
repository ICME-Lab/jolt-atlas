import Akita.RadiusLadder
import Akita.EnergyGuard

/-! I0601. A deterministic reduction of modular direction certificates to
the registered first passing scale. No restriction on how the witness
was computed is used. -/
namespace Akita.RegisteredRow
open Finset RadiusLadder DiscreteRadius LowEnergy Residue
abbrev Z := ZMod RoundTie.P
abbrev eps : ℤ := 4295*2^46

structure Point where
  k : ℕ
  m : ℤ
  c : ℤ
  a : ℤ
  exp : m = 2^k
  bits : k ≤ 24
  band : (m = 1 ∧ c = 0 ∧ a = 0) ∨
    (2 ≤ m ∧ initial m ≤ c ∧ c ≤ 65536 ∧ a = before m c)
  cap : valueAt m c < 2^40

def Point.d (p : Point) := valueAt p.m p.c

/--
id: F4016
from: [I0601, F3509, F3511]
keywords: [dyadic scale, signed word, terminal interval, last grid point]

At 24 bits the upper endpoint is excluded. Integer spacing removes
almost the entire half-word rounding allowance from the crude bound.
-/
theorem grid (p : Point) :
    65536 ≤ p.d ∧ p.d ≤ 2^40-2^24+1 ∧ 0 ≤ p.a ∧ p.a < p.d ∧
    p.d-p.a ≤ 2^25 ∧ p.d ≤ 65536*p.m ∧ 0 ≤ p.c ∧ p.c ≤ 65536 := by
  have cap := p.cap
  unfold Point.d
  rcases p.band with ⟨e,u,v⟩|⟨h,i,j,a⟩
  · simp [valueAt,e,u,v]
  have g := gap p.m p.c h ⟨i,j⟩
  dsimp only at g
  have pos := (start p.m h).1
  have dm : p.m ≤ 2^24 := p.exp ▸ pow_le_pow_right₀ (by decide : (1:ℤ) ≤ 2) p.bits
  have last : valueAt p.m p.c ≤ 2^40-2^24+1 := by
    rcases p.bits.eq_or_lt with e|lt
    · have top : p.m = 2^24 := p.exp.trans (by rw [e])
      unfold valueAt at cap ⊢
      rw [top] at cap ⊢
      omega
    · have small : p.m ≤ 2^23 := by
        rw [p.exp]
        exact pow_le_pow_right₀ (by decide : (1:ℤ) ≤ 2) (by omega)
      omega
  omega

/--
id: F4017
from: [I0601, F3511, F4016]
keywords: [dyadic ladder, first passing scale, adjacent divisor, trimmed band]

Every smaller admitted scale is at most the reported predecessor.
This includes the transition across the trimmed start of a band.
-/
theorem adjacent (p t : Point) (lt : t.d < p.d) : t.d ≤ p.a := by
  obtain ⟨pd,_,_,_,_,pm,_,_⟩ := grid p
  obtain ⟨td,_,_,_,_,tm,_,_⟩ := grid t
  rcases p.band with ⟨e,_,_⟩|⟨h,i,j,a⟩
  · omega
  have pa : 32768*p.m ≤ p.a := a.symm ▸ (gap _ _ h ⟨i,j⟩).1
  rcases lt_trichotomy t.k p.k with low|eq|high
  · have smaller : 2*t.m ≤ p.m := by
      rw [t.exp,p.exp,← pow_succ']
      exact pow_le_pow_right₀ (by decide : (1:ℤ) ≤ 2) low
    omega
  · have same : t.m = p.m := by rw [t.exp,p.exp,eq]
    rcases t.band with ⟨e,_,_⟩|⟨_,s,_,_⟩
    · omega
    unfold Point.d at lt ⊢
    rw [same] at s lt ⊢
    unfold valueAt at lt ⊢
    have less : t.c < p.c := by
      by_contra! ne
      have := mul_le_mul_of_nonneg_left ne (show 0 ≤ p.m-1 by omega)
      omega
    have ne : p.c ≠ initial p.m := by omega
    rw [a,before,if_neg ne,valueAt]
    have z := mul_le_mul_of_nonneg_left (show t.c+1 ≤ p.c by omega) (show 0 ≤ p.m-1 by omega)
    rw [mul_add,mul_one] at z
    omega
  · have larger : 2*p.m ≤ t.m := by
      rw [t.exp,p.exp,← pow_succ']
      exact pow_le_pow_right₀ (by decide : (1:ℤ) ≤ 2) high
    rcases t.band with ⟨e,_,_⟩|⟨r,s,u,v⟩
    · omega
    have gt := gap _ _ r ⟨s,u⟩
    dsimp only at gt
    unfold Point.d at lt pm
    omega

/--
id: F4018
from: [I0601, F4016]
keywords: [residual state, centered digit, signed rounding, domain, base scale]

A signed word and both checked digits imply the exact half-open
remainder interval and strict reference domain even at the base scale.
-/
theorem decode (p : Point) (x h u l : ℤ) (bh : |h| ≤ 32768)
    (bu : 0 ≤ u ∧ u < p.m) (bl : 0 ≤ l ∧ l < 65536)
    (eq : x = p.d*h + p.c*u + l - p.d/2) :
    (-p.d ≤ 2*(x-p.d*h) ∧ 2*(x-p.d*h) < p.d) ∧ |x| ≤ 2^55-8355840 := by
  obtain ⟨lo,hi,_,_,_,_,cp,_⟩ := grid p
  have pos := mul_nonneg cp bu.1
  have top := mul_le_mul_of_nonneg_left (show u ≤ p.m-1 by omega) cp
  have recov : p.d = 65536+p.c*(p.m-1) := by rw [Point.d,valueAt,mul_comm p.c]
  have prod : |p.d*h| ≤ p.d*32768 := by
    rw [abs_mul,abs_of_nonneg (show 0 ≤ p.d by omega)]
    exact mul_le_mul_of_nonneg_left bh (by omega)
  rw [abs_le] at prod
  rw [abs_le]
  omega

def changeScore (x h j : Row) (a : ℤ) := 2*dot j (error x h a)-a*energy j

/--
id: F4019
from: [I0601, F4016]
keywords: [predecessor witness, sparse change, signed moment, adjacent scale]

The magnitude of a predecessor improvement is small even for a dense
jump vector. Only the per-coordinate jump bound and spacing are used.
-/
theorem delta (p : Point) (x h j : Row) (hb : ∀ i, |h i| ≤ 32768)
    (jb : ∀ i, |j i| ≤ 2)
    (rounded : ∀ i, -p.d ≤ 2*error x h p.d i ∧ 2*error x h p.d i < p.d) :
    |changeScore x h j p.a| ≤ 2^54 := by
  obtain ⟨pd,top,pa,lt,g,_,_,_⟩ := grid p
  unfold changeScore dot energy
  rw [mul_sum,mul_sum,← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  refine le_trans (b := ∑ _ : Fin 1024, (2:ℤ)^44) (sum_le_sum ?_) (by norm_num)
  intro i _
  have r := rounded i
  have e : |(p.d-p.a)*h i| ≤ 2^25*32768 := by
    rw [abs_mul,abs_of_nonneg (show 0 ≤ p.d-p.a by omega)]
    exact mul_le_mul g (hb i) (abs_nonneg _) (by decide)
  have q : |error x h p.a i| ≤ 2^41 := by
    rw [show error x h p.a i = error x h p.d i+(p.d-p.a)*h i by unfold error;ring]
    refine (abs_add_le _ _).trans ?_
    have a : |error x h p.d i| ≤ 2^39 := by rw [abs_le]; omega
    omega
  have e1 : |j i * error x h p.a i| ≤ 2*2^41 := by
    rw [abs_mul]
    exact mul_le_mul (jb i) q (abs_nonneg _) (by decide)
  have e2 : |p.a*(j i)^2| ≤ 2^40*4 := by
    rw [abs_mul,abs_of_nonneg pa,abs_pow]
    exact mul_le_mul (by omega) (pow_le_pow_left₀ (abs_nonneg _) (jb i) 2)
      (sq_nonneg _) (by decide)
  rw [abs_le] at e1 e2 ⊢
  omega

structure Certificate where
  p : Point
  x : Row
  h : Row
  j : Row
  u : Row
  l : Row
  R : ℤ
  s : ℤ
  m : ℤ
  z : ℤ
  radius : R = 32768 ∨ R = 8192
  signed : ∀ i, |h i| ≤ 32768
  high : ∀ i, 0 ≤ u i ∧ u i < p.m
  low : ∀ i, 0 ≤ l i ∧ l i < 65536
  state : ∀ i, x i = p.d*h i+p.c*u i+l i-p.d/2
  jumps : ∀ i, |j i| ≤ 2
  norm : 0 ≤ s ∧ s ≤ 32786^2
  small : R = 8192 → s ≤ 8209^2
  cross : |m| < 2^61
  gain : 0 ≤ z ∧ z < 2^60
  normEq : (energy h : Z) = (s : Z)
  crossEq : (dot h (error x h p.d) : Z) = (m : Z)
  gainEq : (changeScore x h j p.a : Z) = (z : Z)
  passing : 2*p.d*(p.d*s+m)-p.d^2*(s+R^2)+eps ≤ 0
  prior : 0 < 2*p.a*(p.d*s+m)-p.a^2*(s+R^2)+eps+p.a*z

/--
id: F4020
from: [I0601, F3410, F4016]
keywords: [direction norm, integer energy, modular lift, discrete radius]

The signed direction and checked public norm imply the true integer
energy and the budget needed to lift the mixed moment.
-/
theorem normLift (r : Certificate) :
    energy r.h = r.s ∧ r.p.d^2*energy r.h ≤ 2^116 := by
  have en := EnergyGuard.lift r.h r.s (fun i => (r.signed i).trans_lt (by decide))
    ⟨r.norm.1,r.norm.2.trans (by decide)⟩ r.normEq
  refine ⟨en,?_⟩
  rw [en]
  have g := grid r.p
  have bd := pow_le_pow_left₀ (show 0 ≤ r.p.d by omega) (show r.p.d ≤ 2^40 by omega) 2
  exact (mul_le_mul bd r.norm.2 r.norm.1 (sq_nonneg _)).trans (by norm_num)

/--
id: F4021
from: [I0601, F3039, F3197, F3506, F4016, F4018, F4019, F4020]
keywords: [field to integer, signed moment, sparse witness, modular equation, direction]

All three modular equalities imply the true norm, signed moment and
predecessor improvement for the rounded direction.
-/
theorem lifts (r : Certificate) :
    code r.x r.p.d = r.h ∧ energy r.h = r.s ∧
    dot r.h (error r.x r.h r.p.d) = r.m ∧ changeScore r.x r.h r.j r.p.a = r.z := by
  have b := grid r.p
  have pd : 0 < r.p.d := by omega
  have ok (i : Fin 1024) := (decode r.p _ _ _ _ (r.signed i) (r.high i) (r.low i) (r.state i)).1
  have h : code r.x r.p.d = r.h :=
    funext fun i => (RadiusCrossing.nearest _ _ _ pd).mpr (ok i)
  obtain ⟨en,cap⟩ := normLift r
  have m := mixed r.x r.p.d r.m pd (by rwa [h]) (r.cross.le.trans (by decide))
    (by rw [h]; exact r.crossEq)
  rw [h] at m
  have lim := delta r.p r.x r.h r.j r.signed r.jumps ok
  have z := WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _
    (show |r.z| ≤ 2^60 by rw [abs_le]; have := r.gain; omega) lim
    (by norm_num [RoundTie.P]) (by simpa using r.gainEq)
  exact ⟨h,en,m,by simpa using z⟩

/--
id: F4022
from: [I0601, F3500, F3502, F3503, F4016, F4017, F4021]
keywords: [first passing divisor, adjacent scale, integer direction, predecessor witness]

An accepted modular certificate with genuine digit intervals and
a checked change vector forces exactly the first passing grid point.
-/
theorem crossing (r : Certificate) :
    level r.x eps r.R r.p.d ≤ 0 ∧
    ∀ t : Point, t.d < r.p.d → 0 < level r.x eps r.R t.d := by
  obtain ⟨h,s,m,z⟩ := lifts r
  have pass : level r.x eps r.R r.p.d ≤ 0 := by
    unfold level
    rw [h,moments _ _ _ _ _ r.p.d,s,m]
    exact r.passing
  have prior : 0 < score r.x (fun i => r.h i+r.j i) eps r.R r.p.a := by
    rw [improve,moments _ _ _ _ _ r.p.d,s,m]
    unfold changeScore at z
    rw [z]
    exact r.prior
  refine ⟨pass,fun t lt => ?_⟩
  have g := grid t
  have adj := adjacent r.p t lt
  exact ((first r.x eps r.R r.p.a r.p.d (by decide) (by have := r.radius; omega)
    (by omega)).mp ⟨pass,_,prior⟩).2 t.d (by omega) adj

/--
id: F4023
from: [I0601, F3507, F4016, F4018, F4020]
keywords: [prefix update, modular lift, signed direction, strict domain]

A modular update from a short prior state to any such certificate is
exact. Every resulting coordinate satisfies the reference domain.
-/
theorem update (r : Certificate) (y n : Row) (by' : ∀ i, |y i| < 2^55)
    (bn : ∀ i, |n i| ≤ 2^61)
    (eq : ∀ i, (n i : Z) = ((r.x i-y i : ℤ) : Z)) :
    ∀ i, r.x i = y i+n i ∧ |r.x i| < 2^55 := by
  have g := grid r.p
  have ok (i : Fin 1024) := decode r.p _ _ _ _ (r.signed i) (r.high i) (r.low i) (r.state i)
  have u := lift r.x r.h y n r.p.d (by omega) (by omega) (normLift r).2
    (fun i => (ok i).1) (fun i => (by' i).le.trans (by decide))
    (fun i => (bn i).trans (by decide)) eq
  exact fun i => ⟨(u i).1,(ok i).2.trans_lt (by decide)⟩

/--
id: F4024
from: [I0601, F4021, F4022]
keywords: [unique direction, shared input, discrete radius, equality of certificates]

Two certificates for the same state at the same radius have the same
divisor and code. No uniqueness of the overlap digits is required.
-/
theorem unique (a b : Certificate) (same : a.x = b.x) (rad : a.R = b.R) :
    a.p.d = b.p.d ∧ a.h = b.h := by
  have pa := crossing a
  have pb := crossing b
  rw [same,rad] at pa
  have e : a.p.d = b.p.d :=
    le_antisymm (le_of_not_gt (fun h => (not_lt_of_ge pb.1) (pa.2 _ h)))
      (le_of_not_gt (fun h => (not_lt_of_ge pa.1) (pb.2 _ h)))
  refine ⟨e,?_⟩
  rw [← (lifts a).1, ← (lifts b).1,same,e]

/--
id: F4025
from: [I0601, F4020]
keywords: [layer calibration, direction energy, output weight, norm cap]

The modulus check and the two public radius checks supply precisely the
two norm caps used for the registered matrix projections.
-/
theorem radii (r : Certificate) :
    energy r.h ≤ (if r.R = 8192 then (8209:ℤ) else 32786)^2 := by
  rw [(normLift r).1]
  split_ifs with eq
  · exact r.small eq
  · exact r.norm.2
end Akita.RegisteredRow
