import Akita.WideDirection

/-! I0608 and I0609. Every row with a passing ladder point admits
the bounded evidence of WideDirection, including the base case. -/
namespace Akita.DirectionExists
open Finset SquaredRadius WideDirection
open RadiusCrossing (rn nearest)
open RadiusLadder (initial before valueAt start)
open RegisteredRow (Point grid)
variable {n : ℕ}

def base : Point := ⟨0,1,0,0,rfl,by decide,Or.inl ⟨rfl,rfl,rfl⟩,by decide⟩

/--
id: F4106
from: [I0608, F3509, F3511, F4016]
keywords: [ladder, predecessor existence, adjacent grid, terminal band]

Every internal predecessor is itself on the grid, including the
trimmed transition from the preceding exponent.
-/
theorem prior (p : Point) : p.a = 0 ∨
    (16384*(p.d-p.a) < p.a ∧ ∃ b : Point, b.d = p.a) := by
  rcases p.band with ⟨_,_,a⟩|⟨hm,lo,hi,eq⟩
  · exact Or.inl a
  right
  have gp := RadiusLadder.gap _ _ hm ⟨lo,hi⟩
  have g := grid p
  have bits := p.bits
  refine ⟨by rw [eq];exact gp.2.2.2.2.2,?_⟩
  by_cases e : p.c = initial p.m
  · have startAt : p.a = 32768*p.m := by rw [eq,before,if_pos e]
    have nonzero : p.k ≠ 0 := by
      intro z
      have uu := p.exp
      rw [z,pow_zero] at uu
      omega
    obtain ⟨k,ek⟩ := Nat.exists_eq_succ_of_ne_zero nonzero
    have u : p.m = 2^k * 2 := by rw [p.exp,ek,pow_succ]
    by_cases zero : k = 0
    · rw [zero,pow_zero] at u
      exact ⟨base,by change 65536 = p.a; omega⟩
    have top : 2 ≤ (2:ℤ)^k := by
      simpa using pow_le_pow_right₀ (by decide : (1:ℤ) ≤ 2) (show 1 ≤ k by omega)
    have e' : valueAt (2^k) 65536 = p.a := by
      rw [startAt,u,valueAt]
      ring
    exact ⟨⟨k,2^k,65536,before (2^k) 65536,rfl,by omega,
      Or.inr ⟨top,(start _ top).2.1,le_rfl,rfl⟩,by omega⟩,e'⟩
  have e' : valueAt p.m (p.c-1) = p.a := by
    rw [eq,before,if_neg e]
    unfold valueAt
    ring
  exact ⟨⟨p.k,p.m,p.c-1,before p.m (p.c-1),p.exp,bits,
    Or.inr ⟨hm,by omega,by omega,rfl⟩,by omega⟩,e'⟩

/--
id: F4107
from: [I0608, F3039, F3512]
keywords: [digit completeness, signed nearest, virtual low word, base divisor]

Every nearest integer has a two-piece remainder on this ladder.
-/
theorem split (p : Point) (x : ℤ) :
    ∃ u l : ℤ, (0 ≤ u ∧ u < p.m) ∧ (0 ≤ l ∧ l < 65536) ∧
      x = p.d * rn x p.d+p.c*u+l-p.d/2 := by
  rcases p.band with ⟨em,ec,_⟩|⟨hm,lo,hi,_⟩
  · have ed : p.d = 65536 := by rw [Point.d,em,valueAt];ring
    rw [ed,em,ec]
    have h := (nearest x 65536 _ (by decide)).mp rfl
    exact ⟨0,x-65536*rn x 65536+32768,by omega⟩
  obtain ⟨u,hu,hl⟩ := (RadiusLadder.digits p.m p.c x (rn x p.d) hm ⟨lo,hi⟩).mp rfl
  exact ⟨u,x+p.d/2-p.d*rn x p.d-p.c*u,hu,hl,by ring⟩

/--
id: F4108
from: [I0608, F4016]
keywords: [well ordering, row evidence, first passing divisor]

A single passing endpoint suffices to obtain the first passing grid
point without a monotonicity assumption about the search procedure.
-/
theorem select (x : Vec n) (E A : ℤ) (top : Point) (ok : level x E A top.d ≤ 0) :
    ∃ p : Point, p.d ≤ top.d ∧ level x E A p.d ≤ 0 ∧
      ∀ t : Point, t.d < p.d → 0 < level x E A t.d := by
  classical
  let pred := fun v : ℕ => ∃ p : Point, v = p.d.toNat ∧ level x E A p.d ≤ 0
  have ex : ∃ v, pred v := ⟨_,top,rfl,ok⟩
  obtain ⟨p,h,le⟩ := Nat.find_spec ex
  have ep := grid p
  have et := grid top
  have ht := Nat.find_min' ex (show pred top.d.toNat from ⟨top,rfl,ok⟩)
  refine ⟨p,by omega,le,fun t lt => ?_⟩
  by_contra! bad
  have k := Nat.find_min' ex (show pred t.d.toNat from ⟨t,rfl,bad⟩)
  omega

/--
id: F4109
from: [I0608]
keywords: [public energy, integer chord, direction norm, carry allowance]

The preliminary public norm cap is complete even for a radius
that is not expressed as a width times a square.
-/
theorem normCap (h : Vec n) (width : n ≤ 2560)
    (budget : energy h-l1 h < 2560*1024^2) : 0 ≤ energy h ∧ energy h ≤ 2^32 := by
  have step (i : Fin n) : 3*|h i| ≤ (h i)^2+2 := by
    have fac : 0 ≤ (|h i|-1)*(|h i|-2) := by
      by_cases lt : |h i| ≤ 1
      · exact mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
      · exact mul_nonneg (by omega) (by omega)
    linarith only [fac,sq_abs (h i)]
  have t := sum_le_sum (s:=univ) fun i _ => step i
  rw [← mul_sum,sum_add_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at t
  refine ⟨sum_nonneg fun _ _ => sq_nonneg _,?_⟩
  unfold energy l1 at budget
  unfold energy
  omega

/--
id: F4110
from: [I0608, I0609, F4016, F4085, F4090, F4094, F4096, F4100, F4101, F4102, F4103, F4106, F4107, F4108, F4109]
keywords: [direction certificate, completeness, finite width, quotient existence]

Existence conditional on one passing point and independent source
bounds. No additional sparsity hypothesis is used on the jumps.
-/
theorem complete (x : Vec n) (E A : ℤ) (width : n ≤ 2560)
    (source : ∀ i, |x i| ≤ 2^62) (he : 0 < E) (ha : 0 < A) (cap : A ≤ 2560*1024^2)
    (top : Point) (ok : level x E A top.d ≤ 0) :
    ∃ r : Certificate n, r.x = x ∧ r.E = E ∧ r.A = A ∧ r.p.d ≤ top.d := by
  classical
  obtain ⟨p,bd,pass,earlier⟩ := select x E A top ok
  let h := SquaredRadius.round x p.d
  have eq : SquaredRadius.round x p.d = h := rfl
  have g := grid p
  have pos : 0 < p.d := by omega
  have val := budget x h E A p.d he pos eq pass
  have hb (i : Fin n) := (SparseDirection.digits h cap val i).1
  have short (i : Fin n) : |h i| ≤ 98304 := by have := hb i;omega
  have ss := normCap h width (lt_of_lt_of_le val cap)
  have small := (WideDirection.norm h _ width short ss rfl).2
  have wit : ∃ j : Vec n, (∀ i, |j i| ≤ 4) ∧
      (p.a = 0 ∨ 0 < score x (fun i => h i+j i) E A p.a) := by
    rcases prior p with z|⟨gap,b,ep⟩
    · exact ⟨fun _ => 0,fun _ => by norm_num,Or.inl z⟩
    have pa : 0 < p.a := by omega
    refine ⟨fun i => rn (x i) p.a-h i, ?_,Or.inr ?_⟩
    · exact fun i => SparseDirection.jump _ _ _ pa g.2.2.2.1 gap (hb i)
    · have r := earlier b (by omega)
      rw [ep] at r
      have f : (fun i => h i+(rn (x i) p.a-h i)) = SquaredRadius.round x p.a := by
        funext i
        unfold SquaredRadius.round
        ring
      rw [f]
      exact r
  obtain ⟨j,jb,prev⟩ := wit
  choose u l st using fun i => split p (x i)
  refine ⟨⟨p,x,h,j,u,l,E,A,energy h,dot h (err x h p.d),change x h j p.a,
    width,he,ha,source,short,jb,(fun i => (st i).1),(fun i => (st i).2.1),?_,
    ss,mixed x h _ pos (by omega) eq small,delta p x h j width short jb eq,
    rfl,rfl,rfl,?_,?_⟩,rfl,rfl,rfl,bd⟩
  · exact fun i => congrArg (fun z : ℤ => (z:Z)) (st i).2.2
  · rw [← centered]
    exact pass
  · rcases prev with z|pr
    · exact Or.inl z
    · rw [improve,centered _ _ _ _ _ p.d] at pr
      exact Or.inr pr

end Akita.DirectionExists
