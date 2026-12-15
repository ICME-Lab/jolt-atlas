import Akita.GapAlphabet
import Akita.Carrier
import Mathlib.Algebra.MvPolynomial.SchwartzZippel

/-! I0275. A pointwise obstruction for the one-word route and a
two-source scalar construction with equal honest payload width. -/
namespace Akita.PlateauDegree
open Finset RoundTie
noncomputable section

section Degree
open MvPolynomial
variable {F I : Type*} [Field F] [Fintype I]

/--
id: F1836
from: [I0275, E02234]
keywords: [decoder degree, Schwartz-Zippel, plateau, rational function]

A nonzero numerator evaluated on two symbols cannot vanish on
more than degree times alphabet size many distinct encodings. -/
theorem floor (S : Finset F) (hs : S.Nonempty) (v : I → Fin 2 → F)
    (mem : ∀ i j, v i j ∈ S) (inj : Function.Injective v)
    (p : MvPolynomial (Fin 2) F) (ne : p ≠ 0) (zero : ∀ i, eval (v i) p = 0) :
    Fintype.card I ≤ p.totalDegree * S.card := by
  classical
  let Z := (Fintype.piFinset fun _ : Fin 2 => S).filter fun a => eval a p = 0
  have n := card_pos.mpr hs
  have count : Fintype.card I ≤ Z.card := by
    rw [← card_univ]
    exact card_le_card_of_injOn v (fun i _ => mem_filter.mpr
      ⟨Fintype.mem_piFinset.mpr (mem i),zero i⟩) inj.injOn
  have z := schwartz_zippel_totalDegree ne S
  have cross := (div_le_div_iff₀ (by positivity) (by positivity)).mp z
  have mul : Z.card * S.card ≤ p.totalDegree * S.card^2 := by
    unfold Z
    exact_mod_cast cross
  rw [sq,← mul_assoc] at mul
  exact count.trans (le_of_mul_le_mul_right mul n)

/--
id: F1837
from: [I0275, F1836]
keywords: [zero tail, polynomial degree, rational decoder]

A defined rational output on a fixed set of keys is subject to
the same numerator bound even when the denominator is very large. -/
theorem ratio (S : Finset F) (hs : S.Nonempty) (v : I → Fin 2 → F)
    (mem : ∀ i j, v i j ∈ S) (inj : Function.Injective v)
    (p q : MvPolynomial (Fin 2) F) (a : Fin 2 → F)
    (nz : eval a p / eval a q ≠ 0)
    (defn : ∀ i, eval (v i) q ≠ 0) (zero : ∀ i, eval (v i) p / eval (v i) q = 0) :
    Fintype.card I ≤ p.totalDegree * S.card := by
  apply floor S hs v mem inj p
  · intro z
    exact nz (by rw [z,map_zero,zero_div])
  · intro i
    exact (div_eq_zero_iff.mp (zero i)).resolve_right (defn i)

/--
id: F1838
from: [I0275, F1836, F1837, F1832]
keywords: [degree floor, short keys, score envelope]

Both the constructed alphabet and a full word impose a high
conditional degree floor on a single common rational rule. -/
theorem concrete (d N : ℕ) (l : 1072398209 ≤ d*N) :
    (N ≤ 35203 → 30464 ≤ d) ∧ (N ≤ 65536 → 16364 ≤ d) := by
  constructor <;> intro n <;> have := l.trans (Nat.mul_le_mul_left d n) <;> omega

end Degree

local notation "K" => ZMod P
local instance : Fact P.Prime := ⟨Carrier.prime64⟩

def fine (s : K) : K := (s-2)*(s-3)*(s-4)*(s-5)*(s-6)*(s-7)
def wide (s : K) : K := 8150972034156978436*(1+6*s)*fine s
def check (s : K) : K := s*(s-1)*fine s
def value (s u : K) := (1-wide s)*u
def offset (s u : K) := u-value s u+s-2+(295298+8191*s)*wide s
def start (j i : ℤ) := 128*j+min (6*i) 122
def table (e : ℤ → ℤ) (t a y : K) :=
  (t=0 ∧ y=0 ∧ ∃ j : ℤ, 0 ≤ j ∧ j < 65536 ∧ a=16384*j) ∨
  (t=1 ∧ ∃ j i : ℤ, 0 ≤ j ∧ j < 2307 ∧ 0 ≤ i ∧ i < 22 ∧
    a=start j i ∧ y=e j)
def accept (e : ℤ → ℤ) (d : ℤ) (s u : K) :=
  check s=0 ∧ table e 0 (16384*(u-value s u)) 0 ∧
  table e (1-wide s) (d-offset s u) (value s u)

/--
id: F1839
from: [I0275, F0049, E02240]
keywords: [low bit selector, vanishing polynomial, zero plateau]

Any accepted selector is exactly one of eight symbols. The wide
polynomial identifies the first two. -/
theorem select (s : K) (ok : check s = 0) :
    ∃ i : ℤ, 0 ≤ i ∧ i < 8 ∧ s = i ∧ wide s = (if i < 2 then 1 else 0) := by
  simp only [check,fine,mul_eq_zero,sub_eq_zero] at ok
  rcases ok with (h|h)|(((((h|h)|h)|h)|h)|h) <;> subst s
  · exact ⟨0,by decide⟩
  · exact ⟨1,by decide⟩
  · exact ⟨2,by decide⟩
  · exact ⟨3,by decide⟩
  · exact ⟨4,by decide⟩
  · exact ⟨5,by decide⟩
  · exact ⟨6,by decide⟩
  · exact ⟨7,by decide⟩

/--
id: F1840
from: [I0275, E02238]
keywords: [interval cover, six offsets, rounded exponential]

The last width-six interval is shifted inside its 128-wide bin.
Overlap is harmless because the entire bin shares one value. -/
theorem cover (d : ℤ) :
    ∃ i r : ℤ, 0 ≤ i ∧ i < 22 ∧ 0 ≤ r ∧ r < 6 ∧ d=start (d/128) i+r := by
  refine ⟨d%128/6,d-start (d/128) (d%128/6),?_⟩
  unfold start
  omega

/--
id: F1841
from: [I0275, E02240]
keywords: [selector projection, scalar occurrence, private branch]

Only wide, the stored words and their two products are required
in addition to the vanishing check. -/
theorem branch (s u : K) :
    (wide s = 1 → value s u = 0 ∧ offset s u = 295296+8192*s+u) ∧
    (wide s = 0 → value s u = u ∧ offset s u = s-2) := by
  unfold offset value
  constructor <;> intro h <;> rw [h] <;> constructor <;> ring

/--
id: F1842
from: [I0275, F1839, F1841, F0049, F0058, F1720]
keywords: [quantized attention, modular lift, scalar membership]

Check the actual output of the projected calculation with no bound
on the claimed field source. Wide residuals need not be canonical. -/
theorem sound {e : ℤ → ℤ} (he : CausalMaverick.soft e)
    (d : ℤ) (bound : |d| ≤ 1072693504) (s u : K) (ok : accept e d s u) :
    0 ≤ d ∧ value s u = e (d/128) := by
  rw [abs_le] at bound
  obtain ⟨hs,hu,hb⟩ := ok
  obtain ⟨l,lo,hi,sl,w⟩ := select s hs
  by_cases h : l < 2
  · rw [if_pos h] at w
    obtain ⟨hy,hr⟩ := (branch s u).1 w
    rw [hy,sub_zero] at hu
    rw [w,sub_self,hr,hy] at hb
    rcases hu with ⟨_,_,i,il,ih,iu⟩ | ⟨bad,_⟩
    · have ui : u=(i:K) := mul_left_cancel₀ (by decide : (16384:K) ≠ 0) iu
      rcases hb with ⟨_,_,j,jl,jh,eq⟩ | ⟨bad,_⟩
      · have link : d-(295296+8192*l+i) = 16384*j := by
          apply Parity.no_wrap (p:=P) (M:=2^33) (by rw [abs_le]; omega)
            (by rw [abs_le]; omega) (by decide)
          push_cast
          rw [sl,ui] at eq
          exact eq
        have tail : e (d/128)=0 := (he.2 _ (by omega)).2.2.mpr (by omega)
        exact ⟨by omega,by rw [hy,tail,Int.cast_zero]⟩
      · exact False.elim (zero_ne_one bad)
    · exact False.elim (zero_ne_one bad)
  · rw [if_neg h] at w
    obtain ⟨hy,hr⟩ := (branch s u).2 w
    rw [w,sub_zero,hr] at hb
    rcases hb with ⟨bad,_⟩ | ⟨_,j,i,jl,jh,il,ih,eq,res⟩
    · exact False.elim (one_ne_zero bad)
    · have link : d-(l-2)=start j i := by
        apply Parity.no_wrap (p:=P) (M:=2^33) (by rw [abs_le]; omega)
          (by rw [abs_le]; unfold start; omega) (by decide)
        push_cast
        rw [sl] at eq
        exact eq
      unfold start at link
      exact ⟨by omega,by rw [show d/128=j by omega]; exact res⟩

/--
id: F1843
from: [I0275, F1840, F1841]
keywords: [signed three bits, signed thirteen bits, honest coverage]

The offset encodings s−4 and u−4096 fit a signed three-bit selector
and a signed thirteen-bit word for every possible integer gap. -/
theorem complete {e : ℤ → ℤ} (he : CausalMaverick.soft e)
    (d : ℤ) (h : 0 ≤ d ∧ d ≤ 1072693504) :
    ∃ i j : ℤ, 0 ≤ i ∧ i < 8 ∧ 0 ≤ j ∧ j < 8192 ∧ accept e d i j := by
  by_cases low : d < 295296
  · obtain ⟨i,r,il,ih,rl,rh,eq⟩ := cover d
    obtain ⟨el,eh,_⟩ := he.2 (d/128) (by omega)
    have sw : check (↑(r+2:ℤ)) = 0 ∧ wide (↑(r+2:ℤ)) = 0 := by
      interval_cases r <;> decide
    refine ⟨r+2,e (d/128),by omega,by omega,el,by omega,sw.1,?_,?_⟩
    · rw [((branch ..).2 sw.2).1,sub_self,mul_zero]
      exact .inl ⟨rfl,rfl,0,by decide,by decide,by norm_num⟩
    · rw [sw.2,sub_zero,((branch ..).2 sw.2).1,((branch ..).2 sw.2).2]
      refine .inr ⟨rfl,d/128,i,by omega,by omega,il,ih,?_,rfl⟩
      have L : d-((r+2)-2)=start (d/128) i := by omega
      have lift := congrArg (fun x : ℤ => (x : K)) L
      push_cast at lift ⊢
      exact lift
  · let a := (d-295296)%16384
    let b := (d-295296)/16384
    let i := a/8192
    let j := a%8192
    have bound : 0 ≤ i ∧ i < 2 ∧ 0 ≤ j ∧ j < 8192 ∧ 0 ≤ b ∧ b < 65536 ∧
        d-(295296+8192*i+j)=16384*b := by unfold i j b a; omega
    have sw : check (i:K)=0 ∧ wide (i:K)=1 := by
      rcases (show i=0 ∨ i=1 by omega) with h'|h' <;> rw [h'] <;> decide
    refine ⟨i,j,bound.1,by omega,bound.2.2.1,bound.2.2.2.1,sw.1,?_,?_⟩
    · rw [((branch ..).1 sw.2).1,sub_zero]
      exact .inl ⟨rfl,rfl,j,by omega,by omega,rfl⟩
    · rw [sw.2,sub_self,((branch ..).1 sw.2).1,((branch ..).1 sw.2).2]
      refine .inl ⟨rfl,rfl,b,by omega,by omega,?_⟩
      have lift := congrArg (fun x : ℤ => (x : K)) bound.2.2.2.2.2.2
      push_cast at lift
      exact lift

/--
id: F1844
from: [I0275, E02238, E02239, E02240]
keywords: [shared scalar table, width minimum, typing, capacity]

Six choices fit the illustrative merged dictionary. Five choices per
fine row cannot cover all gaps with these disjoint auxiliary roles. -/
theorem capacity :
    (65536+22*2307+3142+4096:ℕ) = 123528 ∧ 123528 ≤ 2^17 ∧
    (2^17-65536-3142-4096:ℕ)*5 < 295296 := by decide

end
end Akita.PlateauDegree
