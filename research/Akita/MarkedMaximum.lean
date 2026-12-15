import Akita.GapAlphabet
import Akita.Poles

/-! I0277. One optional mark in a scalar alphabet replaces the
maximizing address. Prove attainment before lifting a row maximum. -/
namespace Akita.MarkedMaximum
open Finset RoundTie
noncomputable section

variable {I : Type*} {F : Type*} [CommRing F]

/--
id: F1861
from: [I0277, F0136, E02255]
keywords: [one hot, marked sum, attainment, characteristic]

Count every marked occurrence in the row. A zero marked gap then
identifies one actual score, without a range hypothesis on m. -/
theorem anchor {p : ℕ} [CharP F p] (hp : 1 < p) (s : Finset I) (small : s.card < p)
    (hit : I → Prop) [DecidablePred hit] (z : I → F) (m : F)
    (count : ((s.filter hit).card : F) = 1)
    (zero : ∑ i ∈ s.filter hit, (m-z i) = 0) :
    ∃ j ∈ s, hit j ∧ m = z j ∧ ∀ i ∈ s, hit i → i = j := by
  classical
  have c : (s.filter hit).card = 1 := by
    apply CharP.natCast_injOn_Iio F p (lt_of_le_of_lt (card_filter_le _ _) small) hp
    rwa [Nat.cast_one]
  obtain ⟨j,hj⟩ := card_eq_one.mp c
  have mem := mem_filter.mp (show j ∈ s.filter hit by rw [hj]; simp)
  rw [hj,sum_singleton,sub_eq_zero] at zero
  refine ⟨j,mem.1,mem.2,zero,fun i hi h => ?_⟩
  exact mem_singleton.mp (hj ▸ (show i ∈ s.filter hit from mem_filter.mpr ⟨hi,h⟩))

/--
id: F1862
from: [I0277, F1861, E02255]
keywords: [causal attention, maximum, virtual gaps, ties]

The anchor can be on either side of the pair. Its score identifies
the row maximum candidate and every marked occurrence has zero gap. -/
theorem pairAnchor (s : Finset I) (small : 2*s.card < P)
    (hit : I × Bool → Prop) [DecidablePred hit] (z : I → ℤ) (m : ZMod P)
    (count : (((s ×ˢ (univ : Finset Bool)).filter hit).card : ZMod P) = 1)
    (zero : ∑ i ∈ (s ×ˢ (univ : Finset Bool)).filter hit, (m-z i.1) = 0) :
    ∃ j ∈ s, m = z j ∧ ∀ i ∈ s, ∀ t, hit (i,t) → i = j := by
  have size : (s ×ˢ (univ : Finset Bool)).card < P := by
    simpa [Nat.mul_comm] using small
  obtain ⟨⟨j,b⟩,hj,_,eq,only⟩ := anchor (p:=P) (by decide) _ size hit
    (fun i => (z i.1 : ZMod P)) m count zero
  refine ⟨j,(mem_product.mp hj).1,eq,fun i hi t h => ?_⟩
  exact congrArg Prod.fst (only (i,t) (mem_product.mpr ⟨hi,mem_univ _⟩) h)

abbrev μ : ℤ := -590592
def item (e : ℤ → ℤ) (a v : ℤ) :=
  GapAlphabet.row 32768 128 2307 e a v ∨ (a = μ ∧ v = e 0)

variable {e : ℤ → ℤ}

/--
id: F1863
from: [I0277, I0274, E02255]
keywords: [marked exponential, disjoint alphabet, signed keys]

The new key is negative and even. All unmarked keys are either
nonnegative or negative odd integers. -/
theorem fresh {a v : ℤ} (h : GapAlphabet.row 32768 128 2307 e a v) : a ≠ μ := by
  unfold μ
  rcases h with ⟨k,r,rfl,_⟩ | ⟨j,_,_,_,_⟩
  · rcases r with ⟨i,_,_,_⟩ | ⟨i,_,_,_⟩ <;> omega
  · omega

/--
id: F1864
from: [I0277, F0058, F1827, F1828, F1863]
keywords: [lookup function, mark, field lift]

Both the label and the marker are functions of the same field key. -/
theorem functional {a b u v : ℤ} (ha : item e a u) (hb : item e b v)
    (eq : (a : ZMod P) = (b : ZMod P)) : u = v ∧ (a = μ ↔ b = μ) := by
  have bound (x y : ℤ) (h : item e x y) : |x| ≤ 2^31 := by
    rw [abs_le]
    rcases h with t | ⟨rfl,_⟩
    · have := GapAlphabet.bounds t
      omega
    · decide
  have ab := Parity.no_wrap (bound _ _ ha) (bound _ _ hb) (by decide) eq
  subst b
  refine ⟨?_,Iff.rfl⟩
  rcases ha with x | ⟨h,rfl⟩ <;> rcases hb with y | ⟨g,rfl⟩
  · exact GapAlphabet.single x y rfl
  · exact (fresh x g).elim
  · exact (fresh y h).elim
  · rfl

/--
id: F1865
from: [I0277, F0058, F1827, F1863, E02255]
keywords: [marked gap, order of keys, modular wraparound]

At an attained score the marker necessarily occupies the second
position and the first key is zero, even for a field-valued word. -/
theorem marked (a b u v : ℤ) (ha : item e a u) (hb : item e b v)
    (flag : a = μ ∨ b = μ) (s : ZMod P)
    (readA : (a : ZMod P) = 32768*(s+32768))
    (readB : (b : ZMod P) = 2*(0-295296)-(s+32768)) :
    a = 0 ∧ b = μ ∧ u = 0 ∧ v = e 0 ∧ s = (-32768 : ℤ) := by
  have bd (x y : ℤ) (h : item e x y) : -590593 ≤ x ∧ x ≤ 2147418112 := by
    rcases h with h | ⟨rfl,_⟩
    · exact GapAlphabet.bounds h
    · decide
  have ba := bd _ _ ha
  have bb := bd _ _ hb
  have eq : a+32768*b = 32768*μ := by
    apply Parity.no_wrap (p:=P) (M:=2^48) (by rw [abs_le]; omega) (by decide) (by decide)
    unfold μ
    push_cast
    rw [readA,readB]
    ring
  unfold μ at eq flag
  have az : a = 0 := by omega
  have bm : b = μ := by unfold μ; omega
  refine ⟨az,bm,?_,?_,?_⟩
  · rcases ha with (⟨_,_,_,h⟩ | ⟨_,_,_,_,_⟩) | ⟨_,_⟩
    · exact h
    · omega
    · unfold μ at *
      omega
  · exact (hb.resolve_left (fun h => fresh h bm)).2
  · rw [bm] at readB
    unfold μ at readB
    push_cast at readB ⊢
    calc
      s = 2*(0-295296) - (-590592) - 32768 := by
        rw [readB]
        ring
      _ = _ := by ring

/--
id: F1866
from: [I0277, F1829, F1862, F1865]
keywords: [causal maximum, exact exponential, score clipping, common table]

The two projected checks plus valid table reads establish an attained
maximum and all the labels. No signed-word promise is used for m or s. -/
theorem maximum (he : CausalMaverick.soft e)
    (rows : Finset I) (small : 2*rows.card < P)
    (z a b u v : I → ℤ) (m : ZMod P) (s : I → ZMod P)
    (clip : ∀ i ∈ rows, |z i| ≤ 536346752)
    (ha : ∀ i ∈ rows, item e (a i) (u i)) (hb : ∀ i ∈ rows, item e (b i) (v i))
    (readA : ∀ i ∈ rows, (a i : ZMod P) = 32768*(s i+32768))
    (readB : ∀ i ∈ rows, (b i : ZMod P) = 2*(m-z i-295296)-(s i+32768))
    (count : (((rows ×ˢ (univ : Finset Bool)).filter
      (fun i => (if i.2 then b i.1 else a i.1) = μ)).card : ZMod P) = 1)
    (zero : ∑ i ∈ (rows ×ˢ (univ : Finset Bool)).filter
      (fun i => (if i.2 then b i.1 else a i.1) = μ), (m-z i.1) = 0) :
    ∃ j ∈ rows, m = z j ∧ ∀ i ∈ rows,
      z i ≤ z j ∧ u i = 0 ∧ v i = e ((z j-z i)/128) ∧
      ∃ w : ℤ, -32768 ≤ w ∧ w < 32768 ∧ s i = w := by
  obtain ⟨j,hj,eq,one⟩ := pairAnchor rows small
    (fun i => (if i.2 then b i.1 else a i.1) = μ) z m count zero
  refine ⟨j,hj,eq,fun i hi => ?_⟩
  have rb := readB i hi
  rw [eq] at rb
  by_cases flag : a i = μ ∨ b i = μ
  · have ij : i = j := by
      rcases flag with h | h
      · exact one i hi false h
      · exact one i hi true h
    subst i
    rw [sub_self] at rb
    obtain ⟨_,_,hu,hv,hs⟩ := marked _ _ _ _ (ha j hi) (hb j hi) flag _ (readA j hi) rb
    refine ⟨le_rfl,hu,by simpa using hv,-32768,by decide,by decide,hs⟩
  · exact GapAlphabet.gap he _ _ _ _ _ _ (clip j hj) (clip i hi)
      ((ha i hi).resolve_right (fun h => flag (.inl h.1)))
      ((hb i hi).resolve_right (fun h => flag (.inr h.1))) _ (readA i hi) rb

/--
id: F1867
from: [I0277, F1830, F1863, E02255]
keywords: [ties, chosen mark, signed residual, completeness]

Only one chosen zero uses the exceptional key. Any other tied
maximum can use the original code without a mark. -/
theorem encode (he : CausalMaverick.soft e) (d : ℤ) (hd : 0 ≤ d ∧ d ≤ 1072693504)
    (chosen : Bool) (h : chosen → d = 0) :
    ∃ w : ℤ, -32768 ≤ w ∧ w < 32768 ∧
      item e (32768*(w+32768)) 0 ∧ item e (2*(d-295296)-(w+32768)) (e (d/128)) ∧
      32768*(w+32768) ≠ μ ∧ (2*(d-295296)-(w+32768) = μ ↔ chosen) := by
  cases chosen
  · obtain ⟨w,lo,hi,u,v⟩ := GapAlphabet.complete he d hd
    exact ⟨w,lo,hi,.inl u,.inl v,fresh u,iff_of_false (fresh v) (by decide)⟩
  · rw [h rfl]
    refine ⟨-32768,by decide,by decide,.inl (.inl ⟨0,.inl ⟨0,by decide,by decide,rfl⟩,
      rfl,rfl⟩),.inr ⟨rfl,?_⟩,by decide,by decide⟩
    rfl

/--
id: F1868
from: [I0277, F0058, F0655, E02257]
keywords: [Q10, quotient, negative remainder, zero gap]

After anchoring the row, Q10 can use an exceptional remainder.
The existing quotient recovers the label in both cases. -/
theorem qwen (d u r : ℤ) (hd : |d| ≤ 2^54) (hu : 0 ≤ u ∧ u < 65536)
    (hr : (0 ≤ r ∧ r < 65536) ∨ r = -65536)
    (zero : r = -65536 → (d : ZMod P) = 0)
    (eq : (d : ZMod P) = ((65536*u+r : ℤ) : ZMod P)) :
    0 ≤ d ∧ d < 2^32 ∧ u/16 = d/1048576 ∧ (r = -65536 → d = 0 ∧ u = 1) := by
  rcases hr with h | h
  · obtain ⟨a,b,_,c⟩ := Poles.split d u r hd hu h eq
    exact ⟨a,b,c,by omega⟩
  · have dz := Parity.no_wrap (p:=P) (b:=0) hd (by decide) (by decide) (by simpa using zero h)
    have := Parity.no_wrap hd (show |65536*u+r| ≤ 2^54 by rw [abs_le]; omega)
      (by decide) eq
    omega

/--
id: F1869
from: [I0277, E02257]
keywords: [Q10, witness, signed offset, ties]

Every gap in the Q10 envelope admits an honest code with the
requested mark and one offset signed quotient. -/
theorem qwenCode (d : ℤ) (hd : 0 ≤ d ∧ d < 2^32)
    (chosen : Bool) (h : chosen → d = 0) :
    ∃ u r : ℤ, -32768 ≤ u-32768 ∧ u-32768 < 32768 ∧ 0 ≤ u ∧ u < 65536 ∧
      ((0 ≤ r ∧ r < 65536) ∨ r = -65536) ∧
      (r = -65536 ↔ chosen) ∧ 65536*u+r = d := by
  cases chosen
  · exact ⟨d/65536,d%65536,by omega,by omega,by omega,by omega,.inl (by omega),
      iff_of_false (by omega) (by decide),by omega⟩
  · rw [h rfl]
    exact ⟨1,-65536,by decide,by decide,by decide,by decide,.inr rfl,by decide,rfl⟩

/--
id: F1870
from: [I0277, I0272, E02256]
keywords: [two functions, column projection, mark indicator, weighted exponential]

The two-function projection keeps the cross terms separate.
Only the quadratic coefficient contains the desired weighted sum. -/
theorem columns (w m e δ x : F) :
    (1+x*w+x^2*m)*(x*e+δ) =
      δ+x*(e+w*δ)+x^2*(w*e+m*δ)+x^3*(m*e) := by ring

/--
id: F1871
from: [I0277, E02256, E02258]
keywords: [score contraction, shared weight, linear adjoint, private coefficient]

A later combination of gap and weight reads has a single coefficient
on each score. Use the very same occurrence masks for both. -/
theorem combine (a b x χ L J lam ν v s m : F) :
    a*(m-s)+b*(1+x*χ*(J+L*v)+x^2*χ*(lam+ν*(m-s))) =
      (a+b*x^2*χ*ν)*(m-s)+b*(1+x*χ*(J+L*v)+x^2*χ*lam) := by ring

/--
id: F1872
from: [I0277, F1812, F1835, E02255]
keywords: [conditional error, live pairs, diagonal, two poles]

Including all diagonals adds one part in 1024 to the number
of live pairs on this shape. Two functions cost a cubic projection. -/
theorem size :
    let n := 2*40*1024*1025/2
    let q := ((2:ℕ)^64-59)^2
    n = 41984000 ∧ n < P ∧ 3*q+(n+35204-1)^2 ≤ 4*q ∧
    40*1024*1025/2 - 40*1024*512 = 20480 ∧ 2*20480 < 65536 := by decide

end
end Akita.MarkedMaximum
