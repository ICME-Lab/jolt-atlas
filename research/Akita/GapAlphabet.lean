import Akita.CausalMaverick
import Akita.ColumnLookup

/-! I0274. A single alphabet for both keys of a quantized map with
an exact zero tail. The same table can check an untrusted field source
and supply the function of a virtual score difference. -/
namespace Akita.GapAlphabet
open Finset RoundTie
noncomputable section

def residual (W L k : ℤ) :=
  (∃ r, 0 ≤ r ∧ r < W ∧ k = 2*r) ∨ (∃ r, 0 ≤ r ∧ r < L ∧ k = 2*r+1)

def row (W L J : ℤ) (e : ℤ → ℤ) (x y : ℤ) :=
  (∃ k, residual W L k ∧ x = W*k ∧ y = 0) ∨
  (∃ j, 0 ≤ j ∧ j < J ∧ x = 2*(L*j-J*L)-1 ∧ y = e j)

variable {W L J : ℤ} {e : ℤ → ℤ}

/--
id: F1825
from: [I0274, E02232]
keywords: [parity, common alphabet, narrow interval, virtual residual]

Evenness forces the first key onto the residual side. On a fine
interval it also forces the narrow class of residuals. -/
theorem decode (hw : 0 < W) (ev : Even W) (hl : 0 < L) (hj : 0 ≤ J)
    (tail : ∀ j, J ≤ j → e j = 0) (d a b v y : ℤ)
    (ha : row W L J e a v) (hb : row W L J e b y)
    (eq : a+W*b = 2*W*(d-J*L)) :
    0 ≤ d ∧ v = 0 ∧ y = e (d/L) ∧ residual W L (2*(d-J*L)-b) := by
  have h : a = W*(2*(d-J*L)-b) := by linarith
  obtain ⟨w,hw'⟩ := ev
  rcases ha with ⟨k,r,rfl,rfl⟩ | ⟨j,_,_,he,_⟩
  · have hk := mul_left_cancel₀ hw.ne' h
    rw [← hk]
    rcases hb with ⟨m,t,rfl,rfl⟩ | ⟨j,lo,hi,rfl,rfl⟩
    · have kn : 0 ≤ k := by rcases r with ⟨i,_,_,_⟩ | ⟨i,_,_,_⟩ <;> omega
      have mn : 0 ≤ m := by rcases t with ⟨i,_,_,_⟩ | ⟨i,_,_,_⟩ <;> omega
      have := mul_nonneg hw.le mn
      have := mul_nonneg hj hl.le
      have big : J*L ≤ d := by omega
      exact ⟨by omega,rfl,(tail _ ((Int.le_ediv_iff_mul_le hl).mpr big)).symm,r⟩
    · refine ⟨?_,rfl,?_,r⟩
      · have := mul_nonneg hl.le lo
        rcases r with ⟨i,_,_,_⟩ | ⟨i,_,_,_⟩ <;> omega
      · have eqj : d/L = j := by
          rcases r with ⟨i,_,_,_⟩ | ⟨i,hlo,hhi,hi'⟩
          · omega
          apply le_antisymm
          · apply Int.lt_add_one_iff.mp
            rw [Int.ediv_lt_iff_lt_mul hl]
            linarith
          · rw [Int.le_ediv_iff_mul_le hl]
            linarith
        rw [eqj]
  · rw [hw',add_mul] at h
    omega

/--
id: F1826
from: [I0274, E02229]
keywords: [gap coverage, exact zero tail, signed source, two keys]

Use a narrow residual below the cutoff and a wide residual on the
plateau. One bounded integer constructs two valid reads throughout. -/
theorem encode (hw : 0 < W) (hl : 0 < L) (fit : L ≤ W)
    (tail : ∀ j, J ≤ j → e j = 0) (d : ℤ) (hd : 0 ≤ d ∧ d < J*L+W*W) :
    ∃ k, 0 ≤ k ∧ k < 2*W ∧ row W L J e (W*k) 0 ∧
      row W L J e (2*(d-J*L)-k) (e (d/L)) := by
  by_cases h : d < J*L
  · have lo := Int.emod_nonneg d hl.ne'
    have hi := Int.emod_lt_of_pos d hl
    refine ⟨2*(d%L)+1,by omega,by omega,.inl ⟨_,.inr ⟨d%L,lo,hi,rfl⟩,rfl,rfl⟩,
      .inr ⟨d/L,Int.ediv_nonneg hd.1 hl.le,(Int.ediv_lt_iff_lt_mul hl).mpr h,?_,rfl⟩⟩
    linarith [Int.emod_add_mul_ediv d L]
  · let z := d-J*L
    have hz : 0 ≤ z ∧ z < W*W := by unfold z; omega
    have lo := Int.emod_nonneg z hw.ne'
    have hi := Int.emod_lt_of_pos z hw
    refine ⟨2*(z%W),by omega,by omega,.inl ⟨_,.inl ⟨z%W,lo,hi,rfl⟩,rfl,rfl⟩,
      .inl ⟨2*(z/W),.inl ⟨z/W,Int.ediv_nonneg hz.1 hw.le,
        (Int.ediv_lt_iff_lt_mul hw).mpr hz.2,rfl⟩,?_,tail _ ((Int.le_ediv_iff_mul_le hl).mpr
          (by omega))⟩⟩
    change 2*z-2*(z%W) = _
    linarith [Int.emod_add_mul_ediv z W]

/--
id: F1827
from: [I0274]
keywords: [common table, signed 32 bit, gap alphabet]

Every table key in the concrete example has a short centered lift. -/
theorem bounds {a v : ℤ} (h : row 32768 128 2307 e a v) :
    -590593 ≤ a ∧ a ≤ 2147418112 := by
  rcases h with ⟨k,r,rfl,_⟩ | ⟨j,_,_,_,_⟩
  · rcases r with ⟨i,_,_,_⟩ | ⟨i,_,_,_⟩ <;> omega
  · omega

/--
id: F1828
from: [I0274, F1827, F0058]
keywords: [single valued lookup, field embedding, common support]

There is only one output per field key, including the negative fine bins. -/
theorem single {a b u v : ℤ} (ha : row 32768 128 2307 e a u)
    (hb : row 32768 128 2307 e b v) (eq : (a : ZMod P) = (b : ZMod P)) :
    u = v := by
  have ea := bounds ha
  have eb := bounds hb
  have h := Parity.no_wrap (M := 2^31) (by rw [abs_le]; omega) (by rw [abs_le]; omega)
    (by decide) eq
  rcases ha with ⟨k,r,rfl,rfl⟩ | ⟨j,_,_,_,rfl⟩ <;>
    rcases hb with ⟨l,t,rfl,rfl⟩ | ⟨i,_,_,_,rfl⟩
  · rfl
  · omega
  · omega
  · congr 1
    omega

/--
id: F1829
from: [I0274, F1825, F1827, F0058, F1720]
keywords: [virtual key, modular lift, causal maximum, exact exponential]

Even a field-valued source must equal a signed word. The two
authenticated rows enforce a nonnegative gap and the true exponential. -/
theorem gap (he : CausalMaverick.soft e) (m z a b v y : ℤ)
    (hm : |m| ≤ 536346752) (hz : |z| ≤ 536346752)
    (ha : row 32768 128 2307 e a v) (hb : row 32768 128 2307 e b y)
    (s : ZMod P) (readA : (a : ZMod P) = 32768*(s+32768))
    (readB : (b : ZMod P) = 2*((m:ZMod P)-z-295296)-(s+32768)) :
    z ≤ m ∧ v = 0 ∧ y = e ((m-z)/128) ∧
      ∃ u : ℤ, -32768 ≤ u ∧ u < 32768 ∧ s = u := by
  have ea := bounds ha
  have eb := bounds hb
  rw [abs_le] at hm hz
  have eq : a+32768*b = 2*32768*(m-z-2307*128) := by
    apply Parity.no_wrap (p := P) (M:=2^48) (by rw [abs_le]; omega)
      (by rw [abs_le]; omega) (by decide)
    push_cast
    rw [readA,readB]
    ring
  have tail (j : ℤ) (hj : 2307 ≤ j) := (he.2 j (by omega)).2.2.mpr hj
  obtain ⟨h,hv,hy,r⟩ := decode (by decide) (by decide) (by decide) (by decide)
    tail (m-z) a b v y ha hb eq
  refine ⟨by omega,hv,hy,2*(m-z-295296)-b-32768,?_,?_,?_⟩
  · rcases r with ⟨i,_,_,_⟩ | ⟨i,_,_,_⟩ <;> omega
  · rcases r with ⟨i,_,_,_⟩ | ⟨i,_,_,_⟩ <;> omega
  · push_cast
    rw [readB]
    ring

/--
id: F1830
from: [I0274, F1826, F1720]
keywords: [completeness, signed word, saturated gap]

The clipped score difference envelope fits the two regimes, including
the exact start of the zero tail and the last possible difference. -/
theorem complete (he : CausalMaverick.soft e) (d : ℤ) (h : 0 ≤ d ∧ d ≤ 1072693504) :
    ∃ s : ℤ, -32768 ≤ s ∧ s < 32768 ∧ row 32768 128 2307 e (32768*(s+32768)) 0 ∧
      row 32768 128 2307 e (2*(d-295296)-(s+32768)) (e (d/128)) := by
  have tail (j : ℤ) (hj : 2307 ≤ j) := (he.2 j (by omega)).2.2.mpr hj
  obtain ⟨k,lo,hi,a,b⟩ := encode (W:=32768) (L:=128) (by decide) (by decide)
    (by decide) tail d (by omega)
  exact ⟨k-32768,by omega,by omega,by rw [sub_add_cancel]; exact a,
    by rw [sub_add_cancel]; exact b⟩

/--
id: F1831
from: [I0274, E02231]
keywords: [alphabet size, unary decoder, injection, plateau]

A decoder whose output depends only on the second symbol can use
at most N(N−c) distinct pairs on the zero plateau if c symbols are
reserved for different nonzero values. -/
theorem lower {A B V : Type*} [Fintype A] [Fintype B] [Fintype V]
    (pair : B → A × A) (inj : Function.Injective pair)
    (f : A → ℤ) (zero : ∀ x, f (pair x).2 = 0)
    (positive : V → A) (diff : Function.Injective positive)
    (pos : ∀ j, f (positive j) ≠ 0) :
    Fintype.card B ≤ Fintype.card A * (Fintype.card A - Fintype.card V) := by
  classical
  let z := univ.filter fun a => f a = 0
  have h : z.card + Fintype.card V ≤ Fintype.card A := by
    have ct := Fintype.card_le_of_injective
      (fun j => (⟨positive j,mem_filter.mpr ⟨mem_univ _,pos j⟩⟩ : ↥(univ.filter fun a => f a ≠ 0))) (fun _ _ e => diff (congrArg Subtype.val e))
    rw [Fintype.card_coe] at ct
    exact (Nat.add_le_add_left ct _).trans_eq
      ((card_filter_add_card_filter_not (s:=univ) (fun a => f a = 0)).trans card_univ)
  let pack (x : B) : A × z := ((pair x).1,⟨(pair x).2,mem_filter.mpr
    ⟨mem_univ _,zero x⟩⟩)
  have ct := Fintype.card_le_of_injective pack (fun _ _ eq =>
    inj (congrArg (fun t : A × z => (t.1,t.2.val)) eq))
  rw [Fintype.card_prod,Fintype.card_coe] at ct
  exact ct.trans (Nat.mul_le_mul_left _ (by omega))

/--
id: F1832
from: [I0274, F1831]
keywords: [two key capacity, table size, quantized exponential]

The proposed alphabet is within six percent of this conditional floor. -/
theorem size (n : ℕ) (cap : 1072398209 ≤ n*(n-966)) :
    33235 ≤ n ∧ 100*(32768+128+2307) ≤ 106*n := by
  have h : 33235 ≤ n := by
    by_contra! low
    have := cap.trans (Nat.mul_le_mul (show n ≤ 33234 by omega)
      (show n-966 ≤ 33234-966 by omega))
    omega
  omega

variable {F : Type*} [Field F]

/--
id: F1833
from: [I0274, I0216, I0272]
keywords: [pair merge, common weight, rational comparison]

Use a common weight on both keys. One product forms the denominator
and one more suffices for the numerator. -/
theorem pair (z a b w : F) (ha : z-a ≠ 0) (hb : z-b ≠ 0) :
    w/(z-a)+w/(z-b) = w*(2*z-a-b)/((z-a)*(z-b)) := by
  field_simp
  ring

/--
id: F1834
from: [I0274, I0216, F1833]
keywords: [two poles, common numerator, interpolation, pair denominator]

The numerator is affine in the pole. The denominator has a public
secant correction independent of the pair. -/
theorem secant (z t a b w r : F) :
    let p := z+r*(t-z)
    w*(2*p-a-b) = (1-r)*(w*(2*z-a-b))+r*(w*(2*t-a-b)) ∧
      (p-a)*(p-b)+r*(1-r)*(t-z)^2 =
      (1-r)*((z-a)*(z-b))+r*((t-a)*(t-b)) := by
  dsimp
  constructor <;> ring

/--
id: F1835
from: [I0274, F1812]
keywords: [conditional two-pole bound, single output, attention]

A single 40-head, length-1024 rectangle has two keys per gap and
one function column. Price only its ideal lookup comparison. -/
theorem query :
    let n := 2*40*1024*512
    let q := ((2:ℕ)^64-59)^2
    n < 2^64-59 ∧ q+(n+35203-1)^2 ≤ 2*q := by decide

end
end Akita.GapAlphabet
