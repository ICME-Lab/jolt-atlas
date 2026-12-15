import Akita.MarkedMaximum
import Akita.AffineLookup
import Akita.MultipleRoots

/-! I0287. Maximum attainment by placing the distinguished encoding
of zero at one end of the first alphabet. Count only second keys. -/
namespace Akita.ExtremalMark
open Finset RowCheck RoundTie
noncomputable section
variable {F I J : Type*} [Field F] {p n : ℕ}

def slack (s : Finset I) (h : I → Finset J) (d : I → J → ℕ) :=
  ∑ i ∈ s, ∑ j ∈ h i, d i j

/--
id: F1972
from: [I0287, I0277, E02348, E02349]
keywords: [nonnegative slack, mark count, attainment, modular comparison, zero row]

A nonnegative discrepancy supported entirely on counted cells
cannot cancel every count mismatch by a constant translation. -/
theorem force [CharP F p] (hp : 1 < p) (s : Finset I)
    (h : I → Finset J) (d : I → J → ℕ)
    (cap : ∀ i ∈ s, slack s h d + (h i).card < p)
    (hit : ∀ i ∈ s, (slack s h d : F) + ((h i).card : F) = 1) :
    ∀ i ∈ s, (h i).card=1 ∧ ∀ j ∈ h i, d i j=0 := by
  have eq (i : I) (hi : i ∈ s) : slack s h d + (h i).card=1 := by
    apply CharP.natCast_injOn_Iio F p (cap i hi) hp
    simpa using hit i hi
  have zero : slack s h d = 0 := by
    by_contra nz
    have empty (i : I) (hi : i ∈ s) : h i = ∅ := card_eq_zero.mp (by have := eq i hi; omega)
    apply nz
    exact sum_eq_zero fun i hi => by rw [empty _ hi,sum_empty]
  have rows := (sum_eq_zero_iff_of_nonneg (f:=fun i => ∑ j ∈ h i, d i j)
    (fun _ _ => Nat.zero_le _)).mp zero
  intro i hi
  refine ⟨by have := eq i hi; omega,?_⟩
  exact (sum_eq_zero_iff_of_nonneg (fun _ _ => Nat.zero_le _)).mp (rows i hi)

/--
id: F1973
from: [I0287, F0114, E02349, E02350]
keywords: [row projection, constant slack, multilinear extension, optional marker]

Distribute the one scalar equally in value to all Boolean corners.
The actual sum over the key pairs uses one weight per marked cell. -/
theorem project (r : Fin n → F) (c : Row n → F) (L : F) :
    (∑ i, (L+c i)*eqWeight r i) = L + ∑ i, c i*eqWeight r i := by
  rw [show (∑ i, (L+c i)*eqWeight r i) =
    ∑ i, (L*eqWeight r i+c i*eqWeight r i) from
    sum_congr rfl fun _ _ => add_mul _ _ _,sum_add_distrib]
  rw [← neg_add_eq_zero.mp (RowCheck.cancellation L r)]

/--
id: F1974
from: [I0287, F0976, F1972, F1973, E02349]
keywords: [mark projection, Schwartz-Zippel, strict count, adaptive proof, integer gap]

A false count or a nonzero slack on a marked key has the row
degree loss. Padded row discrepancies may be set to zero. -/
theorem risk [CharP F p] [DecidableEq F] (hp : 1 < p) (s : Finset (Row n))
    (h : Row n → Finset J) (d : Row n → J → ℕ)
    (cap : ∀ i ∈ s, slack s h d+(h i).card < p)
    (c : Row n → F) (values : ∀ i ∈ s, c i = ((h i).card : F)-1)
    (bad : ¬ ∀ i ∈ s, (h i).card=1 ∧ ∀ j ∈ h i, d i j=0) (S : Finset F) :
    #{r ∈ Fintype.piFinset (fun _ : Fin n => S) |
      (slack s h d : F)+(∑ i, c i*eqWeight r i) = 0} / (#S ^ n : ℚ≥0) ≤ (n : ℚ≥0) / #S := by
  have ne : ∃ j, (slack s h d : F) + c j ≠ 0 := by
    by_contra! eq
    apply bad
    apply force (F:=F) hp s h d cap
    intro i hi
    have e := eq i
    rw [values i hi,← add_sub_assoc,sub_eq_zero] at e
    exact e
  obtain ⟨j,b⟩ := ne
  simpa only [project] using MultipleRoots.rootRisk (fun i => (slack s h d : F) + c i) j b S

/--
id: F1975
from: [I0287, F1972, E02348]
keywords: [global slack, key count, dynamic range, characteristic]

A cap from the number of live cells applies even before the marks
are proved unique. It includes the largest individual row count. -/
theorem bound (s : Finset I) (h : I → Finset J) (d : I → J → ℕ) (U : ℕ)
    (size : ∀ i ∈ s, ∀ j ∈ h i, d i j ≤ U) :
    slack s h d ≤ (∑ i ∈ s, (h i).card)*U := by
  rw [sum_mul]
  refine sum_le_sum fun i hi => ?_
  simpa using sum_le_sum (s:=h i) (f:=d i) (g:=fun _ => U) (size i hi)

/--
id: F1976
from: [I0287, E02347, E02348]
keywords: [attainment, affine recovery, first key, extreme point]

The extremal pair fixes the unknown maximum in the field before
any lift of the candidate score itself. -/
theorem anchor (a b a₀ b₀ s m u v : F) (ha : a=a₀) (hb : b=b₀) (nz : u ≠ 0)
    (read : a+v*b = a₀+v*b₀+u*(m-s)) : m=s := by
  rw [ha,hb] at read
  have e : u*(m-s)=0 := by linear_combination -read
  exact sub_eq_zero.mp ((mul_eq_zero.mp e).resolve_left nz)

def digit (B a : ℤ) := (∃ r, 0 ≤ r ∧ r < B ∧ a=B*r) ∨ a=1-B

/--
id: F1977
from: [I0287, E02348]
keywords: [quantized digit, alphabet diameter, fractional marker, untrusted source]

The shared alphabet has the width of the original radix squared.
The added key is outside the ordinary nonnegative part. -/
theorem digitBounds {B a : ℤ} (big : 1 < B) (h : digit B a) :
    1-B ≤ a ∧ a ≤ B*(B-1) := by
  have hb : 0 ≤ B := by omega
  have hm : 0 ≤ B*(B-1) := mul_nonneg hb (by omega)
  rcases h with ⟨r,lo,hi,rfl⟩ | rfl
  · exact ⟨by have := mul_nonneg hb lo; omega, mul_le_mul_of_nonneg_left (by omega) hb⟩
  · omega

/--
id: F1978
from: [I0287, F1976, E02348]
keywords: [fractional key, radix, one short digit, floor division]

After integer lifting the first key cannot be the extra symbol.
The ordinary second key is the quotient for any radix above one. -/
theorem split {B a b D : ℤ} (big : 1 < B) (ha : digit B a) (hb : digit B b)
    (read : a+B*b=B*D) (mark : b=1-B → D=0) :
    0 ≤ D ∧ D < B*B ∧ ∃ r, 0 ≤ r ∧ r < B ∧ a=B*r ∧
      ((b=1-B ∧ r=B-1 ∧ D=0) ∨ b=B*(D/B)) := by
  have pos : 0 < B := by omega
  rcases ha with ⟨r,lo,hi,rfl⟩ | h
  · have e : r+b=D := mul_left_cancel₀ pos.ne' (by linarith)
    rcases hb with ⟨v,hv,cap,rfl⟩ | key
    · have good : D/B=v := by
        apply le_antisymm
        · apply Int.lt_add_one_iff.mp
          rw [Int.ediv_lt_iff_lt_mul pos]; nlinarith
        · rw [Int.le_ediv_iff_mul_le pos]; nlinarith
      have bound := mul_le_mul_of_nonneg_left (show v+1 ≤ B by omega) pos.le
      exact ⟨by nlinarith,by nlinarith,r,lo,hi,rfl,.inr (by rw [good])⟩
    · have m := mark key
      exact ⟨by omega,by nlinarith,r,lo,hi,rfl,.inl ⟨key,by omega,m⟩⟩
  · have one : B*(D-b+1)=1 := by linarith
    by_cases t : 0 < D-b+1
    · have := mul_le_mul_of_nonneg_left (show 1 ≤ D-b+1 by omega) pos.le
      omega
    have := mul_nonpos_of_nonneg_of_nonpos pos.le (not_lt.mp t)
    omega

/--
id: F1979
from: [I0287, F1978, E02348]
keywords: [ties, encoding, coverage, maximal digit, optional zero]

All radix-square values have a regular encoding. Zero has a
second one with maximal first key. -/
theorem encode {B D : ℤ} (big : 1 < B) (range : 0 ≤ D ∧ D < B*B)
    (chosen : Bool) (zero : chosen → D=0) :
    ∃ r b, 0 ≤ r ∧ r < B ∧ digit B (B*r) ∧ digit B b ∧
      B*r+B*b=B*D ∧ (b=1-B ↔ chosen) ∧ (chosen → r=B-1) := by
  have pos : 0 < B := by omega
  cases chosen
  · have lo := Int.emod_nonneg D pos.ne'
    have hi := Int.emod_lt_of_pos D pos
    have hl := Int.ediv_nonneg range.1 pos.le
    have hh := (Int.ediv_lt_iff_lt_mul pos).mpr range.2
    have bn := mul_nonneg pos.le hl
    exact ⟨D%B,B*(D/B),lo,hi,.inl ⟨_,lo,hi,rfl⟩,.inl ⟨_,hl,hh,rfl⟩,
      by rw [← mul_add,Int.emod_add_mul_ediv],iff_of_false (by omega) (by decide),by simp⟩
  · rw [zero rfl]
    exact ⟨B-1,1-B,by omega,by omega,.inl ⟨B-1,by omega,by omega,rfl⟩,
      .inr rfl,by ring,iff_of_true rfl rfl,by simp⟩

/--
id: F1980
from: [I0287, F0058, F0655, F1977, F1978, E02348]
keywords: [Q10, modular lift, signed residual, score quotient]

A field equation with an attained bounded gap recovers either the
ordinary quotient or a zero label. Both keys have unique integer lifts. -/
theorem qwen (a b D : ℤ) (ha : digit 65536 a) (hb : digit 65536 b)
    (hd : |D| ≤ 2^54)
    (read : (a : ZMod P)+65536*b=65536*D)
    (mark : b=1-65536 → (D : ZMod P)=0) :
    0 ≤ D ∧ D < 2^32 ∧ ∃ r, 0 ≤ r ∧ r < 65536 ∧ a=65536*r ∧
      ((b=1-65536 ∧ r=65535 ∧ D=0) ∨ b=65536*(D/65536)) := by
  have ra := digitBounds (by decide) ha
  have rb := digitBounds (by decide) hb
  have eq : a+65536*b=65536*D := by
    have e : ((a+65536*b : ℤ) : ZMod P) = ((65536*D : ℤ) : ZMod P) := by
      push_cast
      exact read
    obtain ⟨k,hk⟩ := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ _).mp e.symm
    rw [abs_le] at hd
    change a+65536*b-65536*D = 18446744073709551557*k at hk
    have cap : -65 ≤ k ∧ k ≤ 65 := by constructor <;> linarith only [hk,hd,ra,rb]
    have forceSmall (x : ℤ) (h : 65536 ∣ x) (lo : -4000 ≤ x) (hi : x ≤ 4000) :
        x=0 := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs h (by omega)
    rcases ha with ⟨r,_,_,h⟩ | h
    · have zero := forceSmall (59*k) ⟨281474976710656*k-r-b+D,by linarith only [hk,h]⟩
        (by linarith only [cap]) (by linarith only [cap])
      linarith only [zero,hk]
    · have zero := forceSmall (59*k+1) ⟨281474976710656*k+1-b+D,by linarith only [hk,h]⟩
        (by linarith only [cap]) (by linarith only [cap])
      have no (x : ℤ) : 59*x+1≠0 := by omega
      exact (no k zero).elim
  exact split (by decide) ha hb eq (fun m => Parity.no_wrap (p:=P) (b:=0) hd (by decide) (by decide)
    (by simpa using mark m))

abbrev special : ℤ := -656126
def key (e : ℤ → ℤ) (a v : ℤ) :=
  GapAlphabet.row 32768 128 2307 e a v ∨ (a=special ∧ v=e 0)
variable {e : ℤ → ℤ}

/--
id: F1981
from: [I0287, F1827, E02348]
keywords: [saturated gap, scalar alphabet, maximal first key]

All comparison keys are within one signed word of 32 bits. -/
theorem bounds {a v : ℤ} (h : key e a v) : -656126 ≤ a ∧ a ≤ 2147418112 := by
  rcases h with u | ⟨rfl,_⟩
  · have := GapAlphabet.bounds u
    omega
  · decide

/--
id: F1982
from: [I0287, F0058, F1827, F1828, F1981, E02348]
keywords: [single label, marked bin, lifted keys]

The new marker is below the least fine key and unambiguous
as a field key under the same public table. -/
theorem functional {a v b w : ℤ} (ha : key e a v) (hb : key e b w)
    (eq : (a : ZMod P)=b) : a=b ∧ v=w := by
  have ba := bounds ha
  have bb := bounds hb
  have ab := Parity.no_wrap (M:=2^31) (by rw [abs_le]; omega)
    (by rw [abs_le]; omega) (by decide) eq
  subst b
  refine ⟨rfl,?_⟩
  rcases ha with x | ⟨h,rfl⟩ <;> rcases hb with y | ⟨g,rfl⟩
  · exact GapAlphabet.single x y rfl
  · have := GapAlphabet.bounds x
    unfold special at g
    omega
  · have := GapAlphabet.bounds y
    unfold special at h
    omega
  · rfl

/--
id: F1983
from: [I0287, F0058, F1829, F1981, F1982, E02348]
keywords: [clipped score, one sided mark, division, exact exponential]

After the marked score is known, every pair has the required
label. The extra symbol is impossible on the first side. -/
theorem clipped (he : CausalMaverick.soft e) (m z a b u v : ℤ)
    (hm : |m| ≤ 536346752) (hz : |z| ≤ 536346752)
    (ha : key e a u) (hb : key e b v)
    (s : ZMod P) (readA : (a : ZMod P) = 32768*(s+32768))
    (readB : (b : ZMod P) = 2*((m:ZMod P)-z-295296)-(s+32768))
    (mark : b=special → a=2147418112) :
    a≠special ∧ z ≤ m ∧ u=0 ∧ v=e ((m-z)/128) ∧
      ∃ r : ℤ, -32768 ≤ r ∧ r < 32768 ∧ s=r := by
  have ab := bounds ha
  have bb := bounds hb
  have eq : a+32768*b=2*32768*(m-z-295296) := by
    apply Parity.no_wrap (p:=P) (M:=2^48) (by rw [abs_le]; omega)
      (by rw [abs_le] at *; omega) (by decide)
    push_cast
    rw [readA,readB]
    ring
  have ne : a≠special := by unfold special; omega
  have normal := ha.resolve_right (fun h => ne h.1)
  refine ⟨ne,?_⟩
  rcases hb with ok | ⟨h,rfl⟩
  · exact GapAlphabet.gap he m z a b u v hm hz normal ok s readA readB
  · have big := mark h
    unfold special at h
    have same : m=z := by omega
    have ua : key e 2147418112 0 := .inl (.inl ⟨65534,.inl ⟨32767,by decide,
      by decide,by decide⟩,by decide,rfl⟩)
    obtain ⟨_,out⟩ := functional (.inl normal) ua (by rw [big])
    have val : s = ((32766:ℤ) : ZMod P) := by
      rw [h,same] at readB
      push_cast at readB ⊢
      linear_combination readB
    exact ⟨by omega,out,by simp [same],32766,by decide,by decide,val⟩

/--
id: F1984
from: [I0287, F1827, F1830, E02348]
keywords: [marked zero, ties, saturated alphabet, honest encoding]

The largest even residual gives a second honest code for zero
without widening the Akita source. -/
theorem comparison (he : CausalMaverick.soft e) (D : ℤ) (range : 0 ≤ D ∧ D ≤ 1072693504)
    (chosen : Bool) (zero : chosen → D=0) :
    ∃ r : ℤ, -32768 ≤ r ∧ r < 32768 ∧
      key e (32768*(r+32768)) 0 ∧ key e (2*(D-295296)-(r+32768)) (e (D/128)) ∧
      (2*(D-295296)-(r+32768)=special ↔ chosen) ∧ (chosen → r=32766) := by
  cases chosen
  · obtain ⟨r,lo,hi,l,h⟩ := GapAlphabet.complete he D range
    have := GapAlphabet.bounds h
    exact ⟨r,lo,hi,.inl l,.inl h,iff_of_false (by unfold special;omega) (by decide),by simp⟩
  · rw [zero rfl]
    exact ⟨32766,by decide,by decide,.inl (.inl ⟨65534,.inl ⟨32767,by decide,by decide,
      by decide⟩,by decide,rfl⟩),.inr ⟨by decide,rfl⟩,iff_of_true (by decide) rfl,by simp⟩

/--
id: F1985
from: [I0287, F1975, F1977, F1981, E02348]
keywords: [mark bound, Q10, clipped comparison, integer lift]

Both full examples fit the characteristic using all causal
cells before uniqueness. The Q10 keys admit a common signed shift. -/
theorem capacity :
    448*1024*1025/2*(65536^2-1)+1024 < P ∧
    40*1024*1025/2*(2147418112+656126)+1024 < P ∧
    (65536*65535+65535 : ℕ) = 2^32-1 ∧
    ((65536*65535 : ℤ) - (2^31-65535)) = 2^31-1 ∧
    ((1-65536 : ℤ) - (2^31-65535)) = -(2^31) := by decide

/--
id: F1986
from: [I0287, F1972, F1968, E02351]
keywords: [total count, extra symbol, guard column, saturation]

The total number of markers leaves no room for a first-key
marker after the second counts have been proved. -/
theorem exclude [CharP F p] (x y H : ℕ) (size : x+y < p) (one : y=H)
    (exactCount : (x:F)+y=H) : x=0 := by
  have zero : (x:F)=0 := by rw [← one] at exactCount; linear_combination exactCount
  apply CharP.natCast_injOn_Iio F p (show x < p by omega) (show 0 < p by omega)
  simpa using zero

/--
id: F1987
from: [I0287, F0058, F1977, F1978, F1986, E02351]
keywords: [early division, common radix, field lift, conditional cancellation]

With a regular first key and a cancellable radix it suffices
to lift r+b=D. There is no factor B on the large gap. -/
theorem divide {B a b D M : ℤ} (big : 1 < B) (ha : digit B a) (hb : digit B b)
    (no : a≠1-B) (nz : ∀ z : ZMod p, (B : ZMod p)*z=0 → z=0)
    (hd : |D| ≤ M) (size : 2*M < p) (rad : B*B ≤ M)
    (read : (a : ZMod p)+B*b=B*D) : a+B*b=B*D := by
  obtain ⟨r,lo,hi,rfl⟩ := ha.resolve_right no
  have fld : ((r+b : ℤ) : ZMod p) = D := by
    apply sub_eq_zero.mp
    apply nz
    push_cast at read ⊢
    linear_combination read
  have br := digitBounds big hb
  have eq := Parity.no_wrap (a:=r+b) (M:=M) (by rw [abs_le];constructor <;> nlinarith) hd size fld
  rw [← mul_add,eq]

/--
id: F1988
from: [I0287, F1831, E02352]
keywords: [alphabet cardinality, optional code, pair capacity]

A second representation of zero requires at least one more symbol
than the radix when the two columns share an alphabet. -/
theorem symbols {A : Type*} [Fintype A] {B : ℕ}
    (code : Fin (B*B+1) → A × A) (separate : Function.Injective code) :
    B+1 ≤ Fintype.card A := by
  have h := Fintype.card_le_of_injective code separate
  rw [Fintype.card_fin,Fintype.card_prod] at h
  by_contra! small
  have b : Fintype.card A ≤ B := by omega
  have := Nat.mul_le_mul b b
  omega

/--
id: F1989
from: [I0287, F1977, E02352]
keywords: [radix, arithmetic progression, maximum remainder, minimal diameter]

For the same progression of integer keys in each ordinary role,
a different second symbol at the largest first key forces the step
to be a positive multiple of the radix. -/
theorem diameter {B h c m : ℤ} (big : 1 < B) (pos : 0 < h)
    (mark : h*(B-1)+B*(m-c)=0) :
    B ∣ h ∧ B*B-1 ≤ (c+h*(B-1))-m := by
  have e : h=B*(h+m-c) := by linear_combination -mark
  have n : 1 ≤ h+m-c := by
    by_contra! low
    have := mul_nonpos_of_nonneg_of_nonpos (show 0 ≤ B by omega)
      (show h+m-c ≤ 0 by omega)
    omega
  have step : B ≤ h := by nlinarith
  have low : B-1 ≤ c-m := by
    by_contra! sm
    have := mul_lt_mul_of_pos_left sm (show 0 < B by omega)
    nlinarith
  exact ⟨⟨_,e⟩,by nlinarith⟩

end
end Akita.ExtremalMark
