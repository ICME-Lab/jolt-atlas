import Akita.ShortQuotient

/-! I0632 and I0633. Signed auxiliary words and a one-sided
comparison at an arbitrary positive quotient. -/
namespace Akita.AbsoluteQuery
open Finset SquaredRadius
open WideDirection (Z)
variable {n : ℕ}

def diff (a b : Vec n) (i : Fin n) := a i-b i

/--
id: F4303
from: [I0632, I0633, F4100, F4178]
keywords: [signed difference, query energy, field lift, distance, nonnegative words]

The loose difference fits the first lift. The checked radius then
makes the narrow lift applicable to the same difference.
-/
theorem recover (y a b : Vec n) (A M N D s : ℤ) (width : n ≤ 2560)
    (ha : ∀ i, 0 ≤ a i ∧ a i ≤ 65535) (hb : ∀ i, 0 ≤ b i ∧ b i ≤ 65535)
    (hA : 0 ≤ A) (hM : 0 ≤ M ∧ M ≤ 1024) (hs : 0 < s)
    (bound : energy y ≤ A^2) (fit : A+s*M ≤ 2^32-1)
    (hn : 0 ≤ N ∧ N ≤ M^2) (hd : 0 ≤ D ∧ D < RoundTie.P)
    (cn : (energy (diff a b) : Z) = N) (cd : (energy (err y (diff a b) s) : Z) = D) :
    energy (diff a b) = N ∧ energy (err y (diff a b) s) = D := by
  have h : ∀ i, |diff a b i| ≤ 98304 := by
    intro i
    rw [diff,abs_le]
    have := ha i
    have := hb i
    omega
  have top : N ≤ 2^32 := hn.2.trans
    ((pow_le_pow_left₀ hM.1 hM.2 2).trans (by decide))
  have norm := (WideDirection.norm _ N width h ⟨hn.1,top⟩ cn).1
  have short (i) : |diff a b i| ≤ 32768 := by
    have u : (diff a b i)^2 ≤ energy (diff a b) :=
      single_le_sum (f:=fun j => (diff a b j)^2) (fun j _ => sq_nonneg _) (mem_univ i)
    have v := u.trans (norm.le.trans hn.2)
    have w := v.trans (pow_le_pow_left₀ hM.1 hM.2 2)
    rw [abs_le]
    constructor <;> nlinarith only [w]
  exact TiedScale.recover y _ A M N D s width short hA hM hs bound fit hn hd cn cd

/--
id: F4304
from: [I0632, F4285]
keywords: [absolute sum, centered quotient, coordinate bound, parity, signed split]

Two nonnegative words cover the centered parity error without
requiring disjoint supports.
-/
theorem parity (w a b : Vec n) (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i) :
    |dot (fun i => 2*w i-ShortQuotient.center w i) (diff a b)| ≤ l1 (diff a b) ∧
    l1 (diff a b) ≤ ∑ i, (a i+b i) := by
  constructor
  · refine (abs_sum_le_sum_abs _ _).trans ?_
    apply sum_le_sum
    intro i _
    have h : |2*w i-ShortQuotient.center w i| = 1 := by
      rw [(ShortQuotient.centered w (diff a b)).1 i, abs_eq_max_neg]
      omega
    rw [abs_mul,h,one_mul]
  · apply sum_le_sum
    intro i _
    rw [diff,abs_le]
    constructor <;> linarith only [ha i,hb i]

/--
id: F4305
from: [I0632, F4179, F4282, F4304]
keywords: [centered quotient, absolute bound, signed slack, sufficient comparison]

The former two-sided certificate may replace its Euclidean
allowance by any verified upper bound on the absolute sum.
-/
theorem centered (w y a b : Vec n) (s R e K T L z c : ℤ)
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i)
    (hs : 0 < s) (hr : 0 ≤ R) (he : 0 ≤ e) (hw : energy w ≤ (2*R)^2)
    (hy : energy (err y (diff a b) s) ≤ (s*e)^2)
    (hk : l1 (diff a b) ≤ K) (cap : L ≤ (2*T-s*(K+c))/(4*s))
    (word : 4*z=4*(L-e*R)-dot (ShortQuotient.center w) (diff a b)+c) :
    (0 ≤ z → dot w y ≤ T) ∧ (T < dot w y → z < 0) := by
  let q := diff a b
  let r : Vec n := fun i => 2*w i-ShortQuotient.center w i
  have u := TiedScale.ball w _ _ _ (by omega : 0 ≤ 2*R) (mul_nonneg hs.le he) hw hy
  have v : |dot r q| ≤ K := (parity w a b ha hb).1.trans hk
  have eq : 2*dot w y-s*dot (ShortQuotient.center w) q =
      2*dot w (err y q s)+s*dot r q := by
    unfold dot
    rw [mul_sum,mul_sum,← sum_sub_distrib,mul_sum,mul_sum,← sum_add_distrib]
    exact sum_congr rfl fun i _ => by dsimp only [err,r]; ring
  apply ShortQuotient.safe 2 _ (dot (ShortQuotient.center w) q) s R K e 1 T L z c
    (by decide) hs _ (by simpa using cap) word
  rw [eq]
  apply (abs_add_le _ _).trans
  rw [abs_mul,abs_mul,abs_of_pos hs,abs_of_pos (by decide : (0:ℤ)<2)]
  dsimp only [q]
  linarith only [u,mul_le_mul_of_nonneg_left v hs.le]

def quot (p : ℤ) (w : Vec n) (i : Fin n) := w i/p

/--
id: F4306
from: [I0633, E04508]
keywords: [floor division, signed weight, radix, directed allowance]

For floor quotients only the positive word costs a residual.
The identity works for arbitrary signed registered rows.
-/
theorem directed (p : ℤ) (w a b : Vec n) (hp : 0 < p)
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i) :
    dot w (diff a b) ≤ p*dot (quot p w) (diff a b)+(p-1)*∑ i, a i := by
  unfold dot
  rw [mul_sum,mul_sum,←sum_add_distrib]
  apply sum_le_sum
  intro i _
  have r := Int.emod_nonneg (w i) hp.ne'
  have s := Int.emod_lt_of_pos (w i) hp
  have k := Int.emod_add_mul_ediv (w i) p
  dsimp only [diff,quot]
  linarith only [mul_nonneg r (hb i),
    mul_le_mul_of_nonneg_right (show w i%p ≤ p-1 by omega) (ha i),
    congrArg (fun x : ℤ => x*(a i-b i)) k]

/--
id: F4307
from: [I0633, F4179, F4306]
keywords: [threshold comparison, exact outsider, directed quotient, integer slack]

One public ceiling suffices. No consistency of the words with
nearest rounding or separate scalar for their sum is assumed.
-/
theorem safe (p : ℤ) (w y a b : Vec n) (s R e T L z : ℤ) (hp : 0 < p)
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i)
    (hs : 0 < s) (hr : 0 ≤ R) (he : 0 ≤ e) (hw : energy w ≤ (p*R)^2)
    (hy : energy (err y (diff a b) s) ≤ (s*e)^2) (cap : L ≤ T/s)
    (word : p*z=L-p*(e*R+dot (quot p w) (diff a b))-(p-1)*∑ i, a i) :
    dot w y + s*p*z ≤ T ∧ (0 ≤ z → dot w y ≤ T) ∧ (T < dot w y → z < 0) := by
  have u := TiedScale.ball w _ _ _ (mul_nonneg hp.le hr) (mul_nonneg hs.le he) hw hy
  have eq : dot w (err y (diff a b) s)=dot w y-s*dot w (diff a b) := by
    unfold dot
    rw [mul_sum,← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by dsimp only [err];ring
  rw [eq] at u
  have h : dot w y + s*p*z ≤ T := by
    linarith only [(abs_le.mp u).2,(Int.le_ediv_iff_mul_le hs).mp cap,
      mul_le_mul_of_nonneg_left (directed p w a b hp ha hb) hs.le,
      congrArg (fun x : ℤ => s*x) word]
  have ok : 0 ≤ z → dot w y ≤ T := fun hz => by
    linarith only [h,mul_nonneg (mul_nonneg hs.le hp.le) hz]
  exact ⟨h,ok,fun bad => lt_of_not_ge fun h' => bad.not_ge (ok h')⟩

/--
id: F4308
from: [I0633, F4307]
keywords: [lowered ceiling, residue packing, integer radix, exact displacement]

For an arbitrary reduced ceiling f, place the correction inside
the transmitted L. This loses no cell at a negative threshold.
-/
theorem ceiling (p s T f t g : ℤ) (hp : 0 < p) (hs : 0 < s) :
    let L := p*f+(p-1)*t
    (L ≤ T/s ↔ f ≤ (T-s*((p-1)*t))/(p*s)) ∧
    p*(f-g) = L-p*g-(p-1)*t := by
  dsimp only
  rw [Int.le_ediv_iff_mul_le hs,Int.le_ediv_iff_mul_le (mul_pos hp hs)]
  exact ⟨by constructor <;> intro h <;> linarith only [h],by ring⟩

/--
id: F4309
from: [I0632, I0633, F4285, F4308]
keywords: [one-sided ceiling, centered equivalence, signed residue, parity]

Take m as the signed sum and K as the total of both words.
Then K+m=2t with t the positive word sum, even for overlaps.
Translate every old ceiling without changing a displacement.
-/
theorem same (T s K m t L V g z : ℤ) (hs : 0 < s) (h : K+m=2*t) :
    let c := m%4
    let f := L-m/4
    let A := 2*f+t
    (L ≤ (2*T-s*(K+c))/(4*s) ↔ A ≤ T/s) ∧
    (4*z=4*(L-g)-(4*V+m)+c ↔ 2*z=A-2*(g+V)-t) := by
  dsimp only
  have a : m%4+4*(m/4)=m := by omega
  rw [Int.le_ediv_iff_mul_le (by omega : 0 < 4*s),Int.le_ediv_iff_mul_le hs]
  constructor
  · constructor <;> intro b <;> linarith only [b,
      congrArg (fun x : ℤ => s*x) h,congrArg (fun x : ℤ => s*x) a]
  · omega

/--
id: F4310
from: [I0633, F0058, F4283]
keywords: [field lift, signed digit, positive mass, radix, modular equality]

An opening of the combined linear expression suffices. The bound
on its sum uses the raw words before any optimality argument.
-/
theorem lift (p L q V lo hi : ℤ) (a : Vec n) (width : n ≤ 2560)
    (hp : 1 ≤ p ∧ p ≤ 16) (hl : |L| ≤ 24000000)
    (hq : 0 ≤ q ∧ q ≤ 180000) (hv : |V| ≤ 6963200)
    (w : 0 ≤ lo ∧ lo < 65536) (d : -128 ≤ hi ∧ hi < 128)
    (ha : ∀ i, 0 ≤ a i ∧ a i ≤ 65535)
    (eq : ((p*(lo+hi*65536):ℤ):Z) = ((L-p*(q+V)-(p-1)*∑ i, a i:ℤ):Z)) :
    p*(lo+hi*65536)=L-p*(q+V)-(p-1)*∑ i, a i := by
  have top : ∑ i, a i ≤ ∑ _ : Fin n, (65535:ℤ) := sum_le_sum fun i _ => (ha i).2
  rw [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at top
  have non : 0 ≤ ∑ i, a i := sum_nonneg fun i _ => (ha i).1
  have m := mul_le_mul (show p-1 ≤ 15 by omega) (show ∑ i, a i ≤ 167769600 by omega)
    non (by decide)
  have low := mul_nonneg (show 0 ≤ p-1 by omega) non
  have pp : |p| ≤ 16 := by rw [abs_le];omega
  rw [abs_le] at hv hl
  have r := mul_le_mul pp (show |q+V| ≤ 7143200 by rw [abs_le];omega) (abs_nonneg _) (by decide)
  have u := mul_le_mul pp (show |lo+hi*65536| ≤ 8388608 by rw [abs_le];omega) (abs_nonneg _) (by decide)
  rw [← abs_mul, abs_le] at r u
  apply Parity.no_wrap (M:=2^32) (p:=RoundTie.P) _ _ (by decide) eq
  · rw [abs_le];omega
  · rw [abs_le];omega

end Akita.AbsoluteQuery
