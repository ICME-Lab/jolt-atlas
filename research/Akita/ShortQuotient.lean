import Akita.TiedScale

/-! I0627. A coarse row may use half-integral weights without
enlarging the worst-case error of an auxiliary query. -/
namespace Akita.ShortQuotient
open Finset SquaredRadius
open WideDirection (Z)
variable {n : ℕ}

/--
id: F4276
from: [I0627, E04478]
keywords: [even sum, covering radius, second nearest, signed residual]

Use the other nearest neighbor at one coordinate attaining r.
Four coordinates suffice to retain the full rectangular bound.
-/
theorem radius (n s r : ℤ) (hn : 4 ≤ n) (hr : 0 ≤ r ∧ 2*r ≤ s) :
    4*((n-1)*r^2+(s-r)^2) ≤ n*s^2 := by
  have a : 0 ≤ s := by omega
  have b := mul_nonneg (show 0 ≤ n-4 by omega) a
  have c := mul_nonneg (show 0 ≤ n by omega) hr.1
  have h := mul_nonneg (show 0 ≤ s-2*r by omega)
    (show 0 ≤ (n-4)*s+2*n*r by linarith only [b,c])
  linarith only [h]

/--
id: F4277
from: [I0627, F3039, F4276]
keywords: [nearest rounding, even parity, auxiliary vector, maximum residual]

A nearest signed vector or a change at one maximum residual achieves
even coordinate sum at the original worst-case squared distance.
-/
theorem evenQuery (y : Vec n) (s : ℤ) (hn : 4 ≤ n) (hs : 0 < s) :
    ∃ c : Vec n, (∑ i, c i)%2 = 0 ∧ 4*energy (err y c s) ≤ n*s^2 := by
  let q := SquaredRadius.round y s
  let d := err y q s
  obtain ⟨k,_,top⟩ := exists_max_image univ (fun i => |d i|)
    ⟨⟨0,by omega⟩,mem_univ _⟩
  let r := |d k|
  have p : 0 ≤ r := abs_nonneg _
  have t := (RadiusCrossing.nearest (y k) s (q k) hs).mp rfl
  have h : 2*r ≤ s := by
    change -s ≤ 2*d k ∧ 2*d k < s at t
    unfold r
    rw [abs_eq_max_neg]
    omega
  have a : energy d ≤ n*r^2 := by
    have u : ∑ i, (d i)^2 ≤ ∑ _ : Fin n, r^2 := by
      apply sum_le_sum
      intro i hi
      simpa only [r,sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (top i hi) 2
    simpa only [energy,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] using u
  have b := radius n s r (by omega) ⟨p,h⟩
  by_cases z : (∑ i, q i)%2=0
  · refine ⟨q,z,?_⟩
    change 4*energy d ≤ _
    linarith only [a,b,mul_nonneg hs.le (sub_nonneg.mpr h)]
  let u : ℤ := if 0 ≤ d k then 1 else -1
  let c : Vec n := fun i => q i + if i=k then u else 0
  have v : ∑ i, c i = (∑ i, q i)+u := by simp [c,sum_add_distrib]
  have change : (d k - s*u)^2=(s-r)^2 := by
    dsimp only [r,u]
    split_ifs with pos
    · rw [abs_of_nonneg pos]
      ring
    · rw [abs_of_neg (by omega : d k < 0)]
      ring
  have total : energy (err y c s)=energy d + ((s-r)^2-r^2) := by
    have point (i : Fin n) : (err y c s i)^2=(d i)^2+
        (if i=k then (s-r)^2-r^2 else 0) := by
      by_cases eq : i=k
      · subst i
        rw [if_pos rfl,show err y c s k=d k-s*u by simp [c,d,err];ring,change]
        rw [show r^2=(d k)^2 from sq_abs _]
        ring
      · simp [c,d,err,eq]
    simp only [energy,point,sum_add_distrib,sum_ite_eq',mem_univ,if_true]
  refine ⟨c,?_,?_⟩
  · rw [v]
    unfold u
    split_ifs <;> omega
  · linarith only [total,a,b]

/--
id: F4278
from: [I0627, F4176, F4277]
keywords: [signed query, honest witness, integer step, Euclidean norm]

Rounding to an even sum is possible at the same sufficient scale.
-/
theorem witness (y : Vec n) (s M e : ℤ) (hn : 4 ≤ n) (hs : 0 < s)
    (he : 0 ≤ e ∧ e ≤ M) (width : (n:ℤ) ≤ 4*e^2)
    (fit : energy y ≤ (s*(M-e))^2) :
    ∃ c : Vec n, (∑ i, c i)%2=0 ∧ energy c ≤ M^2 ∧
      energy (err y c s) ≤ (s*e)^2 := by
  obtain ⟨c,p,h⟩ := evenQuery y s hn hs
  have bound : energy (err y c s) ≤ (s*e)^2 := by
    linarith only [h,mul_le_mul_of_nonneg_right width (sq_nonneg s)]
  have neg : energy (fun i => -err y c s i) ≤ (s*e)^2 := by
    simpa only [energy,neg_sq] using bound
  have b := TiedScale.add y _ _ _ (mul_nonneg hs.le (sub_nonneg.mpr he.2))
    (mul_nonneg hs.le he.1) fit neg
  have eq : energy (fun i => y i + -err y c s i) = s^2*energy c := by
    unfold energy
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by dsimp only [err]; ring
  rw [eq] at b
  refine ⟨c,p,?_,bound⟩
  apply le_of_mul_le_mul_left _ (show 0 < s^2 by positivity)
  linarith only [b]

def oddRow (w : Vec n) (i : Fin n) := 2*(w i/2)+1

/--
id: F4279
from: [I0627, E04477, E04479]
keywords: [odd quotient, parity bit, signed residual, exact error energy]

The same arithmetic quotient recovers both the exact signed row
and its odd approximation. The residual vanishes on odd entries.
-/
theorem oddWeight (w : Vec n) :
    (∀ i, w i=oddRow w i+(w i%2)-1) ∧
    energy (fun i => w i-oddRow w i) ≤ n := by
  constructor
  · intro i
    unfold oddRow
    omega
  · have h (i : Fin n) : (w i-oddRow w i)^2 ≤ 1 := by
      unfold oddRow
      rcases (show w i-(2*(w i/2)+1)=0 ∨ w i-(2*(w i/2)+1) = -1 by omega) with a|a <;>
        rw [a] <;> decide
    simpa [energy] using sum_le_sum (s:=univ) fun i _ => h i

/--
id: F4280
from: [I0627, E04477]
keywords: [half integral row, even coordinate sum, integer projection, parity]

Each row can choose its own common parity. Only the query needs
an even sum in the honest construction.
-/
theorem integral (a c v : Vec n) (p : ℤ)
    (row : ∀ i, a i=2*v i+p) (even : (∑ i, c i)%2=0) :
    ∃ j : ℤ, dot a c=2*j := by
  refine ⟨dot v c+p*((∑ i, c i)/2),?_⟩
  have eq : dot a c = 2*dot v c + p*(∑ i, c i) := by
    unfold dot
    rw [mul_sum,mul_sum,← sum_add_distrib]
    exact sum_congr rfl fun i _ => by rw [row];ring
  have d : (∑ i, c i)=2*((∑ i, c i)/2) := by omega
  linarith only [eq,congrArg (fun x : ℤ => p*x) d]

/--
id: F4281
from: [I0627, F4179]
keywords: [coarse query, signed row, joint error budget, Cauchy bound]

Both residuals are charged. Only the query distance multiplies an
exact registered row radius.
-/
theorem error (w a y c : Vec n) (d s B D e m : ℤ) (kd : 0 < d)
    (hs : 0 < s) (hb : 0 ≤ B) (hd : 0 ≤ D) (he : 0 ≤ e) (hm : 0 ≤ m)
    (hw : energy w ≤ (2*B)^2) (ha : energy (fun i => d*w i-a i) ≤ D^2)
    (hy : energy (err y c s) ≤ (s*e)^2) (hc : energy c ≤ m^2) :
    |d*dot w y-s*dot a c| ≤ s*(2*d*e*B+m*D) := by
  have u := TiedScale.ball w _ _ _ (by omega : 0 ≤ 2*B) (mul_nonneg hs.le he) hw hy
  have v := TiedScale.ball _ c _ _ hd hm ha hc
  have k : d*dot w y-s*dot a c = d*dot w (err y c s)+s*dot (fun i => d*w i-a i) c := by
    unfold dot
    rw [mul_sum,mul_sum,← sum_sub_distrib,mul_sum,mul_sum,← sum_add_distrib]
    exact sum_congr rfl fun i _ => by dsimp only [err]; ring
  rw [k]
  apply (abs_add_le _ _).trans
  rw [abs_mul,abs_mul,abs_of_pos hs,abs_of_pos kd]
  linarith only [mul_le_mul_of_nonneg_left u kd.le,mul_le_mul_of_nonneg_left v hs.le]

/--
id: F4282
from: [I0627, F4281, F4202]
keywords: [sufficient comparison, coarse ceiling, negative edge, integer gap]

A nonnegative displacement implies the exact raw threshold.
Conversely every winner above it remains an exact edge.
-/
theorem safe (d S J s B D e m T L z c : ℤ) (kd : 0 < d) (hs : 0 < s)
    (he : |d*S-s*J| ≤ s*(2*d*e*B+m*D))
    (cap : L ≤ (d*T-s*(m*D+c))/(2*d*s))
    (word : 2*d*z=2*d*(L-e*B)-J+c) :
    (0 ≤ z → S ≤ T) ∧ (T < S → z < 0) := by
  have h := (Int.le_ediv_iff_mul_le (show 0 < 2*d*s by positivity)).mp cap
  have hi := (abs_le.mp he).2
  have a : d*(S+2*s*z) ≤ d*T := by
    linarith only [h,hi,congrArg (fun x : ℤ => s*x) word]
  have b : 0 ≤ z → S ≤ T := fun hz => by
    linarith only [le_of_mul_le_mul_left a kd,mul_nonneg hs.le hz]
  exact ⟨b,fun h' => lt_of_not_ge fun hz => h'.not_ge (b hz)⟩

/--
id: F4283
from: [I0627, F0058, F4181]
keywords: [field lift, signed high, low word, parity test, fractional projection]

Multiplying by the common denominator forces the residue in the
same equation, including for a possibly dishonest auxiliary input.
-/
theorem lift (d L q J hi lo c : ℤ) (grid : d=1 ∨ d=2)
    (hl : |L| ≤ 4000000) (hq : 0 ≤ q ∧ q ≤ 106496) (hj : |J| ≤ d*6963200)
    (h : -128 ≤ hi ∧ hi < 128) (l : 0 ≤ lo ∧ lo < 65536) (hc : 0 ≤ c ∧ c < 2*d)
    (field : ((2*d*(lo+hi*65536) : ℤ) : Z) = ((2*d*(L-q)-J+c : ℤ) : Z)) :
    2*d*(lo+hi*65536)=2*d*(L-q)-J+c ∧ J%(2*d)=c := by
  rw [abs_le] at hl hj
  have eq := Parity.no_wrap (M:=2^25) (p:=RoundTie.P)
    (a:=2*d*(lo+hi*65536)) (b:=2*d*(L-q)-J+c)
    (by rw [abs_le]; rcases grid with rfl|rfl <;> norm_num <;> omega)
    (by rw [abs_le]; rcases grid with rfl|rfl <;> norm_num <;> omega) (by decide) field
  exact ⟨eq,by rcases grid with rfl|rfl <;> norm_num at * <;> omega⟩

/--
id: F4284
from: [I0627, F4181]
keywords: [signed byte, half projection, threshold range, displacement cap]

Size an honest high digit with the same constants as the lift.
-/
theorem digits (d L q J j c : ℤ) (grid : d=1 ∨ d=2) (hl : |L| ≤ 4000000)
    (hq : 0 ≤ q ∧ q ≤ 106496) (hj : |J| ≤ d*6963200)
    (hc : 0 ≤ c ∧ c < 2*d) (even : J=2*d*j+c) :
    let z := L-q-j
    (-128 ≤ z/65536 ∧ z/65536 < 128 ∧
    0 ≤ z%65536 ∧ z%65536 < 65536 ∧ z%65536+(z/65536)*65536=z) := by
  apply TiedScale.digits
  rw [abs_le] at hl hj
  rw [abs_lt]
  rcases grid with rfl|rfl <;> norm_num at * <;> omega

def center (w : Vec n) (i : Fin n) := 4*(w i/2)+1

/--
id: F4285
from: [I0627, E04480]
keywords: [centered quotient, signed parity, two bit correction, residual energy]

Twice the signed weight differs from the quarter-unit row by
exactly one in either direction. One residue works for all rows.
-/
theorem centered (w c : Vec n) :
    (∀ i, 2*w i-center w i=2*(w i%2)-1) ∧
    energy (fun i => 2*w i-center w i) = n ∧
    ∃ j : ℤ, dot (center w) c=4*j+((∑ i, c i)%4) := by
  refine ⟨fun i => by unfold center; omega,?_,?_⟩
  · have h (i : Fin n) : (2*w i-center w i)^2=1 := by
      unfold center
      rcases (show 2*w i-(4*(w i/2)+1)=1 ∨ 2*w i-(4*(w i/2)+1) = -1 by omega) with a|a <;>
        rw [a] <;> decide
    simp [energy,h]
  · let q : Vec n := fun i => w i/2
    refine ⟨dot q c+(∑ i, c i)/4,?_⟩
    have eq : dot (center w) c=4*dot q c + ∑ i, c i := by
      unfold dot
      rw [mul_sum,← sum_add_distrib]
      exact sum_congr rfl fun i _ => by dsimp [q,center];ring
    omega

/--
id: F4286
from: [I0627, F4179, F4283, F4284]
keywords: [coarse grid, threshold cap, signed projection, admissible dimensions]

A single sufficient set of bounds applies to all the tested widths.
A lower ceiling in the specified interval needs no larger digit.
-/
theorem caps (a c : Vec n) (d s e m D B T u L : ℤ)
    (kd : d=1 ∨ d=2) (hs : 0 < s)
    (he : 0 ≤ e ∧ e ≤ 26) (hm : 0 ≤ m ∧ m ≤ 1024)
    (hd : 0 ≤ D ∧ D ≤ 128) (hb : 0 ≤ B ∧ B ≤ 4096)
    (hr : 0 ≤ u ∧ u < 2*d) (ht : |T| ≤ 7000000*s)
    (ha : energy a ≤ (d*6800)^2) (hc : energy c ≤ m^2)
    (h : let F := (d*T-s*(m*D+u))/(2*d*s)
         min F 0 ≤ L ∧ L ≤ F) :
    |L| ≤ 4000000 ∧ 0 ≤ e*B ∧ e*B ≤ 106496 ∧ |dot a c| ≤ d*6963200 := by
  have pos : 0 < d := by omega
  have scale : 0 < 2*d*s := by positivity
  have db := TiedScale.ball a c _ _ (by positivity : 0 ≤ d*6800) hm.1 ha hc
  have b := mul_le_mul hm.2 hd.2 hd.1 (by decide : (0:ℤ) ≤ 1024)
  have r := mul_le_mul he.2 hb.2 hb.1 (by decide : (0:ℤ) ≤ 26)
  refine ⟨?_,mul_nonneg he.1 hb.1,r,db.trans ?_⟩
  · rw [abs_le] at ht ⊢
    dsimp only at h
    have lo : -4000000 ≤ (d*T-s*(m*D+u))/(2*d*s) := by
      rw [Int.le_ediv_iff_mul_le scale]
      have v := mul_le_mul_of_nonneg_left (show m*D+u ≤ 131075 by omega) hs.le
      rcases kd with rfl|rfl <;> linarith only [v,hs,ht.1]
    have hi : (d*T-s*(m*D+u))/(2*d*s) < 4000001 := by
      rw [Int.ediv_lt_iff_lt_mul scale]
      have v := mul_nonneg hs.le (add_nonneg (mul_nonneg hm.1 hd.1) hr.1)
      rcases kd with rfl|rfl <;> linarith only [v,hs,ht.2]
    omega
  · linarith only [mul_le_mul_of_nonneg_left hm.2 pos.le]

end Akita.ShortQuotient
