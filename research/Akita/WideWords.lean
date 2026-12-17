import Akita.CountPlanes
import Akita.LowerCeiling

/-! I0634. A wide virtual displacement and short physical words.
The compared inputs must be fixed before both affine trials. -/
namespace Akita.WideWords
open Finset DummyProduct DummyDigits Suffix SquaredRadius
open WideDirection (Z)
noncomputable section
variable {F : Type*} [Field F] {n : ℕ}

def tagged (κ : F) (j : Bool) (x : ℤ) := (x:F) + if j then κ else 0
def allowed (κ : F) (B : ℤ) (v : F) :=
  ∃ (j : Bool) (x : ℤ), (0 ≤ x ∧ x < if j then B else 65536) ∧ v=tagged κ j x

/--
id: F4311
from: [I0634, I0321, E04515]
keywords: [virtual word, typed range, non-base mark, prime subfield]

A malicious unmarked word may be any integer residue. Separating
the alphabets precedes lifting that residue as an integer.
-/
theorem separate (κ : F) (out : ∀ k : ℤ, (k:F) ≠ κ)
    (j b : Bool) (x y : ℤ) (h : tagged κ j x=tagged κ b y) :
    j=b ∧ (x:F)=(y:F) := by
  cases j <;> cases b <;> simp [tagged] at h ⊢
  · exact h
  · exfalso
    apply out (x-y)
    push_cast
    rw [h]
    ring
  · exfalso
    apply out (y-x)
    push_cast
    rw [← h]
    ring
  · exact h

/--
id: F4312
from: [I0634, F2450, F4311]
keywords: [typed alphabet, mixed histogram, two affine trials, fixed bad occurrence]

Even if the full histogram is dishonest, one out-of-alphabet
occurrence fixed before both draws forces the old bad-table event.
-/
theorem risk [Fintype F] [DecidableEq F] (κ : F) (B : ℤ)
    (out : ∀ k : ℤ, (k:F) ≠ κ)
    (s : Bag F) (k : Multiset F) (d : ℕ) (cap : s.card=k.card+d)
    (table : ∀ v ∈ s, allowed κ B v.1)
    (j : Bool) (x : ℤ) (seen : tagged κ j x ∈ k)
    (bad : ∀ y : ℤ, 0 ≤ y → y < (if j then B else 65536) → (x:F) ≠ (y:F))
    (t : Finset (Draw F × Draw F))
    (ok : ∀ r ∈ t, test (encoded s) r.1=test (actual k d) r.1 ∧
      test (encoded s) r.2=test (actual k d) r.2) :
    bound (Q F*Q F) (s.card*s.card) t := by
  apply DummyDigits.risk s k d cap _ t ok
  right
  intro eq
  rw [← eq,kept] at seen
  obtain ⟨v,hv,h⟩ := Multiset.mem_map.mp seen
  obtain ⟨b,y,hy,e⟩ := table v (Multiset.mem_filter.mp hv).1
  obtain ⟨rfl,z⟩ := separate κ out j b x y (h.symm.trans e)
  exact bad y hy.1 hy.2 z

/--
id: F4313
from: [I0634, F4274]
keywords: [wide histogram, affine trial, count terminal, relative pole]

Adding a constant mark to the whole table retains the two-term
separation in the old count terminal.
-/
theorem table (z w u v t a b f h c κ : F) :
    let U := (1-t)*u+t*v
    let Z := (1-t)*z+t*w
    let i := f+1024*h+κ
    a*b*((1-t)*DummyDigits.cell z u i c+t*DummyDigits.cell w v i c-(Z-U)) =
      c*((a*(U-κ-1024*h))*b-a*(b*f)) := by
  dsimp only
  have y := CountPlanes.terminal z w u v t a b (f+κ) h c
  dsimp only at y
  unfold DummyDigits.cell at *
  linear_combination y

/--
id: F4314
from: [I0634, F4311]
keywords: [marker, occurrence terminal, translated pole, vocabulary tiles]

Translate the pole inside each tile. The marker coefficient at
the terminal depends only on the addresses and equality point.
-/
theorem terminal {I : Type*} (s : Finset I) (z κ : F) (j w a : I → F) :
    (∀ i, z-(a i+j i*κ) = (z-j i*κ)-a i) ∧
    ∑ i ∈ s, w i*(a i+j i*κ) =
       (∑ i ∈ s, w i*a i)+(∑ i ∈ s, w i*j i)*κ := by
  constructor
  · intro i
    ring
  · rw [sum_mul,←sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring

/--
id: F4315
from: [I0634, F4268, F4275, F4312]
keywords: [virtual word, trace capacity, mixed histogram, dummy degree, conditional comparison]

At full height the separate wide table fits in the current
trace and retains a 151-bit isolated two-trial margin.
-/
theorem price (h : ℕ) (lo : 17 ≤ h) (hi : h ≤ 20) :
    let D := (65536+2^h)*(2^32-1)
    let Q := ((2:ℕ)^64-59)^2
    2^h*32 = 2^20*2^(h-15) ∧ 472+2^(h-15) ≤ 512 ∧
    960*2^20 ≤ D ∧ D^2 < Q ∧ 2^151*D^2 < Q^2 := by
  interval_cases h <;> decide

/--
id: F4316
from: [I0634, F4177, E04516]
keywords: [variable radius, tied query, step selection, wide displacement]

A per-step cap retains the honest radius. A bounds the true
input, a can be a smaller ceiling for its norm.
-/
theorem room (A a s M e : ℤ) (ha : 0 ≤ a ∧ a ≤ A)
    (hs : 1 ≤ s ∧ s ≤ 2097152) (hA : A ≤ 2^29)
    (he : 0 ≤ e ∧ e ≤ 26) (fit : a ≤ s*(M-e)) :
    let m := min M ((2^32-1-A)/s)
    e ≤ m ∧ a ≤ s*(m-e) ∧ A+s*m ≤ 2^32-1 := by
  let v := (2^32-1-A)/s
  have pos : 0 < s := hs.1
  have le : v*s ≤ 2^32-1-A := (Int.le_ediv_iff_mul_le pos).mp le_rfl
  have up : 2^32-1-A < (v+1)*s := (Int.ediv_lt_iff_lt_mul pos).mp (by unfold v;omega)
  have b : a ≤ s*(v-e) := by
    have k := mul_le_mul hs.2 he.2 he.1 (by decide)
    linarith only [ha.2,hA,up,k,hs.2]
  have h : a ≤ s*(min M v-e) := by
    rcases le_total M v with h|h
    · rw [min_eq_left h]
      exact fit
    · rw [min_eq_right h]
      exact b
  have ee := sub_nonneg.mp (nonneg_of_mul_nonneg_right (ha.1.trans h) pos)
  refine ⟨ee,h,?_⟩
  have last := mul_le_mul_of_nonneg_left (min_le_right M v) pos.le
  change A+s*min M v ≤ _
  linarith only [le,last]

/--
id: F4317
from: [I0634, F4100, F4176, F4178]
keywords: [wide query, field lift, coarse energy, signed word, short distance]

The first lift permits the entire signed word. The second needs
the tested upper bound on the input plus scaled coarse radius.
-/
theorem recover (y c : Vec n) (A M N D s : ℤ) (width : n ≤ 2560)
    (short : ∀ i, |c i| ≤ 32768)
    (hA : 0 ≤ A) (hM : 0 ≤ M ∧ M ≤ 32767) (hs : 0 < s)
    (bound : energy y ≤ A^2) (fit : A+s*M ≤ 2^32-1)
    (hn : 0 ≤ N ∧ N ≤ M^2) (hd : 0 ≤ D ∧ D < RoundTie.P)
    (cn : (energy c : Z) = N) (cd : (energy (err y c s) : Z) = D) :
    energy c = N ∧ energy (err y c s) = D := by
  have top : N ≤ 2^32 := hn.2.trans
    ((pow_le_pow_left₀ hM.1 hM.2 2).trans (by decide))
  have norm := (WideDirection.norm c N width (fun i => (short i).trans (by decide))
    ⟨hn.1,top⟩ cn).1
  have u : energy (fun i => -(s*c i)) ≤ (s*M)^2 := by
    have lift : energy (fun i => -(s*c i)) = s^2*energy c := by
      simp only [energy,neg_sq,mul_pow,mul_sum]
    rw [lift,norm,mul_pow]
    exact mul_le_mul_of_nonneg_left hn.2 (sq_nonneg _)
  have upper := TiedScale.add y _ _ _ hA (mul_nonneg hs.le hM.1) bound u
  have topd : energy (err y c s) < RoundTie.P := by
    have H := pow_le_pow_left₀ (add_nonneg hA (mul_nonneg hs.le hM.1)) fit 2
    have h := (upper.trans H).trans_lt (by decide : ((2:ℤ)^32-1)^2 < RoundTie.P)
    simpa only [err,sub_eq_add_neg] using h
  have low : 0 ≤ energy (err y c s) := sum_nonneg fun _ _ => sq_nonneg _
  have div := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ RoundTie.P).mp cd
  exact ⟨norm,(sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs div (by omega))).symm⟩

/--
id: F4318
from: [I0634, F4180, F4203]
keywords: [wide displacement, byte capacity, one-sided ceiling, coarse vocabulary]

Shift the public ceiling and replace the low word by any
positive base. The leading byte uses ordinary floor division.
-/
theorem shifted (a U s M R e r w b L B : ℤ)
    (hu : 0 < U) (hs : 0 < s) (hb : U ≤ b*s)
    (hr : 0 ≤ r ∧ r ≤ R) (he : 0 ≤ e)
    (leader : |a| ≤ (R*(M+e))*s) (candidate : |w| ≤ R*M)
    (base : 0 < B) (room : 2*R*(M+e)+b < 128*B)
    (h : let F := (PolicyPrefix.round U a*U-U/2-1)/s; min F 0 ≤ L ∧ L ≤ F) :
    let x := L-e*r-w
    (-128 ≤ x/B ∧ x/B < 128 ∧
      0 ≤ x%B ∧ x%B < B ∧ x%B+(x/B)*B=x) := by
  have std := (TiedScale.slack a U s M R e r w b hu hs hb hr he leader candidate).trans_lt room
  have r0 := hr.1.trans hr.2
  have bb := nonneg_of_mul_nonneg_left (hu.le.trans hb) hs
  have x := (abs_le.mp candidate).2
  have z : e*r+w < 128*B := by
    have y := mul_le_mul_of_nonneg_left hr.2 he
    linarith only [x,y,room,bb,mul_nonneg r0 he,(abs_nonneg _).trans candidate]
  rw [abs_lt] at std
  dsimp only at h ⊢
  refine ⟨(Int.le_ediv_iff_mul_le base).mpr ?_,(Int.ediv_lt_iff_lt_mul base).mpr ?_,
    Int.emod_nonneg _ base.ne',Int.emod_lt_of_pos _ base,?_⟩
  · omega
  · omega
  · rw [mul_comm (_/B),Int.emod_add_mul_ediv]

/--
id: F4319
from: [I0634, F0058, F4311, F4318]
keywords: [field lift, signed overflow, wide interval, virtual slack]

After type recovery the verified low residue and one public
high byte force the displacement over the integers.
-/
theorem lift (B L q V lo hi : ℤ) (hb : 0 < B ∧ B ≤ 2^20)
    (hl : |L| ≤ 2^31) (hq : 0 ≤ q ∧ q ≤ 180000) (hv : |V| ≤ 2^28)
    (w : 0 ≤ lo ∧ lo < B) (d : -128 ≤ hi ∧ hi < 128)
    (eq : ((L-q-V-hi*B:ℤ):Z)=(lo:Z)) : L-q-V=hi*B+lo := by
  have mx := mul_le_mul (show |hi| ≤ 128 by rw [abs_le];omega)
    hb.2 hb.1.le (by decide)
  rw [← abs_of_pos hb.1, ← abs_mul,abs_le] at mx
  have u := Parity.no_wrap (M:=2^32) (p:=RoundTie.P)
    (a:=L-q-V-hi*B) (b:=lo) (by rw [abs_le] at hl hv ⊢;omega)
    (by rw [abs_le];omega) (by decide) eq
  omega

end
end Akita.WideWords
