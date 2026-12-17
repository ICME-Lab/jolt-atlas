import Akita.DirectionKey
import Akita.FeedbackCover

/-! I0545. One fixed product dictionary at every divisor width.
The number of extra ordinary digits may vary by row. -/
namespace Akita.DirectionCover
open SharedDivisor RadiusCrossing Finset
noncomputable section

/--
id: F3668
from: [I0545, F3605, F3606, E03829, E03830, E03831]
keywords: [translated banks, lower cutoff, interval stride, variable divisor]

Extend the cover to M larger than B+1 by imposing the lower
cutoff guaranteed after adding the minimum number of full words.
-/
theorem bands (B M D : ℤ) (hb : 0 < B) (hm : 2 ≤ M)
    (hd : B ≤ D ∧ D ≤ 2*M*B) (lower : M ≤ B+1 ∨ 2*M < D) :
    ∃ C T, 0 ≤ C ∧ C ≤ B ∧ 0 ≤ T ∧ T ≤ B+(M-1)*C ∧
      ∀ x, (∃ u v, low M u ∧ low 2 v ∧ low B (x-C*u-T*v)) ↔ low D x := by
  rcases lower with h|h
  · exact FeedbackCover.every B M D ⟨hm,h⟩ hd
  by_cases small : M ≤ B+1
  · exact FeedbackCover.every B M D ⟨hm,small⟩ hd
  have useCT (C T : ℤ) (hc : 0 ≤ C ∧ C ≤ B)
      (ht : 0 ≤ T ∧ T ≤ B+(M-1)*C) (e : B+(M-1)*C+T=D) :
      ∀ x, (∃ u v, low M u ∧ low 2 v ∧ low B (x-C*u-T*v)) ↔ low D x :=
    fun x => by rw [FeedbackCover.two B M C T _ (by omega) hc ht,e]
  by_cases full : M*B ≤ D
  · have t : 0 ≤ D-M*B ∧ D-M*B ≤ B+(M-1)*B := by
      constructor <;> linarith [hd.2]
    exact ⟨B,_,hb.le,le_rfl,t.1,t.2,useCT _ _ ⟨hb.le,le_rfl⟩ t (by ring)⟩
  let C := (D-B)/(M-1)
  let T := (D-B)%(M-1)
  have pos : 0 < M-1 := by omega
  have eq : B+(M-1)*C+T=D := by
    have := Int.emod_add_mul_ediv (D-B) (M-1)
    unfold C T
    omega
  have t : 0 ≤ T ∧ T < M-1 :=
    ⟨Int.emod_nonneg _ pos.ne',Int.emod_lt_of_pos _ pos⟩
  have c : 1 ≤ C ∧ C ≤ B := by
    constructor
    · exact (Int.le_ediv_iff_mul_le pos).mpr (by omega)
    · exact (le_of_lt ((Int.ediv_lt_iff_lt_mul pos).mpr (by linarith)))
  have r : T ≤ B+(M-1)*C := by
    have w := mul_le_mul_of_nonneg_left c.1 pos.le
    linarith [t.2]
  exact ⟨C,T,by omega,c.2,t.1,r,useCT _ _ ⟨by omega,c.2⟩ ⟨t.1,r⟩ eq⟩

/--
id: F3669
from: [I0545, E03829]
keywords: [Euclidean division, upper digit, Cartesian support]

A small digit and a block of additional words are one longer interval.
-/
theorem split (m N x : ℤ) (hm : 0 < m) :
    low (m*N) x ↔ ∃ u z, low m u ∧ low N z ∧ x=u+m*z := by
  unfold low
  constructor
  · rintro ⟨a,b⟩
    exact ⟨x%m,x/m,⟨Int.emod_nonneg _ hm.ne',Int.emod_lt_of_pos _ hm⟩,
      ⟨Int.ediv_nonneg a hm.le,(Int.ediv_lt_iff_lt_mul hm).mpr (by rwa [mul_comm])⟩,
      (Int.emod_add_mul_ediv _ _).symm⟩
  · rintro ⟨u,z,⟨hu,lu⟩,⟨hz,lz⟩,rfl⟩
    have b := mul_le_mul_of_nonneg_left (show z+1 ≤ N by omega) hm.le
    exact ⟨add_nonneg hu (mul_nonneg hm.le hz),by linarith⟩

/--
id: F3670
from: [I0545, F3039, F3662, F3668, F3669, E03821, E03831]
keywords: [exact refinement, fixed dictionary, coarse direction, signed nearest, residual interval]

The same dictionary for u, v and J works on both sides of every
word boundary. N is one for no additional digit or a power of B.
-/
theorem rounds (B m N d r : ℤ) (hb : 0 < B) (hm : 2 ≤ m ∧ m ≤ B)
    (hn : 1 ≤ N) (hr : 0 < r) (hd : B ≤ d ∧ d ≤ 2*(m*N)*B)
    (minimal : N=1 ∨ 2*(m*N) < d) :
    ∃ C T, 0 ≤ C ∧ C ≤ B ∧ 0 ≤ T ∧ T ≤ B+(m*N-1)*C ∧
      ∀ x a j : ℤ, (rn x d=r*a+j ∧ rn (r*a+j) r=a) ↔
        ∃ u v z, (low m u ∧ low 2 v ∧ -r ≤ 2*j ∧ 2*j < r) ∧ low N z ∧
          low B (x+d/2-d*(r*a+j)-C*(u+m*z)-T*v) := by
  have size : 2 ≤ m*N := by nlinarith [hm.1]
  have h : m*N ≤ B+1 ∨ 2*(m*N)<d := by
    rcases minimal with e|e
    · rw [e,mul_one];omega
    · exact .inr e
  obtain ⟨C,T,hc,c,ht,t,ok⟩ := bands B (m*N) d hb size hd h
  refine ⟨C,T,hc,c,ht,t,fun x a j => ?_⟩
  have test : rn x d=r*a+j ↔ low d (x+d/2-d*(r*a+j)) := by
    rw [nearest _ _ _ (hb.trans_le hd.1)]
    unfold low
    omega
  rw [test,← ok,nearest _ _ _ hr]
  constructor
  · rintro ⟨⟨y,v,hy,hv,l⟩,q⟩
    obtain ⟨u,z,hu,hz,rfl⟩ := (split m N y (by omega)).mp hy
    exact ⟨u,v,z,⟨hu,hv,by omega⟩,hz,l⟩
  · rintro ⟨u,v,z,⟨hu,hv,q⟩,hz,l⟩
    exact ⟨⟨u+m*z,v,(split m N _ (by omega)).mpr ⟨u,z,hu,hz,rfl⟩,hv,l⟩,by omega⟩

/--
id: F3671
from: [I0545, F3039, E03832]
keywords: [independent digits, remainder, coarse direction, adversarial inputs]

At fixed zero coarse code, every refinement and every remainder
already occur for some integer numerator.
-/
theorem attain (r d i t : ℤ) (hr : 0 < r) (hd : 0 < d)
    (hi : low r i) (ht : low d t) :
    let j := i-r/2
    ∃ x, rn x d=j ∧ rn j r=0 ∧ x+d/2-d*j=t := by
  dsimp only
  refine ⟨d*(i-r/2)+t-d/2,?_,?_,by ring⟩
  · rw [nearest _ _ _ hd]
    unfold low at ht
    omega
  · rw [nearest _ _ _ hr]
    unfold low at hi
    omega

/--
id: F3672
from: [I0545, F3671, E03832]
keywords: [counting bound, range words, deterministic decoder, orthogonal choices]

If range words alone identify the pair then their Cartesian capacity
must cover all possible pairs. Other side information is excluded.
-/
theorem capacity {d r B q : ℕ}
    (encode : Fin d × Fin r → (Fin q → Fin B))
    (decode : (Fin q → Fin B) → Fin d × Fin r) (left : Function.LeftInverse decode encode) :
    d*r ≤ B^q := by
  simpa [Fintype.card_fun] using Fintype.card_le_of_injective encode left.injective

/--
id: F3673
from: [I0545, F3670, F3672, E03831, E03832]
keywords: [minimal extra width, counting limit, range support, digit budget]

The least p with d≤2m B^(p+1) uses exactly p+2 words,
and the preceding word count fails the capacity bound.
-/
theorem budget (d r B m p : ℕ) (hr : 2 ≤ r) (hb : 0 < B) (width : 2*m*r=B)
    (hd : B ≤ d ∧ d ≤ 2*(m*B^p)*B) (hp : p=0 ∨ 2*(m*B^p)<d) :
    B^(p+1)<d*r ∧ d*r ≤ B^(p+2) := by
  have key : 2*(m*B^p)*r = B^(p+1) := by
    rw [pow_succ,← width]
    ring
  constructor
  · rcases hp with h|h
    · subst p
      simp only [zero_add,pow_one]
      nlinarith [hd.1]
    rw [←key]
    exact Nat.mul_lt_mul_of_pos_right h (by omega)
  · calc
      _ ≤ 2*(m*B^p)*B*r := Nat.mul_le_mul_right r hd.2
      _ = (2*(m*B^p)*r)*B := by ring
      _ = _ := by rw [key,show p+2=p+1+1 by omega,pow_succ B (p+1)]

/--
id: F3674
from: [I0545, F3548, F3549, E03832]
keywords: [root certificate, six bits, centered coordinates, packed key]

Four six-bit planes at the stated response cap and multiplier mass
meet the common-unit radix conditions.
-/
theorem room : let B : ℤ := 32767+62*32
    B<65536 ∧ ∑ i : Fin 4, 65536^i.val * B < (WeakCheckpoint.P:ℤ) := by
  norm_num [Fin.sum_univ_succ,WeakCheckpoint.P]

end
end Akita.DirectionCover
