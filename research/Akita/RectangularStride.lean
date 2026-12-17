import Akita.DirectionCover

/-! I0548. Two short strides and an exact cap on the biased remainder. -/
namespace Akita.RectangularStride
open SharedDivisor RadiusCrossing Finset WeakCheckpoint PackedDivision
noncomputable section
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

/--
id: F3687
from: [I0548, F1749, F3605, E03844]
keywords: [interval image, affine stride, overlap, product alphabet]

The image formula also covers a zero stride.
-/
theorem bank (B m C x : ℤ) (hm : 1 ≤ m) (hc : 0 ≤ C ∧ C ≤ B) :
    (∃ i, low m i ∧ low B (x-C*i)) ↔ low (B+(m-1)*C) x := by
  by_cases z : C=0
  · simp only [z,zero_mul,mul_zero,sub_zero,add_zero]
    exact ⟨fun ⟨_,_,h⟩ => h,fun h => ⟨0,⟨le_rfl,hm⟩,h⟩⟩
  rw [mul_comm (m-1),← IntervalStride.image B (m-1) C x (by omega) ⟨by omega,hc.2⟩]
  unfold IntervalStride.enc low
  exact ⟨fun ⟨i,⟨a,b⟩,w⟩ => ⟨i,a,by omega,w⟩,fun ⟨i,a,b,w⟩ => ⟨i,⟨a,by omega⟩,w⟩⟩

/--
id: F3688
from: [I0548, F3668, E03845, E03846]
keywords: [lower bands, base interval, full words, clipped stride]

Adjust the stride of the extra full words so that a fixed pair of
shorter digits can cover all lower bands without rescaling the input.
-/
theorem width (b N d : ℤ) (hb : 2 ≤ b)
    (min : N=1 ∨ (65536 ≤ N ∧ 4*N < d))
    (hd : 131072 ≤ d ∧ d ≤ b*(65536*N)) :
    ∃ e, 0 ≤ e ∧ e ≤ 65536 ∧
      65536+(N-1)*e+65536 ≤ d ∧ d ≤ b*(65536+(N-1)*e) := by
  by_cases h : 65536*(N+1) ≤ d
  · exact ⟨65536,by decide,le_rfl,by omega,by
      rw [show 65536+(N-1)*65536 = 65536*N by ring]
      exact hd.2⟩
  have l : 65536 ≤ N ∧ 4*N < d := min.resolve_left (by omega)
  let e := (d-131072)/(N-1)
  have p : 0 < N-1 := by omega
  have q : (N-1)*e = d-131072-(d-131072)%(N-1) := by
    unfold e
    rw [Int.emod_def]
    ring
  have r := Int.emod_lt_of_pos (d-131072) p
  have s := Int.emod_nonneg (d-131072) p.ne'
  refine ⟨e,Int.ediv_nonneg (by omega) p.le,?_,by omega,?_⟩
  · apply le_of_lt
    exact (Int.ediv_lt_iff_lt_mul p).mpr (by omega)
  apply le_trans (b := 2*(65536+(N-1)*e)) (by omega)
  exact mul_le_mul_of_nonneg_right hb (by omega)

/--
id: F3689
from: [I0548, F3688, E03844, E03845, E03846]
keywords: [coprime increments, rectangular cover, Euclidean division, bounded stride]

The 31 and 63 increments solve both overlaps and the prescribed width.
-/
theorem strides (W d : ℤ) (hw : 65536 ≤ W)
    (hd : W+65536 ≤ d ∧ d ≤ 1024*W) :
    ∃ C T, 0 ≤ C ∧ C ≤ W ∧ 0 ≤ T ∧ T ≤ W+31*C ∧ W+31*C+63*T=d := by
  by_cases h : d ≤ 32*W
  · exact ⟨(d-W)/31-2*((d-W)%31),(d-W)%31,by omega,by omega,by omega,by omega,by omega⟩
  · exact ⟨W-(2*(d-32*W))%63,(d-32*W)-31*((2*(d-32*W))/63),
        by omega,by omega,by omega,by omega,by omega⟩

/--
id: F3690
from: [I0548, F3687, F3688, F3689, E03844, E03846]
keywords: [fixed rectangle, ordinary ladder, exact cover, mixed radix]

The same 32 by 64 dictionary handles the original top band and
all lower widths at least twice the low alphabet.
-/
theorem rectangle (N d : ℤ) (hn : 1 ≤ N) (min : N=1 ∨ (65536 ≤ N ∧ 4*N < d))
    (hd : (131072 ≤ d ∧ d ≤ 1024*(65536*N)) ∨
      ∃ c : ℤ, 1 ≤ c ∧ c ≤ 65536 ∧ d=65536+(2048*N-1)*c) :
    ∃ e C T, 0 ≤ e ∧ e ≤ 65536 ∧ 0 ≤ C ∧ 0 ≤ T ∧
      ∀ x, (∃ k i z, low 64 k ∧ low 32 i ∧ low N z ∧
        low 65536 (x-T*k-C*i-e*z)) ↔ low d x := by
  have step (e C T : ℤ) (he : 0 ≤ e ∧ e ≤ 65536)
      (hc : 0 ≤ C ∧ C ≤ 65536+(N-1)*e)
      (ht : 0 ≤ T ∧ T ≤ 65536+(N-1)*e+31*C)
      (eq : 65536+(N-1)*e+31*C+63*T=d) :
      ∀ x, (∃ k i z, low 64 k ∧ low 32 i ∧ low N z ∧
        low 65536 (x-T*k-C*i-e*z)) ↔ low d x := by
    intro x
    have v := bank _ 64 _ x (by decide) ht
    rw [show (64:ℤ)-1=63 by decide] at v
    rw [←eq,← v]
    refine exists_congr fun k => ?_
    have u := bank _ 32 _ (x-T*k) (by decide) hc
    rw [show (32:ℤ)-1=31 by decide] at u
    rw [← u]
    simp only [exists_and_left,← bank _ N _ _ hn he]
  rcases hd with h|⟨c,cp,cb,eq⟩
  · obtain ⟨e,h₀,h₁,a,b⟩ := width 1024 N d (by decide) min h
    have w : 65536 ≤ 65536+(N-1)*e := by nlinarith
    obtain ⟨C,T,c,u,t,v,r⟩ := strides _ d w ⟨a,b⟩
    exact ⟨e,C,T,h₀,h₁,c,t,step _ _ _ ⟨h₀,h₁⟩ ⟨c,u⟩ ⟨t,v⟩ r⟩
  · have u : 0 ≤ N*c := by nlinarith
    refine ⟨c,N*c,32*(N*c),by omega,cb,u,by omega,
      step _ _ _ ⟨by omega,cb⟩ ⟨u,?_⟩ ⟨by omega,?_⟩ ?_⟩
    · linarith
    · linarith
    · rw [eq]
      ring

/--
id: F3691
from: [I0548, F3687, E03848, E03849]
keywords: [binary slice, tiny divisor, affine digit, virtual source]

The tiny interval uses a line through the same rectangle.
-/
theorem tiny (d x : ℤ) (hd : 65536 ≤ d ∧ d ≤ 131072) :
    (∃ u, -32 ≤ u ∧ u < 32 ∧ -16 ≤ 16*u-16 ∧ 16*u-16 < 16 ∧
        low 65536 (x-(d-65536)*u)) ↔ low d x := by
  have h := bank 65536 2 (d-65536) x (by decide) ⟨by omega,by omega⟩
  rw [show 65536+(2-1)*(d-65536)=d by omega] at h
  rw [← h]
  unfold low
  exact exists_congr fun u => by omega

/--
id: F3692
from: [I0548, F3039, F3670, F3690, F3691, E03846, E03848]
keywords: [biased residual, two nearest rules, centered refinement, signed input]

Any exact residual cover combines with the signed digit in the same
tuple to certify the full direction and the coarse one.
-/
theorem refinePair (x d a r j : ℤ) (hd : 0 < d) (hr : 0 < r)
    (ok : ℤ → Prop) (cover : ∀ y, ok y ↔ low d y) :
    (ok (x+d/2-d*(r*a+j)) ∧ -r ≤ 2*j ∧ 2*j < r) ↔
      rn x d = r*a+j ∧ rn (r*a+j) r = a := by
  rw [cover,nearest _ _ _ hd,nearest _ _ _ hr]
  unfold low
  rw [mul_comm r a]
  omega

variable {n : ℕ}

private theorem linear (a b c : Fin n → ℤ)
    (eq : ∀ i, (c i:F)=16*(a i:F)-(b i:F)) :
    WeakDivision.image P c = 16*WeakDivision.image P a - WeakDivision.image P b := by
  simp only [WeakDivision.image,OrbitProjection.side,eq,map_sum,map_sub,map_mul,map_ofNat,
    mul_sum,←sum_sub_distrib,sub_mul,mul_assoc]

/--
id: F3693
from: [I0548, I0527, F3236, F3237, F3545, F3691, E03849]
keywords: [Akita, induced weak response, virtual binary slice, affine substitution]

With an entire aligned word, the extra centered coordinate inherits a
short multiplied discrepancy. No coordinate mask acts inside the product.
-/
theorem virtual [NeZero n] (v : Fin n → F) (a z r : Fin n → ℤ)
    (ha : ∑ i, |a i| ≤ 62) (hz : ∀ i, |z i| ≤ 32767)
    (hr : ∀ i, |r i| ≤ 16)
    (root : WeakDivision.image P a * pack v = WeakDivision.image P z) :
    WeakPairs.Scaled (WeakDivision.image P a) (fun i => 16*v i-16) r 526256 := by
  let b : Fin n → ℤ := fun _ => 16
  let y := fun i => 16*z i-conv a b i
  have nrm (i) : |y i| ≤ 16*32767+62*16 := by
    refine (abs_sub _ _).trans (add_le_add ?_ (cost a b 62 16 (by decide) ha (fun _ => by norm_num [b]) i))
    rw [abs_mul]
    have := hz i
    norm_num
    omega
  have h : pack (fun i => 16*v i-16) = 16*pack v-WeakDivision.image P b := by
    apply linear
    simp [WeakCheckpoint.repr,b]
  apply WeakPairs.scale _ a y r 62 (16*32767+62*16) 16 ha nrm hr (by decide)
  rw [linear z (conv a b) y (by simp [y]),multiply,h,←root]
  ring

/--
id: F3694
from: [I0548, F3548, F3693, E03849]
keywords: [radix room, three short digits, coefficient lift, weak discrepancy]

The virtual bound is sufficient even if applied to all three planes.
-/
theorem room : (526256:ℤ) < 1048576 ∧
    (∑ j : Fin 3, (1048576:ℤ)^j.val * 526256) < (P:ℤ) := by
  norm_num [Fin.sum_univ_succ,P]

end
end Akita.RectangularStride
