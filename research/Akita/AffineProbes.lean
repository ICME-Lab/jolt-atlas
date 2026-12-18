import Akita.SupportRank
import Akita.SharedDivisor

/-! I0702. Lower bounds for arbitrary fixed functions of one
integer address over a field of characteristic different from two. -/
namespace Akita.AffineProbes
open Finset
open SharedDivisor (low)

variable {S K : Type} [Field K] [Fintype S]
variable {B : ℤ} {T : S → ℤ → K}

def reads (B : ℤ) (T : S → ℤ → K) (f : ℤ → ℤ) : Prop :=
  ∃ c d : K, ∃ a : S → K, ∀ x, low B x →
    (f x : K)=c+d*x+∑ i, a i*T i x

/--
id: F5063
from: [I0310, I0569, I0702, F2181, E04981, E04984]
keywords: [free address, affine dictionary, constant function, linear coefficients]

The address does not consume a fixed return.
-/
theorem address (B : ℤ) (T : S → ℤ → K) : reads B T id :=
  ⟨0,1,fun _ => 0,fun x _ => by simp⟩

/--
id: F5064
from: [I0310, I0569, I0702, F2181, E04981, E04984]
keywords: [linear combination, integer coefficients, fixed functions, available reads]

Any integer combination of two supported reads is supported
by the same dictionary, including when their constants differ.
-/
theorem mix {f g : ℤ → ℤ} (r s : ℤ) (hf : reads B T f) (hg : reads B T g) :
    reads B T (fun x => r*f x+s*g x) := by
  obtain ⟨c,d,a,u⟩ := hf
  obtain ⟨e,j,b,v⟩ := hg
  refine ⟨r*c+s*e,r*d+s*j,fun i => r*a i+s*b i,fun x hx => ?_⟩
  simp only [Int.cast_add,Int.cast_mul,u x hx,v x hx,add_mul,mul_assoc,sum_add_distrib,
    ← mul_sum]
  ring

/--
id: F5065
from: [I0310, I0569, I0702, F2181, F3836, E04981, E04984]
keywords: [affine probes, triangular certificate, shared functions, address subtraction]

Anchor at zero to cancel every constant before applying the
triangular test. The dictionary itself need not have any regularity.
-/
theorem lower {n : ℕ} (f : Fin n → ℤ → ℤ) (p : Fin n → ℤ) (d : Fin n → ℕ)
    (two : (2:K)≠0) (zero : low B 0) (inside : ∀ i, low B (p i))
    (diag : ∀ i, f i (p i)-f i 0=2^d i)
    (tri : ∀ i j, j < i → f i (p j)=f i 0)
    (ok : ∀ i, reads B T (f i)) : n≤Fintype.card S+1 := by
  unfold reads at ok
  choose c a b expr using ok
  let L : Fin n → Option S → K := fun i k => Option.elim k (a i) (b i)
  let R : Option S → Fin n → K :=
    fun k j => Option.elim k (p j:K) (fun s => T s (p j)-T s 0)
  have row (i j : Fin n) :
      ∑ s, L i s*R s j=((f i (p j)-f i 0:ℤ):K) := by
    rw [Int.cast_sub,expr i _ (inside j),expr i _ zero,Fintype.sum_option]
    simp only [L,R,Option.elim,mul_sub,sum_sub_distrib,Int.cast_zero,mul_zero]
    ring
  rw [← Fintype.card_option]
  refine SupportRank.triangle L R (fun i => ?_) (fun i j h => ?_)
  · rw [row,diag,Int.cast_pow,Int.cast_ofNat]
    exact pow_ne_zero _ two
  · rw [row,tri i j h,sub_self,Int.cast_zero]

end Akita.AffineProbes
