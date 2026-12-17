import Akita.DummyDigits

/-! I0626. A public upper multiset and a committed binary remainder. -/
namespace Akita.CountPlanes
open Finset DummyProduct DummyDigits Suffix
noncomputable section

/--
id: F4268
from: [I0626]
keywords: [binary counts, trace padding, early commitment, dummy degree]

At each padded height the selected digit planes fit inside the
existing commitment. N is the occurrence count, h the unscaled sum
of the public upper multiplicities. For 32 digits it must be zero.
-/
theorem fits (n b c N h : ℕ)
    (shape : (n,b,c,N) ∈ ([(16,8,32,2^24),(32,16,32,2^25),(64,32,32,2^26),
      (128,32,16,2^27),(256,32,8,2^28),(512,32,4,2^29),(1024,32,2,960*2^20)]
       : List (ℕ × ℕ × ℕ × ℕ)))
    (upper : 2^b*h ≤ N) (lower : N ≤ 65536*(2^b-1)+2^b*h) :
    1024*n*c=65536*b ∧ 470+c ≤ 512 ∧ h ≤ 65536 ∧ (b=32 → h=0) ∧
    (n=16 → 256 ≤ h) ∧ 65536*(2^b-1)+2^b*h < 2^48 := by
  simp only [List.mem_cons,List.not_mem_nil,or_false,Prod.mk.injEq] at shape
  rcases shape with s|s|s|s|s|s|s <;> obtain ⟨rfl,rfl,rfl,rfl⟩ := s <;>
    norm_num at upper lower ⊢ <;> omega

/--
id: F4269
from: [I0626, F4268]
keywords: [Euclidean division, high multiplicity, low capacity, histogram]

The honest split satisfies both public mass tests. The proof uses
the number of keys only in the upper bound on the low sum.
-/
theorem splitMass {I : Type*} (s : Finset I) (m : I → ℕ) (B : ℕ) (hb : 0 < B) :
    B*(∑ i ∈ s, m i/B) ≤ ∑ i ∈ s, m i ∧
    ∑ i ∈ s, m i ≤ s.card*(B-1)+B*(∑ i ∈ s, m i/B) := by
  rw [mul_sum]
  refine ⟨sum_le_sum fun i _ => Nat.mul_div_le (m i) B,?_⟩
  have h (i : I) : m i ≤ B-1+B*(m i/B) := by
    have := Nat.mod_add_div (m i) B
    have := Nat.mod_lt (m i) hb
    omega
  simpa [sum_add_distrib] using sum_le_sum (s:=s) fun i _ => h i

def mark (h : ℕ → ℕ) (i : ℕ) := i + ∑ j ∈ range (i+1), h j

/--
id: F4270
from: [I0626, F4268]
keywords: [unary counts, endpoint bitmap, prefix sum, canonical decoding]

The first mark encodes h at zero. Every subsequent gap counts the
zeros since the preceding mark. No extra sentinel is required.
-/
theorem endpoints (h : ℕ → ℕ) (mass : ∑ j ∈ range 65536, h j ≤ 65536) :
    mark h 0=h 0 ∧ StrictMono (mark h) ∧
    (∀ i, mark h (i+1)-mark h i-1=h (i+1)) ∧ (∀ i<65536, mark h i<131072) := by
  have step (i : ℕ) : mark h (i+1)=mark h i+1+h (i+1) := by
    unfold mark
    rw [sum_range_succ]
    omega
  have grow : StrictMono (mark h) := strictMono_nat_of_lt_succ fun i => by rw [step];omega
  refine ⟨by simp [mark],grow,fun i => by rw [step];omega,?_⟩
  intro i hi
  have z := grow.monotone (show i ≤ 65535 by omega)
  have last : mark h 65535 = 65535+∑ j ∈ range 65536, h j := rfl
  omega

/--
id: F4271
from: [I0626]
keywords: [interleaved digits, GKR address, key split, partial time plane]

The high six bits of the key can use both time and plane bits.
Only the ten column bits are isolated in every shape.
-/
theorem address (p n t f : ℕ) (hf : f<1024) :
    let k := (p*n+t)*1024+f
    k%65536=f+1024*((p*n+t)%64) ∧ k/65536=(p*n+t)/64 := by
  dsimp
  omega

variable {F : Type*} [Field F]
def attach (s : Bag F) (h : Multiset F) := s + h.map (fun x => (x,(1:F)))

/--
id: F4272
from: [I0626, F2445]
keywords: [public multiset, dummy digits, affine factors, grand product]

The public part is multiplied in as ordinary shifted keys. This
requires no division and preserves the contribution of key zero.
-/
theorem extend (s : Bag F) (h : Multiset F) (r : Draw F) :
    test (encoded (attach s h)) r =
      test (encoded s) r * TaggedProducts.product h (r 0) := by
  simp [test,encoded,attach,code,Multiset.map_map,TaggedProducts.product]

/--
id: F4273
from: [I0626, F2445, F2450, F4272]
keywords: [two independent trials, public multiplicities, binary low digits, degree]

The comparison is conditional on the true products of fixed
sources. No bitness or total test on the low digits is assumed.
-/
theorem trials [DecidableEq F] [Fintype F] (s : Bag F) (h k : Multiset F) (N : ℕ)
    (cap : s.card+h.card=k.card+N)
    (bad : ¬bits s ∨ kept s+h≠k)
    (t : Finset (Draw F × Draw F))
    (ok : ∀ x ∈ t, ∀ r ∈ ({x.1,x.2} : Finset (Draw F)),
      test (encoded s) r * TaggedProducts.product h (r 0) =
        TaggedProducts.product k (r 0) * (r 0-r 1)^N) :
    bound (Q F*Q F) ((s.card+h.card)*(s.card+h.card)) t := by
  have size : (attach s h).card=s.card+h.card := by simp [attach]
  rw [← size]
  apply risk _ k N (size.trans cap)
  · rcases bad with no|no
    · exact Or.inl fun a => no fun v hv => a v (Multiset.mem_add.mpr (Or.inl hv))
    · right
      have eq : kept (attach s h)=kept s+h := by
        have yes : (h.map fun x => (x,(1:F))).filter (fun v => v.2=1) =
            h.map (fun x => (x,(1:F))) := by
          apply Multiset.filter_eq_self.mpr
          intro v hv
          obtain ⟨x,_,rfl⟩ := Multiset.mem_map.mp hv
          rfl
        simp [kept,attach,Multiset.filter_add,yes,Multiset.map_map]
      exact eq ▸ no
  intro x hx
  have testEq (r : Draw F) (hr : r ∈ ({x.1,x.2} : Finset (Draw F))) :
      test (encoded (attach s h)) r=test (actual k N) r := by
    rw [extend,ok x hx r hr]
    exact (products k N (∅ : Finset ℕ) (fun _ => 0) (fun _ => 0) (fun _ => 0) r).1.symm
  exact ⟨testEq x.1 (by simp),testEq x.2 (by simp)⟩

/--
id: F4274
from: [I0626, F1662, F2445, F4271]
keywords: [two separable terms, interpolated dummy, trace functional, terminal]

The lane coordinate can be folded after descending to the leaves.
After subtracting the constant the public coefficient has rank
at most two on each digit plane.
-/
theorem terminal (z w u v t a b f h c : F) :
    let U := (1-t)*u+t*v
    let Z := (1-t)*z+t*w
    let i := f+1024*h
    a*b*((1-t)*cell z u i c+t*cell w v i c-(Z-U)) =
      c*((a*(U-1024*h))*b-a*(b*f)) := by
  dsimp [cell]
  ring

/--
id: F4275
from: [I0626, F4268, F4273]
keywords: [dummy degree, conditional soundness, comparison price, extension field]

The enlarged formal degree stays below a single inverse field
unit after squaring. The strict margin also gives 160 bits
for this isolated comparison under the stated field size.
-/
theorem price (d : ℕ) (hd : d<2^48) :
    d^2 < ((2:ℕ)^64-59)^2 ∧ 2^160*d^2 < (((2:ℕ)^64-59)^2)^2 := by
  have h := Nat.pow_le_pow_left (show d ≤ 2^48-1 by omega) 2
  omega

end
end Akita.CountPlanes
