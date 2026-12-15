import Akita.IntervalStride
import Akita.PhysicalKeys
import Akita.DiagonalRouter

/-! I0285. Two ways of proving the same attention row functional,
with a committed exponential or with a deferred weighted lookup. -/
namespace Akita.AttentionRows
open Finset Readback Module
noncomputable section

variable {F I J D G : Type*} [Field F] [Fintype I] [Fintype J] [Fintype D]

def w (A D P S o v : F) := S*(2*A*(v-o)+A+D)+P

def rest (A H D T P B S C oHigh t u δ ε j q : F) :=
  (2*A+D)*δ+H*u-D*B-T-P*(ε+2*B*j)+S*(T*t-A*ε)+H*t*oHigh-C*(2*A*oHigh+D*q)

/--
id: F1952
from: [I0285, F1761, E02319, E02320]
keywords: [attention rounding, private denominator, affine projection, row contribution]

Project twice the low key, the high key, the upper endpoint,
the scaled stride and twice the parity remainder. Fold all
terms in the denominator into the same exponential weight. -/
theorem projection (E : J → F) (V : J → D → F) (o k x : D → F)
    (A H U T P B S C t u δ ε j q : F) (unit : ∑ c, x c=1) :
    (∑ c, x c * (A*(S*(Winner.lower E V o c-ε)+2*δ-2*C*k c)+H*(t*k c+u))) +
      U*(S*(∑ z, E z)+δ-B-C*q)+T*(S*t-1)+P*((∑ z, E z)-ε-2*B*j) =
    (∑ z, E z*w A U P S (dot x o) (dot x (V z))) +
      rest A H U T P B S C (dot x k) t u δ ε j q := by
  have h := IntervalStride.project E V o k x S C t u δ ε A H unit
  have cell (c : D) : A*(S*(Winner.lower E V o c-ε)+2*δ-2*C*k c)+H*(t*k c+u) =
      A*S*Winner.lower E V o c+(H*t-2*A*C)*k c+(A*(2*δ-S*ε)+H*u) := by ring
  have coeff (z : J) :
      E z*w A U P S (dot x o) (dot x (V z)) =
      E z*(2*(A*S)*(dot x (V z)-dot x o)+A*S)+E z*(S*U+P) := by unfold w;ring
  simp_rw [cell,coeff]
  rw [h,sum_add_distrib,← sum_mul]
  unfold rest
  ring

/--
id: F1953
from: [I0285, F0652, F1847, E02330, E02331]
keywords: [committed exponential, variable scale, column transpose, physical value]

A single pass can form weighted columns for the physical
value keys. Only a row mass and these columns are needed. -/
theorem dense [Fintype G] [DecidableEq G] (g : I → G) (E : I → J → F)
    (V : G → J → F) (A U P S o : I → F) :
    (∑ i, ∑ j, E i j * w (A i) (U i) (P i) (S i) (o i) (V (g i) j)) =
    (∑ i, (∑ j, E i j) * (S i*(A i*(1-2*o i)+U i)+P i)) +
    ∑ j, ∑ z, (∑ i, if g i=z then 2*A i*S i*E i j else 0)*V z j := by
  have e (j : J) := GroupedAddress.heads g (fun i => 2*A i*S i*E i j) (fun z => V z j)
  simp_rw [← e]
  rw [sum_comm (f:=fun j i => 2*A i*S i*E i j*V (g i) j),← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_mul,← sum_add_distrib]
  exact sum_congr rfl fun j _ => by unfold w;ring

/--
id: F1954
from: [I0285, F1847, E02331]
keywords: [projected value, head map, key point, exponential row]

The unseen transposed factor returns to a row sum using one
key projection of the exponential on each row. -/
theorem column [Fintype G] [DecidableEq G] (g : I → G) (E : I → J → F)
    (A S : I → F) (u : G → F) (b : J → F) :
    (∑ j, ∑ z, (∑ i, if g i=z then 2*A i*S i*E i j else 0)*(u z*b j)) =
      ∑ i, 2*A i*S i*u (g i)*(∑ j, b j*E i j) := by
  have e (j : J) := GroupedAddress.heads g (fun i => 2*A i*S i*E i j) (fun z => u z*b j)
  simp_rw [← e]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun j _ => by ring

/--
id: F1955
from: [I0285, F1953, F1954, E02319, E02331]
keywords: [dense continuation, selected address, affine terminal, private stride]

At a row endpoint L includes the exposed V factor and its
head weight. Substitute four observations. The right side is
affine in all remaining private inputs. -/
theorem linear (A H U T P B L S o k t m d u δ ε j q M Y σ ω τ Z : F)
    (s0 : S=σ) (o0 : o=ω) (t0 : t=τ) (z0 : 2*A*k+U*q=Z) :
    M*(S*(A*(1-2*o)+U)+P)+2*A*S*L*Y+
      rest A H U T P B S (t*m+d) k t u δ ε j q =
    M*(σ*(A*(1-2*ω)+U)+P)+2*A*σ*L*Y+(2*A+U)*δ+H*u-U*B-T-P*(ε+2*B*j)
      +σ*(T*τ-A*ε)+H*τ*k-(τ*m+d)*Z := by
  unfold rest
  rw [s0,o0,t0,z0]
  ring

/--
id: F1956
from: [I0285, F1952, E02320, E02327]
keywords: [weighted exponential lookup, scan, three products, affine term]

After transposing the deferred weight, Y is a public projection
of V and M is the public row mass. Include the independently
mixed equation identifying the additional word C. -/
theorem stars (A H U T P B S C o k t m d u δ ε j q M Y γ ρ ξ : F) :
    γ*(2*A*S*Y+M*(S*(A*(1-2*o)+U)+P)) +
      ρ*rest A H U T P B S C k t u δ ε j q + ξ*(C-t*m-d) =
    S*(γ*(2*A*Y+M*(A*(1-2*o)+U))+ρ*(T*t-A*ε)) +
    t*(ρ*H*k-ξ*m) +
    C*(ξ-ρ*(2*A*k+U*q)) +
    (γ*M*P+ρ*((2*A+U)*δ+H*u-U*B-T-P*(ε+2*B*j))-ξ*d) := by
  unfold rest
  ring

/--
id: F1957
from: [I0285, F1952, F1956, E02320]
keywords: [row mass, value scan, projected weight, private scale]

Decompose the projected weight while keeping the scale and
other private row variables inside the Boolean sum. -/
theorem scan (A U P S o : F) (c V : J → F) :
    (∑ j, c j*w A U P S o (V j)) =
      2*A*S*(∑ j, c j*V j)+(∑ j, c j)*(S*(A*(1-2*o)+U)+P) := by
  rw [mul_sum,sum_mul,← sum_add_distrib]
  exact sum_congr rfl fun j _ => by unfold w;ring

/--
id: F1958
from: [I0285, F0690, F0694, F1874, E02320, E02328]
keywords: [late scan, physical value, causal transpose, projected read]

The terminal of the V scan is one linear read on values using
the two suffixes and diagonal of the original causal argument. -/
theorem keyProjection {n : ℕ} (l h d b f : Fin n → F) (z : D → F) (V : Fin n → D → F) :
    (∑ i, f i*(∑ j, coeff l h d b i j*dot z (V j))) =
      ∑ j, pull l h d b f j*dot z (V j) := by
  simp only [mul_sum,← mul_assoc]
  exact valueRead _ _ _ _ _ _ _

/--
id: F1959
from: [I0285, F0690, E02330, E02331]
keywords: [committed exponential, triangular mask, two reads, full diagonal]

Two direct linear reads on committed exponentials use the
same mirrored cells with one affine-in-column coefficient. -/
theorem masks {m : ℕ} (a b d u v z : Pos m → F) (E : Pos m → Pos m → F) :
    MarkedRead.readPairs a b d (fun i j => (u i+v i*z j)*E i j) =
      ∑ i, u i*(∑ j, coeff (low a) (high a) (high d) b i j*E i j) +
        ∑ i, v i*(∑ j, z j*coeff (low a) (high a) (high d) b i j*E i j) := by
  unfold MarkedRead.readPairs
  rw [allSlots a b d (fun i j => (u i+v i*z j)*E i j),← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

def triple (x : Fin 6 → F) := x 0*x 1*x 2+x 3*x 4*x 5

def slice : (Fin 4 → F) →ₗ[F] (Fin 6 → F) where
  toFun u := ![u 0,u 1,u 0+u 1,u 2,u 3,u 2+u 3]
  map_add' x y := by ext i; fin_cases i <;> simp <;> ring
  map_smul' c x := by ext i; fin_cases i <;> simp <;> ring

/--
id: F1960
from: [I0285, E02319, E02337]
keywords: [cubic, affine fiber, second difference, triple product]

Testing a second difference at every base point of an affine
fiber forces every pair product in both triples to vanish. -/
theorem pairs (u : Fin 6 → F) (two : (2:F)≠0)
    (h : ∀ z, triple (z+u)+triple (z-u)-2*triple z=0) :
    u 0*u 1=0 ∧ u 0*u 2=0 ∧ u 1*u 2=0 ∧
    u 3*u 4=0 ∧ u 3*u 5=0 ∧ u 4*u 5=0 := by
  have e (z : Fin 6 → F) : z 0*(u 1*u 2)+z 1*(u 0*u 2)+z 2*(u 0*u 1)+
      z 3*(u 4*u 5)+z 4*(u 3*u 5)+z 5*(u 3*u 4)=0 := by
    apply mul_left_cancel₀ two
    rw [mul_zero]
    have k := h z
    simp only [triple,Pi.add_apply,Pi.sub_apply] at k
    linear_combination k
  have a := e ![0,0,1,0,0,0]
  have b := e ![0,1,0,0,0,0]
  have c := e ![1,0,0,0,0,0]
  have p := e ![0,0,0,0,0,1]
  have q := e ![0,0,0,0,1,0]
  have r := e ![0,0,0,1,0,0]
  simp [-mul_eq_zero] at a b c p q r
  exact ⟨a,b,c,p,q,r⟩

/--
id: F1961
from: [I0285, F1960, E02337]
keywords: [cubic obstruction, kernel, affine continuation, observation count]

For an unrestricted sum of two independent triple products,
fixed linear observations making every fiber affine require
at least four scalars. An additive quadratic may change the
second difference only by a value independent of the base. -/
theorem minimum (L : (Fin 6 → F) →ₗ[F] (J → F)) (two : (2:F)≠0)
    (h : ∀ u, L u=0 → ∀ z, triple (z+u)+triple (z-u)-2*triple z =
      triple u+triple (-u)-2*triple 0) : 4 ≤ Fintype.card J := by
  have one : Function.Injective (L.comp slice) := by
    apply (injective_iff_map_eq_zero _).mpr
    intro v hv
    have p := pairs (slice v) two (by
      intro z
      rw [h (slice v) hv]
      simp [triple]
      ring)
    have force (a b : F) (m : a*b=0) (n : a*(a+b)=0) (q : b*(a+b)=0) :
        a=0 ∧ b=0 := by
      have s : a*a=0 := by linear_combination n-m
      have t : b*b=0 := by linear_combination q-m
      exact ⟨mul_self_eq_zero.mp s,mul_self_eq_zero.mp t⟩
    have j := force (v 0) (v 1) p.1 p.2.1 p.2.2.1
    have k := force (v 2) (v 3) p.2.2.2.1 p.2.2.2.2.1 p.2.2.2.2.2
    ext i
    fin_cases i <;> simp [j.1,j.2,k.1,k.2]
  have b := LinearMap.finrank_le_finrank_of_injective one
  simpa [finrank_pi] using b

/--
id: F1962
from: [I0285, E02333, E02335]
keywords: [bounded accumulator, signed limb, exact integer, exponential]

The sum of absolute products fits the exact binary64 integer
interval for one honest head. Integer arithmetic is assumed. -/
theorem accumulation (x E : I → ℤ) (n : Fintype.card I ≤ 1024)
    (hx : ∀ i, |x i| ≤ 2^31) (he : ∀ i, |E i| ≤ 4096) :
    ∑ i, |x i*E i| ≤ (2:ℤ)^53 := by
  calc
    _ ≤ ∑ _i : I, (2:ℤ)^31*4096 := sum_le_sum fun i _ => by
      rw [abs_mul]
      exact mul_le_mul (hx i) (he i) (abs_nonneg _) (by decide)
    _ = (Fintype.card I:ℤ)*(2^31*4096) := by simp
    _ ≤ _ := by omega

/--
id: F1963
from: [I0285, F1951, E02330, E02331]
keywords: [storage, full triangle, row fields, exponentials, signed plane]

Two extra payloads per restored diagonal fit the spare part
of the address plane beside the stride row. -/
theorem sizes :
    40*1024*(10+9)+2*(40*512) ≤ 2^20 ∧
    40*1024*(2+10)+40*512 ≤ 2^20 ∧
    40*1024*1025/2=20992000 ∧ 8*1024=2^13 ∧ 40*1024≤2^16 ∧
    2^20+2^13+2^16=1122304 := by decide

end
end Akita.AttentionRows
