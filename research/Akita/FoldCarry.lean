import Akita.DeviceEndpoints
import Akita.WeightedRound

/-! I0592. Carry a normalized value internally while sending the original
three slots. An equality prefix is never used as a denominator. -/
namespace Akita.FoldCarry
open Finset LowProjection TreeEndpoints
noncomputable section
open scoped Classical
variable {F I : Type*} [Field F]

def pick (x a b : F) := if x = 0 then b else a
def recover (x s u : F) : F × F :=
  if x = 0 then (s,u) else (u,u+(s-u)*x⁻¹)

/--
id: F3957
from: [I0592, F0724, F0725]
keywords: [endpoint recovery, equality coordinate, inverse, zero branch]

The reconstruction consumes one independent endpoint, with a
deterministic switch at zero and no exception at one. -/
theorem both (x a b : F) :
    recover x ((1-x)*a+x*b) (pick x a b) = (a,b) := by
  by_cases h : x = 0
  · simp [recover,pick,h]
  · simp only [recover,pick,if_neg h]
    apply Prod.ext
    · rfl
    · dsimp only
      field_simp
      ring

/--
id: F3958
from: [I0592, F3957, F3930, F0733]
keywords: [centered product, cubic slots, normalized carry, pole variance]

After adding a common offset to the sampled endpoint the recovered
pair gives both the original cubic and the next unscaled claim.
This holds even if the equality prefix p vanishes. -/
theorem advance (p x a b d h r : F) :
    let s := (1-x)*(a+h)+x*(b+h)
    let u := recover x s (pick x a b+h)
    PoleAxis.cubic p x u.1 u.2 d = PoleAxis.cubic p x (a+h) (b+h) d ∧
    quad r u.1 u.2 d = WeightedRound.update x s (b-a) d r := by
  have e : pick x a b + h = pick x (a+h) (b+h) := by
    unfold pick
    split <;> rfl
  dsimp only
  rw [e,both]
  refine ⟨rfl,?_⟩
  rw [show b-a = (b+h)-(a+h) by ring, WeightedRound.carry]

/--
id: F3959
from: [I0592, F3958, F3941]
keywords: [fraction offset, first layer, quadratic carry, common correction]

The initial factorization changes the normalized state by the same
constant as each endpoint. The curvature is unchanged. -/
theorem shift (a b h d r : F) :
    quad r (a+h) (b+h) d = quad r a b d + h := by
  unfold quad
  ring

/--
id: F3960
from: [I0592, F3957, F3958]
keywords: [variance error, omitted offset, inverse, counterexample]

Dropping the shift in just the independently read left endpoint
changes the restored slope by h/x at a nonzero coordinate. -/
theorem missed (x a b h : F) (hx : x ≠ 0) :
    let u := recover x ((1-x)*(a+h)+x*(b+h)) a
    u.2-u.1 = b-a+h/x := by
  simp only [recover,if_neg hx]
  field_simp
  ring

/--
id: F3961
from: [I0592, F0720, F3959]
keywords: [normalized suffix, fold, equality, transition, register reuse]

After consuming r, projecting on the next low bit yields exactly
the carry from the previous endpoints and curvature. The two lower
tables here are already separated by the next coordinate x. -/
theorem next (s : Finset I) (w a b k c d m : I → F) (x r : F) :
    quad r
      ((1-x)*(∑ i ∈ s, w i*a i)+x*(∑ i ∈ s, w i*c i))
      ((1-x)*(∑ i ∈ s, w i*b i)+x*(∑ i ∈ s, w i*d i))
      ((1-x)*(∑ i ∈ s, w i*k i)+x*(∑ i ∈ s, w i*m i)) =
    (1-x)*(∑ i ∈ s, w i*quad r (a i) (b i) (k i)) +
        x*(∑ i ∈ s, w i*quad r (c i) (d i) (m i)) := by
  rw [accumulate,accumulate]
  unfold quad
  ring

def shear (v : F) (b : F × F) := (b.1+v*b.2,b.2)
def cross (a b : F × F) := a.1*b.2+a.2*b.1

/--
id: F3962
from: [I0592, F0718, F0719]
keywords: [fraction projection, shear, terminal restoration, mix]

Only the right child needs a basis change. A single shift survives
all affine folds and can be undone before opening the raw terminal. -/
theorem right (v t : F) (a b c : F × F) :
    cross a (shear v b) = proj v (join a b) ∧
    line t (shear v b) (shear v c) = shear v (line t b c) ∧
    shear (-v) (shear v b) = b := by
  simp only [shear,cross,proj,join,line,mix,Prod.mk.injEq]
  rcases b with ⟨b₀,b₁⟩
  simp only [Prod.mk.injEq]
  refine ⟨by ring, ⟨by ring,trivial⟩, by ring, trivial⟩

/--
id: F3963
from: [I0592, F3962, F0719]
keywords: [fraction tree, difference, shear, bilinear interpolation]

The curvature of a projected pair uses the same two products as
either endpoint once the right child has been sheared. -/
theorem projected (v t : F) (a b c d : F × F) :
    proj v (join (line t a c) (line t b d)) =
      quad t (cross a (shear v b)) (cross c (shear v d))
        (cross (c-a) (shear v d-shear v b)) := by
  have e : shear v d-shear v b = shear v (d-b) := by
    ext <;> simp only [shear,Prod.fst_sub,Prod.snd_sub]
    ring
  rw [e,(right v t a b d).1,(right v t c d b).1,(right v t (c-a) (d-b) b).1]
  exact bilinear _ _ _ _ _ _

/--
id: F3964
from: [I0592, F3935]
keywords: [fold address, child lanes, fused message, flat array]

The second product in a fused worker is offset by two input
records. No child lane is exchanged with either of the two bits. -/
theorem lanes (w n i j k b : ℕ) (hi : i<n) (hj : j<w) (hk : k<2) (hb : b<2) :
    let a := DeviceEndpoints.source w (w*(2*i+k)+j) b
    a = w*(4*i+2*k+b)+j ∧ a < 4*w*n := by
  have t := DeviceEndpoints.stride w (2*n) (2*i+k) j b hj (by omega) hb
  rw [show 2*(2*i+k)+b=4*i+2*k+b by omega,show 2*w*(2*n)=4*w*n by ring] at t
  exact t

/--
id: F3965
from: [I0592, O0294]
keywords: [GKR, read traffic, logical bytes, H100, fused fold]

Each later message reads two children per remaining assignment.
At depth 27 the ordinary depths 1 to 26 and final centered depth 26
occur in each of eight range groups. Only count the removed array
loads. Cache behavior, spills and partial reductions are separate. -/
theorem rangeReads :
    8*16*2*((∑ j ∈ range 26, (2^(j+1) - 2 : ℕ)) + (2^26-2)) = 51539593216 := by
  decide

end
end Akita.FoldCarry
