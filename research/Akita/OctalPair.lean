import Akita.OctalFrame

/-! I0701. Decode both integer values from the same two
words, retaining an independent unit low word. -/
namespace Akita.OctalPair
open OctalAddress OctalFrame StripFrame StripStep NearComparison
open StripAddress (small branch enabled)
open StripGrid (val K image)
open SharedDivisor (low)

variable {a b E : ℤ}
def dir (p : Plan a b E) (u w : ℤ) :=
  p.z (branch a E (w/8))+disp p.m a b p.v (digit p.m u w 0)+b*k p.m u w
def top (p : Plan a b E) (u w : ℤ) :=
  (val p.m a b (digit p.m u w 0)+branch a E (w/8)+a*dir p u w)/b

/--
id: F5046
from: [I0697, I0701, F4921, F4926, F4948, F4953, F5042, F5045, E04975]
keywords: [integer source, divisible numerator, direction compensation, virtual low]

The two upper words alone already give a valid integer source.
No divisibility or quotient test is required of the last word.
-/
theorem cleared (p : Plan a b E) (u w : ℤ) (hu : low 65536 u) (hw : low 65536 w) :
    b*top p u w=val p.m a b (digit p.m u w 0)+branch a E (w/8)+a*dir p u w := by
  obtain ⟨ok,hk⟩ := OctalAddress.read p.m u w 0 p.shape.first p.hi
    ⟨hu,hw,by unfold low; decide⟩
  have h := p.offset _ (enabled a E (w/8)) _ ok
  apply Int.mul_ediv_cancel'
  rw [integral a b p.v _ _ p.unit]
  exact preserve b (K p.m) _ _ _ _ h.1 ⟨_,hk,rfl⟩

/--
id: F5047
from: [I0657, I0697, I0701, F4954, F5046, E04974]
keywords: [unit low, virtual remainder, affine source, exact direction]

The last word contributes exactly its value to the decoded
source. The direction is independent of every bit of that word.
-/
theorem identity (p : Plan a b E) (u w l : ℤ) (hu : low 65536 u) (hw : low 65536 w) :
    b*(top p u w+l)-a*dir p u w=val p.m a b (digit p.m u w l)+branch a E (w/8) := by
  rw [mul_add,cleared p u w hu hw]
  simp only [val,digit]
  ring

/--
id: F5048
from: [I0697, I0701, F4936, F4948, F4955, F5042, F5045, F5047, E04975]
keywords: [arbitrary addresses, unconditional direction, exact boundaries, preliminary cap]

An arbitrary triple of 16-bit addresses satisfies both signed
edges and has a direction small enough for a first energy lift.
-/
theorem sound (p : Plan a b E) (u w l : ℤ) (sm : small u w l) :
    |dir p u w| ≤ 524288 ∧ edges a E (dir p u w) (b*(top p u w+l)-a*dir p u w) := by
  obtain ⟨ok,hk⟩ := OctalAddress.read p.m u w l p.shape.first p.hi sm
  have h := p.offset _ (enabled a E (w/8)) _ ok
  obtain ⟨bound,fit⟩ := h.2.1 (dir p u w) ⟨_,hk,rfl⟩
  rw [identity p u w l sm.1 sm.2.1]
  exact ⟨by have := p.shape.cap; omega,fit⟩

/--
id: F5049
from: [I0696, I0697, I0701, F4921, F4932, F4936, F4943, F4956, F5043, F5045, F5047, E04975]
keywords: [exact coverage, shared direction, virtual low, no exception directory]

Every pair satisfying the signed rule in the checked direction
box is produced using the same plan, including the outer ties.
-/
theorem complete (p : Plan a b E) (x h : ℤ) (ha : 0<a) (cap : |h| ≤ 8192)
    (ok : edges a E h (b*x-a*h)) :
    ∃ u w l, small u w l ∧ dir p u w=h ∧ top p u w+l=x := by
  obtain ⟨e,mark,inside,need⟩ := StripFrame.split _ _ _ _ ha ok
  obtain ⟨i,hi,eq⟩ := (image p.m a b _ p.shape).mpr inside
  rw [← eq] at need
  have onCopy : live a E e := ⟨h,mark⟩
  have step := p.offset e onCopy i hi
  have law : along b p.v (val p.m a b i+e) h := by
    rw [← integral a b p.v _ _ p.unit,eq,sub_add_cancel,sub_add_cancel]
    exact dvd_mul_right _ _
  obtain ⟨c,hc,chg⟩ := step.2.2 h cap mark need law
  obtain ⟨u,w,l,sm,di,br,cc⟩ :=
    OctalAddress.write _ _ _ _ _ _ i p.shape p.hi hi onCopy need hc
  have out : dir p u w=h := by
    unfold dir
    rw [br,cc]
    change p.z e+disp p.m a b p.v (digit p.m u w l)+b*c=h
    rw [di,← chg]
  refine ⟨u,w,l,sm,out,?_⟩
  have exactPair := identity p u w l sm.1 sm.2.1
  rw [di,br,eq,out] at exactPair
  exact mul_left_cancel₀ p.shape.pos.ne' (show b*(top p u w+l)=b*x by linarith only [exactPair])

end Akita.OctalPair
