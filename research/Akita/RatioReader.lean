import Akita.RatioKeys
import Akita.RatioBox

/-! I0695. The shifted tests can precede all integer lifts. The
reader can use larger signed alphabets than honest generation needs. -/
namespace Akita.RatioReader
open CoarseCells CoarseMoment RatioDirection
variable {I : Type} [Fintype I] {m : ℕ}
variable {A c B K H U V W T b g : ℤ}

/--
id: F4886
from: [I0684, I0691, I0693, I0695, F4854, F4855, F4883, F4884, E04900, E04902]
keywords: [canonical normalization, authenticated ranges, signed lift, exact ratio, endpoint completeness]

The keys, two modular sums and the local representation modulo m
suffice. The margin uses the original low width and the lifted
moment uses the enlarged width.
-/
theorem verify (x h u l : I → ℤ) (J t p q : ℤ)
    (w : Window (Fintype.card I) A c B K H K (3*V) W T b g)
    (src : ∀ i, |x i| ≤ J) (cap : ∀ i, |h i| ≤ H)
    (key : ∀ i, RatioKeys.test p q c B K U V (h i) (u i) (l i)) (short : |t| ≤ T)
    (rep : ∀ i, (x i : ZMod m)=((c*h i+B*u i+l i : ℤ) : ZMod m))
    (sum : (moment h u K A : ZMod m)=(t : ZMod m))
    (input : J+c*H+B*K+3*V < m)
    (room : K*(Fintype.card I*H^2+A)+K*(Fintype.card I*H)+T < m)
    (hp : 0 < p) (hq : 0 < q) (center : |2*(p-c*q)| ≤ q) (limit : q ≤ 2*A+W)
    (wide : q*(2*V) ≤ p) (margin : 4*(B*U+V)+2*H+1 < 2*c)
    (eq : ((q*num x h : ℤ) : ZMod m)=((p*D h A : ℤ) : ZMod m))
    (price : (2*g+1)*(2*A+W)^2 < 2*(m:ℤ)) :
    valid x h A p q := by
  have bd (i : I) := RatioKeys.bounds _ _ _ _ _ _ _ _ _ _ (key i)
  obtain ⟨raw,cross⟩ := CenteredRatio.certify x h u l J t p q w src cap
    (fun i => (bd i).1) (fun i => (bd i).2) short rep sum input room hq eq
    (CenteredRatio.uniform _ _ _ _ _ hq w.delta center limit price)
  exact ⟨hp,hq,cross,funext fun i => RatioKeys.accept _ _ _ _ _ _ _ _ _ _ _ _
    hp hq w.stride center (raw i) (cap i) wide margin (key i)⟩

/--
id: F4887
from: [I0692, I0693, I0695, F4848, F4856, F4885, E04900, E04902]
keywords: [full alphabet, honest generation, bounded denominator, all endpoints]

Use the shorter honest alphabets first. After replacing the
fraction by the full numerator and denominator, compute keys
for that same fraction and any chosen ordinary high range.
-/
theorem supply (x h : I → ℤ) (p q R C U : ℤ) (ok : valid x h A p q)
    (w : Window (Fintype.card I) A c B K H K (3*V) W T b g)
    (hr : 0 ≤ R) (cap : ∀ i, |h i| ≤ R) (center : |2*(p-c*q)| ≤ q)
    (stride : |p-2*B*K*q| ≤ C*q) (room : R+C+2*B ≤ 2*(V-1)) (time : R/2 ≤ T) :
    ∃ u l, cells x h u l c B ∧ |moment h u K A| ≤ R/2 ∧
      valid x h A (num x h) (D h A) ∧ D h A ≤ 2*A+W ∧ |2*(num x h-c*D h A)| ≤ D h A ∧
      ∀ i, RatioKeys.test (num x h) (D h A) c B K U V (h i) (u i) (l i) := by
  obtain ⟨u,l,rep,hi,lo,mt⟩ := CoarseAuthor.full x h A p q c B K R C (V-1)
    ok w.factor w.stride hr cap center stride room
  have good : CoarseAuthor.witness x h u l A c B K K (3*V) T := by
    refine ⟨rep,hi,fun i => (lo i).trans ?_,mt.trans time⟩
    have := w.low
    omega
  obtain ⟨v,limit,near⟩ := CenteredRatio.represent _ _ _ _ _ _ ok w good center
  refine ⟨u,l,rep,mt,v,limit,near,fun i => RatioKeys.produce _ _ _ _ _ _ _ _ _ _ _
    v.1 v.2.1 (rep i) (hi i) ?_ (congrFun v.2.2.2 i)⟩
  unfold ShiftCell.inside
  have := abs_le.mp (lo i)
  omega

end Akita.RatioReader
