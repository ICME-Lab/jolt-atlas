import Akita.LongerWord
import Akita.CoinInterval

/-! I0703. Exact bounds for projecting a clipped word plus
a low interval using two nonnegative integer strides. -/
namespace Akita.LongerInterval
open LongerWord CoinCaps CoinInterval

def spans (W m k p d : ℤ) := ∃ c r : ℤ, 0≤c ∧ 0≤r ∧ image W m k p c r d

variable {W m k p d u v : ℤ}

/--
id: F5110
from: [I0703, F5099, F5109, E05002]
keywords: [word width, projection, sloping cap, nonnegative strides]

The range condition is exactly a two-generator problem with
an upper cap that grows in the second coefficient.
-/
theorem reduction (hw : 0<W) (hm : 1≤m) (hk : 1≤k) (hp : k≤p) :
    spans W m k p d ↔ feasible m p W W (k-1) (d-W) := by
  constructor
  · rintro ⟨c,r,l,t,e⟩
    obtain ⟨a,b,v⟩ := (criteria hw hm hk hp l t).mp e
    exact ⟨c,r,l,a,t,b,by omega⟩
  · rintro ⟨c,r,l,a,t,b,v⟩
    exact ⟨c,r,l,t,(criteria hw hm hk hp l t).mpr ⟨a,b,by omega⟩⟩

/--
id: F5111
from: [I0550, I0703, F5100, F5110, E04999, E05002]
keywords: [exact widths, two distances, clipped quotient, interval projection]

The two unbounded coin tests characterize even the widths
outside the consecutive interval.
-/
theorem test (hw : 0<W) (hm : 1≤m) (hk : 1≤k) (hp : k≤p)
    (mc : m≤W+1) (pc : p≤W+1) :
    spans W m k p d ↔ coin m p (d-W) ∧
      coin m (m*(k-1)+p) (W*(k*m+p+1)-d) := by
  rw [reduction hw hm hk hp,exactCaps hm (show 0<p by omega)
    (by omega) (by omega) (by omega)]
  rw [show cap m p W W (k-1)-(d-W)=W*(k*m+p+1)-d by unfold cap; ring]

/--
id: F5112
from: [I0550, I0703, F5103, F5110, F5111, E04998, E05002]
keywords: [consecutive widths, maximum interval, quotient, adjacent holes]

The contiguous range includes both endpoint widths, with
the adjacent excluded widths forced by the two generators.
-/
theorem range (hw : 0<W) (hm : 1≤m) (hk : 1≤k) (hp : k≤p)
    (mc : m≤W+1) (pc : p≤W+1) (unit : m*u+p*v=1) :
    let a := W+(m-1)*(p-1)
    let b := W*(k*m+p+1)-(m-1)*(m*(k-1)+p-1)
    (∀ x, a≤x → x≤b → spans W m k p x) ∧
    ¬spans W m k p (a-1) ∧ ¬spans W m k p (b+1) := by
  obtain ⟨all,noLo,noHi⟩ := full hm (show 0<p by omega) unit
    (show 0≤k-1 by omega) (by omega : p-1≤W) (by omega : m-1≤W)
  have e : W*(k*m+p+1)-(m-1)*(m*(k-1)+p-1)=W+stop m p W W (k-1) := by
    unfold stop cap start
    ring
  dsimp only
  rw [e]
  simp_rw [reduction hw hm hk hp]
  unfold start at all noLo
  refine ⟨fun x l r => all _ (by omega) (by omega),?_,?_⟩
  · rwa [show W+(m-1)*(p-1)-1-W=(m-1)*(p-1)-1 by omega]
  · rwa [show W+stop m p W W (k-1)+1-W=stop m p W W (k-1)+1 by omega]

/--
id: F5113
from: [I0695, I0703, F5112, E04997, E04998]
keywords: [ternary quotient, single extra corner, ordinary word, unit step ladder]

One ordinary word plus an ordinary low covers every integer
width in this interval. Both neighboring widths have holes.
-/
theorem ternary :
    (∀ d, 109222≤d → d≤3340646626 → spans 65536 21844 3 3 d) ∧
    ¬spans 65536 21844 3 3 109221 ∧ ¬spans 65536 21844 3 3 3340646627 := by
  exact range (m:=21844) (k:=3) (p:=3) (W:=65536) (u:=1) (v:=-7281)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)

end Akita.LongerInterval
