import Akita.Q4ColumnException

/-! I0818. The list may be chosen from the law on the
original path. At the actual question it must already be
fixed for each candidate and prefix. -/
namespace Akita.Q4Forecast
open Q4Field Q4Fit Q4Masks Q4ColumnException Q4Evidence Q4Application
  Q4CleanOutput Q4Request Q4Semantics Q4System Q4Output Q4Delta Finset
open scoped Q4Field Classical
noncomputable section
variable {k n : ℕ} {r : Request} {m : Network k} (c : Slot .head r m)
  (d : Q4ColumnException.Format c n) (i : c.p.f.Start)

def escape : Full c i → Prop
  | .path y _ =>
    let a := d.s.b.r.b.a
    let w := d.run y
    matched (a.v w) (a.z.get w) (a.h w) ∧ ¬Q4Histogram.Valid (a.v w) ∧
      ∀ p ∈ (d.masks y).list, ¬fits (a.v w) (a.z.get w) (a.h w) p
  | _ => False

/--
id: F6863
from: [I0818, F6852, F6854, F6862]
keywords: [forecast tail, law of actual histogram, upper bound, comparison]

An upper bound on the probability of missing a mask in the
unfiltered original ordinary output law suffices. Choosing
a different list does not affect the retry algorithm.
-/
theorem bound (p : Law (Full c i)) :
    unclear c i (project c i p)≤p.pr (escape c d i) := by
  rw [Q4ColumnException.measure c d]
  apply p.mono
  rintro (_|_|⟨y,e⟩) h
  · cases h
  · cases h
  have a := h.2.2.2.discrepancy
  exact ⟨a.equalities,a.wrong,a.outside⟩

def slopes (s : Finset E) (a : s.card≤76) : Forecast 77 where
  list := insert (linear 0) (s.image linear)
  zero := mem_insert_self ..
  count := (card_insert_le ..).trans (Nat.succ_le_succ (card_image_le.trans a))
  price := le_rfl

def miss (u : Case c.p → Finset E) : Full c i → Prop
  | .path y _ =>
    let a := d.s.b.r.b.a
    let w := d.run y
    matched (a.v w) (a.z.get w) (a.h w) ∧ ¬Q4Histogram.Valid (a.v w) ∧
      slope (a.v w).b (a.h w) ∉ insert 0 (u y)
  | _ => False

/--
id: F6864
from: [I0818, F6433, F6454, F6863]
keywords: [76 nonzero slopes, arbitrary posterior histogram, conditional criterion]

One useful forecast is zero plus 76 aggregate slopes. The
probability of an uncovered slope need only count matched
outputs with an incorrect coefficient or missing support.
-/
theorem linearBound (d : Q4ColumnException.Format c 77) (p : Law (Full c i)) (u : Case c.p → Finset E)
    (small : ∀ y, (u y).card≤76) (e : ∀ y, d.masks y=slopes (u y) (small y)) :
    unclear c i (project c i p)≤p.pr (miss c d i u) := by
  apply (bound c d i p).trans
  apply p.mono
  rintro (_|_|⟨y,t⟩) h
  · cases h
  · cases h
  refine ⟨h.1,h.2.1,fun z => h.2.2 _ ?_ (line _ _ _ _ rfl)⟩
  rw [e y]
  rcases mem_insert.mp z with l|l
  · rw [l]
    exact mem_insert_self ..
  exact mem_insert_of_mem (mem_image_of_mem _ l)

end
end Akita.Q4Forecast
