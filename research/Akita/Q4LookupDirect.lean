import Akita.Q4LookupFlow

/-! I0820. Direct proof at the second checkpoint with no tape
hypothesis and no assumed knowledge of the low evaluations. -/
namespace Akita.Q4LookupDirect
open Q4Field Q4Program Q4Question Q4LookupFlow Q4Histogram Q4Rational Q4Column
  Q4Bags Q4ForestCost Q4Interval EntryPrices Suffix Finset
open scoped Q4Field
noncomputable section
variable {W : Type} {b : Book} {w : W} {i : Start} {d : Data} {y : Out}

/--
id: F6912
from: [I0820, F6000, F6278, F6527, F6897, F6910]
keywords: [rational root identity, actual occurrence set, simultaneous claims]

At the seven zero differences the denominators and the
two equations are certified on the original table.
-/
theorem endpoints (p : Path b i d y) (safe : Safe b) (all : d.v.s=univ)
    (h : diff i d y=0) :
    EndCheck i.e d.v i.z y.p y.a (source i d) y.u.1 y.u.2 ∧ i.g=d.v.m.eval i.z := by
  let k := labels d.v.b (spread i.e (source i d) y.u.1) i.z-y.u.2-
    y.a*HistogramColumn.unit (Q4Carry.theta y.u.1)*∑ j, Q4Rational.div (y.q j)
  have two (j : Fin 2) : (![k,i.g-d.v.m.eval i.z] : V E 2) j=0 := by
    have f := congrFun h (Fin.natAdd 5 j)
    rw [diff,errors,Fin.append_right] at f
    exact f
  have eq : y.q=fun j => PairedTrees.reduce (tables i d y.p y.u.1)
      (Q4Path.root (Q4Forest.trees j)) := by
    funext j
    have f := congrFun h (Fin.castAdd 2 j)
    rw [diff,errors,Fin.append_left] at f
    exact (p.forest j).sound safe (sub_eq_zero.mp f)
  have den := p.denom
  have e : labels d.v.b (spread i.e (source i d) y.u.1) i.z-y.u.2=
      y.a*HistogramColumn.unit (Q4Carry.theta y.u.1)*∑ j, Q4Rational.div (y.q j) :=
    sub_eq_zero.mp (two 0)
  rw [eq] at den e
  exact ⟨⟨fun j => Q4Path.root (Q4Forest.trees j),Q4Forest.complete _ all,den,e⟩,
    sub_eq_zero.mp (two 1)⟩

/--
id: F6913
from: [I0820, F5961, F5962, F5964, F6510, F6511, F6513, F6533, F6910, F6912]
keywords: [histogram elimination, direct replay, no tape hypothesis, early condition]

At a zero final residual the old scalar vanishes and the condition
on the first checkpoint holds. The total and the pole need no
independent equality hypothesis.
-/
theorem restore {s : W → Data} (r : Gives b w (run i s) y) (safe : Safe b)
    (all : (s w).v.s=univ) (z : residual i (s w) y=0) :
    (s w).old=0 ∧ Q4Bridge.Boundary (s w).v i.z := by
  have p := path r
  have a := safe.tags p.tag z
  have h := endpoints p safe all a.2
  have l := Q4Column.lift _ _ _ _ _ _ _ _ h.1
  have q := Q4Rounds.Run.sound p.column safe (degree _ _ _ _ _ _) l.2
  rw [Q4Column.original] at q
  have t := safe.affine p.separate q
  obtain ⟨u,k⟩ := p.guard
  exact ⟨a.1,Q4Bridge.rational _ _ u _ _ safe k ⟨l.1,t.2⟩ (h.2.symm.trans t.1)⟩

/--
id: F6914
from: [I0820, F6877, F6844, F6913]
keywords: [compiled policy, accepted public path, late segment, prefix derivation]

The late condition follows from public acceptance and a clean
compiled policy for every source, including arbitrary late choices.
-/
theorem publicPath {S : Type} (start : S → Start) (s : S → W → Data)
    (goal : S → W → Prop) (pos : 0<script.length) (v : Q4Segment.Path (Q4Chronology.fmt S script pos))
    (w : W) (y : Out)
    (a : Q4Chronology.accepts (run (start v.start) (s v.start)) v.log y)
    (c : Q4CleanOutput.clear (Q4Chronology.policy pos goal
      (fun j => run (start j) (s j))) v w)
    (all : (s v.start w).v.s=univ) (z : residual (start v.start) (s v.start w) y=0) :
    (s v.start w).old=0 ∧ Q4Bridge.Boundary (s v.start w).v (start v.start).z := by
  have r := Q4Chronology.segment pos goal
    (fun j => run (start j) (s j)) v w a
  exact restore r (Q4CleanOutput.safe _ _ _ c) all z

end
end Akita.Q4LookupDirect
