import Akita.Q4MergeFlow

/-! I0821. The first factor is read through the later lookup.
Only the second is tagged in this program. -/
namespace Akita.Q4PrefixFlow
open Q4Field Q4Question Q4Program Q4Pairing Q4Bank Q4Contraction Q4Index
  Q4State Suffix EntryPrices
open scoped Q4Field
noncomputable section
variable {k : ℕ} {W : Type} {b : Book} {w : W}

structure Data (k : ℕ) where
  a : Candidate k
  plan : Plan
  rates : Prices
  old : E
structure Out where
  c : Seed
  g : E
  packet : Q4Ordinary.Out 29
  report : E × E
  tag : E

def want (d : Data k) := d.old=0 ∧ Q4Prior.All d.a d.plan
def L (d : Data k) (c : Seed) := first d.a d.plan c
def R (d : Data k) (c : Seed) := second d.a d.plan d.rates c
def base (d : Data k) (c : Seed) (g : E) :=
  d.old+err d.a d.plan c+(total d.a d.plan d.rates c-g)
def deltaR (d : Data k) (c : Seed) (x : Point) (v : E) :=
  v-rhs d.a d.plan d.rates c (probe x)
def state (d : Data k) (y : Out) :=
  y.report.1+delta d.a d.plan y.c (probe y.packet.1)
def value (d : Data k) (y : Out) :=
  base d y.c y.g+y.tag*deltaR d y.c y.packet.1 y.report.2
def script := draw Seed 19 :: post E ::
  (Q4Ordinary.script 2 29 ++ [post (E × E),draw E 1])

def run (d : W → Data k) : Flow W Out script :=
  ask 19 (fun w => want (d w)) (fun w c => (d w).old+err (d w).a (d w).plan c=0)
    fun c =>
  send fun g : E =>
  bind (Q4Ordinary.run 2 29
    (fun w x => project (L (d w) c) x*project (R (d w) c) x) g (fun _ => 0)) fun u =>
  send fun v : E × E =>
  .gate (u.2=v.1*v.2) <|
  liftOut (Out.mk c g u v)
    (Q4TagFlow.single 1 (fun w => base (d w) c g=0 ∧ deltaR (d w) c u.1 v.2=0)
      (fun w z => base (d w) c g+z*deltaR (d w) c u.1 v.2=0+z*0))

structure Path (b : Book) (d : Data k) (y : Out) : Prop where
  seed : Seen b 19 (want d) (fun c => d.old+err d.a d.plan c=0) y.c
  packet : Q4Rounds.Run b 2 (fun x => project (L d y.c) x*project (R d y.c) x)
    y.g y.packet.1 y.packet.2
  product : y.packet.2=y.report.1*y.report.2
  tag : Seen b 1 (base d y.c y.g=0 ∧ deltaR d y.c y.packet.1 y.report.2=0)
    (fun z => base d y.c y.g+z*deltaR d y.c y.packet.1 y.report.2=0+z*0) y.tag

variable {d : W → Data k} {y : Out}

/--
id: F6928
from: [I0821, F6546, F6872, F6873, F6874, F6875, F6880, F6899]
keywords: [direction seed, prefix product, right report, chronological replay]

The direction seed test uses no goal or reports. Both operand
tables are fixed when the 29 rounds begin.
-/
theorem path (r : Gives b w (run d) y) : Path b (d w) y := by
  obtain ⟨c,h,p⟩ := asked r
  obtain ⟨g,u⟩ := sent p
  obtain ⟨v,z,q⟩ := cut u
  obtain ⟨a,t⟩ := sent q
  obtain ⟨x,l,rfl⟩ := output t.2
  have packet := Q4Ordinary.plain z
  have tag := Q4TagFlow.read l
  exact ⟨h,packet,t.1,tag⟩

/--
id: F6929
from: [I0821, F6168, F6171, F6178, F6509, F6511, F6515, F6928]
keywords: [implicit prefix, restored left factor, previous scalar, direction equations]

The corrected state check and zero running value suffice. The
left endpoint was never assumed true during the sumcheck.
-/
theorem restore (r : Gives b w (run d) y) (safe : Safe b)
    (x : Q4Prefix.projected (d w).a (probe y.packet.1)=state (d w) y)
    (ok : value (d w) y=0) : want (d w) := by
  have p := path r
  obtain ⟨f,e⟩ := safe.affine p.tag (by simpa only [mul_zero,add_zero] using ok)
  have g := Q4Rounds.inner safe _ _ p.packet (by
    obtain ⟨u,v⟩ := ends (d w).a (d w).plan (d w).rates y.c y.packet.1
    rw [L,R,u,v,lhs,p.product]
    unfold deltaR at e
    unfold state at x
    rw [x,add_sub_cancel_right,sub_eq_zero.mp e])
  unfold L R at g
  rw [Q4Contraction.inner] at g
  rw [base,g,sub_self,add_zero] at f
  exact safe.localCost p.seed f (by decide)
    (Q4Seeds.cost (self _) (fun _ => (d w).a) (fun _ => (d w).plan) (fun _ => (d w).old)
      (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ h => h))

/--
id: F6930
from: [I0821, F6871, F6881, F6928]
keywords: [direction price, 29 rounds, one right tag]

The first joint seed, product and right report cost 78 units.
-/
theorem debit : bill script=78 := by
  rw [script,bill,bill,Q4Program.add,Q4Ordinary.debit,bill,bill,bill]
  rfl

end
end Akita.Q4PrefixFlow
