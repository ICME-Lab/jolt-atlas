import Akita.Q4Cubic

/-! I0792. The active row contribution is an old expression plus
the probe times the newly mixed local test. -/
namespace Akita.Q4Stage
open Q4Formula Q4Cubic Q4Field Q4Clauses Q4Scatter Q4Sheet
  RowCheck EntryPrices Finset
open scoped Q4Field
noncomputable section

def position (u : Place) := bits 17 (1024*u.1.val+u.2.val)
structure Terms where
  data : Data
  ch : E
  lh : E
  lc : E
  out : E
  half : E
  ta : E
  tr : E
  sc : E
  dc : E
  add : E
  b : E
  axis : E

variable (r : Terms)
def terms := parts r.data r.ch r.lh r.lc
def known (probe : E) := aux r.data r.out r.half r.ta r.tr r.sc r.dc r.add r.b r.axis probe
def rest (z rho eta : E) :=
  r.b*(cross r.data+z*N r.data)+r.add*M r.data+
    r.data.inv*(r.tr*z*r.lh+r.ta*r.lc-r.sc*(floor r.data+r.half)-r.dc)-
    r.axis*(rho*r.b+eta*(r.data.d+r.out-z))*r.ch

/--
id: F6143
from: [I0792, F6050, F6141]
keywords: [stage packing, width, row address, 73 stages]

Time occupies the low 10 bits and stage the next seven.
-/
theorem injective : Function.Injective position := by
  intro i j h
  have b := distinguish (n:=17) (1024*i.1.val+i.2.val) (1024*j.1.val+j.2.val)
    (by norm_num; omega) (by norm_num; omega) (congrFun h)
  exact Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))

/--
id: F6144
from: [I0792, F6133]
keywords: [cubic polynomial, probe, prior discrepancy, 24 weights]

The earlier contribution uses none of the fresh 41 probe entries.
-/
theorem separate (z rho eta : E) (w : Tags) (probe : E) :
    Q4Formula.eval z rho eta w (terms r) (known r probe)=
      rest r z rho eta+probe*AffineBatch.form (vec r.data) w := by
  rw [terms,known,unpack,body,rest]
  abel

variable (a : Table) (v : Place → Terms) (x : Point)
structure Layout : Prop where
  first : ∀ j, a.x (position j)=terms (v j)
  second : ∀ j, a.y (position j)=known (v j) (eqWeight x (position j))
  pad : ∀ i, i ∉ Set.range position →
    a.x i=0 ∧ a.y i=fun k => if k=11 then eqWeight x i else 0

def errors (i : Fin 24) : Site → E :=
  fill univ position (fun j => vec (v j).data i)
def weighted (w : Tags) :=
  AffineBatch.form (fun i => project (errors v i) x) w
def contribution (z rho eta : E) :=
  ∑ u, rest (v u) z rho eta

/--
id: F6145
from: [I0792, F6054, F6143]
keywords: [shared probe, time and stage, 24 coefficients, sparse evaluation]

A single point and tags on the 24 sparse tables are sufficient
also when the decoder accepts the full length request.
-/
theorem transpose (w : Tags) :
    (∑ j, eqWeight x (position j)*AffineBatch.form (vec (v j).data) w)=weighted v x w := by
  change (∑ j, eqWeight x (position j)*∑ i, w i*vec (v j).data i)=
    ∑ i, w i*project (errors v i) x
  simp only [errors,atPoint,mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F6146
from: [I0792, F6134, F6141, F6143, F6144, F6145]
keywords: [sum of row checks, padded addresses, exact active slots, accumulator]

Eliminate all 55 padded stages from the sum without dropping
their probe coordinates at a general multilinear point.
-/
theorem equal (ly : Layout a v x) :
    (∑ j, actual a j)=contribution v a.z a.rho a.eta+weighted v x a.tags := by
  have p : (∑ j, actual a j)=∑ j ∈ univ.image position, actual a j := by
    symm
    refine sum_subset (subset_univ _) fun i _ out => ?_
    have m : i ∉ Set.range position := by simpa using out
    obtain ⟨e,f⟩ := ly.pad i m
    rw [actual,e,f,Q4Formula.empty]
  rw [p,sum_image injective.injOn,contribution,← transpose,← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rw [actual,ly.first,ly.second,separate]

/--
id: F6147
from: [I0792, F6051, F6143]
keywords: [active row, output test, sparse table, injection]

The full zero tables include every actual header test.
-/
theorem recover (ok : ∀ i j, errors v i j=0) :
    ∀ u i, vec (v u).data i=0 := by
  intro u i
  have h := ok i (position u)
  rw [errors,atSite _ _ _ injective.injOn (mem_univ u)] at h
  exact h

end
end Akita.Q4Stage
