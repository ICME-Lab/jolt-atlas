import Akita.Q4Formula

/-! I0792. Degree after any number of partial substitutions.
A precomputed public array occupies a single multilinear slot. -/
namespace Akita.Q4Degree
open Q4Clauses Q4Formula Q4Field Q4Cube Finset Suffix
open scoped Q4Field
noncomputable section
variable {n d : ℕ} {f g : Fn E n}

/--
id: F6135
from: [I0792, F5942, F5944, F5945]
keywords: [coordinate degree, difference, common bound]

The degree bound also holds for signed differences.
-/
theorem minus (a : Low d n f) (b : Low d n g) : Low d n (fun t => f t-g t) := by
  simpa only [mul_neg_one,sub_eq_add_neg] using a.add (b.mul (constant (-1)))

variable {v : V E n → Words} {p : V E n → Known}
variable (x : ∀ i, Low 1 n (fun t => v t i)) (y : ∀ i, Low 1 n (fun t => p t i))
def inputs (v : V E n → Words) (p : V E n → Known) (t : V E n) := decode (v t) (p t)

include x in
/--
id: F6136
from: [I0792, F5946, F5945, F6124]
keywords: [linear combination, selector, first stride, 13 entries]

Summing the 13 selector inputs with any constant coefficients
preserves multilinearity.
-/
theorem terms (p : V E n → Known) :
    Low 1 n (fun t => Q4Clauses.total (inputs v p t)) ∧
    Low 1 n (fun t => M (inputs v p t)) ∧ Low 1 n (fun t => F (inputs v p t)) := by
  refine ⟨sumLow univ (fun i t => (inputs v p t).a i) (fun i _ => x (Fin.castAdd 19 i)),
    sumLow univ (fun i t => (inputs v p t).a i*(Q4Band.band i:E)) ?_,
    sumLow univ (fun i t => (inputs v p t).a i*(RadiusLadder.initial (Q4Band.band i):E)) ?_⟩
  · exact fun i _ => (x (Fin.castAdd 19 i)).mul (constant _)
  · exact fun i _ => (x (Fin.castAdd 19 i)).mul (constant _)

include x y in
/--
id: F6137
from: [I0792, F6136, F6135, F6128]
keywords: [quadratic clauses, arbitrary prefix, actual coefficients, eleven conditions]

Each of the eleven remaining terms is at most quadratic. In
particular the zero-sum condition on inactive records is masked
by one linear factor.
-/
theorem eleven (i : Fin 11) :
    Low 2 n (fun t => tests (inputs v p t) i) := by
  obtain ⟨sel,m,f⟩ := terms x p
  have step := minus m (y 0)
  have c := (x 13).add (y 0)
  have bit := minus c ((constant 2).mul (x 15))
  have a := minus (x 16) step
  have u := ((x 21).mul (constant 16777216)).add (x 22)
  have l := ((x 25).mul (constant 16777216)).add (x 26)
  have e := (y 0).mul (constant eps)
  have s := ((((((((x 13).add (x 15)).add (x 18)).add (x 19)).add (x 20)).add
    (x 21)).add (x 22)).add (x 25)).add (x 26)
  have one := (constant (n:=n) (1:E)).mono (show 0≤1 by decide)
  have h : 1≤2 := by decide
  fin_cases i
  · exact (minus sel (y 0)).mono h
  · exact (minus (minus (x 13) f) (x 14)).mono h
  · exact minus ((minus (x 16) ((y 0).mul (constant 65536))).mono h) (c.mul step)
  · exact bit.mul (minus bit one)
  · exact minus ((x 17).mul ((y 1).add c)) ((y 14).mono h)
  · exact minus (((x 16).mul (x 21)).add ((x 23).mono h)) (e.mono h)
  · exact minus (minus ((x 16).mul (x 22)) (((x 23).mul (constant 16777216)).mono h))
      ((x 24).mono h)
  · exact minus ((a.mul (x 25)).add ((x 27).mono h)) (e.mono h)
  · exact minus (minus (minus (((x 27).mul (constant 16777216)).mono h) (a.mul (x 26)))
      ((x 28).mono h)) ((y 0).mono h)
  · exact (minus (minus (((x 19).add (x 20)).mono h)
      (step.mul ((minus (y 13) (x 18)).add (y 12)))) (l.mono h)).add (u.mono h)
  · exact (minus one (y 0)).mul s

include x y in
/--
id: F6138
from: [I0792, F5946, F6137]
keywords: [selector bit, quadratic, 24 tests, shared challenge]

The same bound holds for the actual linear combination of all
24 checks, retaining the original Booleanity terms.
-/
theorem combined (w : Tags) :
    Low 2 n (fun t => AffineBatch.form (vec (inputs v p t)) w) := by
  have q (i : Fin 24) : Low 2 n (fun t => vec (inputs v p t) i) := by
    refine Fin.addCases (m:=13) (n:=11)
      (motive:=fun j => Low 2 n (fun t => vec (inputs v p t) j)) ?_ ?_ i
    · intro j
      simp only [vec,Fin.append_left]
      have a := x (Fin.castAdd 19 j)
      exact a.mul (minus a ((constant (1:E)).mono (by decide)))
    intro j
    simp only [vec,Fin.append_right]
    exact eleven x y j
  exact sumLow univ (fun i t => w i*vec (inputs v p t) i)
    fun i _ => (constant _).mul (q i)

include x y in
/--
id: F6139
from: [I0792, F6138, F6136, F6135, F6133]
keywords: [cubic degree, actual 47 positions, direction product, precomputed routes]

Each of the 47 input arrays must be multilinear. The complete
reader polynomial then has individual degree at most three.
-/
theorem cubic (z rho eta : E) (w : Tags) :
    Low 3 n (fun t => Q4Formula.eval z rho eta w (v t) (p t)) := by
  have l : 1≤2 := by decide
  have k : 2≤3 := by decide
  have N := minus (y 13) (x 18)
  have U := ((x 21).mul (constant 16777216)).add (x 22)
  have cr := (constant (inc Q4Band.half)).mul
    (minus (minus ((x 16).mul (minus (y 12) N)) (U.mono l)) ((x 19).mono l))
  have fl := (((constant (inc Q4Band.half)).mul
    (minus (x 16) ((x 13).add (y 0)))).add (x 15)).add (y 3)
  have term := (x 17).mul (minus (minus ((((y 5).mul (constant z)).mul (x 30)).add
    ((y 4).mul (x 31))) ((y 6).mul fl)) ((y 7).mono l))
  have last := ((y 10).mul (((constant rho).mul (y 9)).add
    ((constant eta).mul (minus ((x 16).add (y 2)) ((constant z).mono (by decide)))))).mul (x 29)
  have b := (y 9).mul (cr.add (((constant z).mul N).mono l))
  have h := (y 11).mul (combined x y w)
  exact minus (((h.add b).add (((y 8).mul (terms x p).2.1).mono k)).add term) last

end
end Akita.Q4Degree
