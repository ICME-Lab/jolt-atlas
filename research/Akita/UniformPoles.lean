import Akita.SwapFold

/-! I0723. Only the row coefficients change with the band.
Every signed direction has the same two repeatable virtual queries. -/
namespace Akita.UniformPoles
open SharedDivisor WideLow RegisteredRow
local instance : Fact (Nat.Prime RoundTie.P) := ⟨Carrier.prime64⟩
abbrev W := UpperBank.W

def slot (N : ℤ) (v : Z) := ∃ a : ℤ, low N a ∧ (a:Z)=v
def pair (N t : ℤ) (v : Z) := slot N v ∧ slot N (v+((N-t:ℤ):Z))

/--
id: F5476
from: [I0723, F0049, F4441, F4445]
keywords: [translated interval, guard, equal width, modular lift]

The two same-width tests recover any public shorter interval, also
for a virtual expression with no prior small integer lift.
-/
theorem guard (N t : ℤ) (v : Z) (cap : N ≤ 2^24) (room : 1 ≤ t ∧ t ≤ N) :
    pair N t v ↔ slot t v := by
  constructor
  · rintro ⟨⟨u,hu,eu⟩,⟨z,hz,ez⟩⟩
    have e : (z:Z)=((u+N-t:ℤ):Z) := by
      rw [ez,← eu,show u+N-t=u+(N-t) by ring,Int.cast_add]
    exact ⟨u,(WideLow.lift N t u z cap room hu hz e).1,eu⟩
  rintro ⟨u,hu,rfl⟩
  have h := (WideLow.two N t u room.2).mpr hu
  exact ⟨⟨u,h.1,rfl⟩,⟨_,h.2,by push_cast; ring⟩⟩

def stride (p : Point) := max 1 p.c

/--
id: F5477
from: [I0723, F0049, F0058, F3509, F4016]
keywords: [zero stride, base point, nonzero coefficient, public inverse]

At the first point the upper slot is forced to zero. Assigning
coefficient one there makes every inverse well defined.
-/
theorem invert (p : Point) : (stride p : Z) ≠ 0 ∧
    ∀ a, low p.m a → stride p*a=p.c*a := by
  have hc := (grid p).2.2.2.2.2.2
  unfold stride
  constructor
  · intro h
    have e := Parity.no_wrap (a:=max 1 p.c) (b:=0) (p:=RoundTie.P) (M:=65536)
      (by rw [abs_le]; omega) (by decide) (by norm_num [RoundTie.P]) (by simpa using h)
    omega
  intro a ha
  rcases p.band with ⟨hm,_,_⟩|⟨hm,lo,_,_⟩
  · rw [show a=0 by unfold low at ha; omega,mul_zero,mul_zero]
  have ht := (RadiusLadder.start _ hm).1
  rw [max_eq_right (by omega)]

noncomputable def small (p : Point) (r : Z) :=
  ∃ u, slot B u ∧ pair W p.m ((r-u)/(stride p:Z))

/--
id: F5478
from: [I0723, F0049, F4499, F5476, F5477]
keywords: [small band, virtual upper, biased residual, two alphabets]

One ordinary digit and two wide queries give precisely the registered
interval through band twenty.
-/
theorem first (p : Point) (r : Z) (room : p.k ≤ 20) :
    small p r ↔ slot p.d r := by
  have span : 1 ≤ p.m ∧ p.m ≤ W := by
    rw [p.exp]
    exact ⟨one_le_pow₀ (by decide),pow_le_pow_right₀ (by decide : (1:ℤ) ≤ 2) room⟩
  have inv := invert p
  unfold small
  simp only [guard W p.m _ (by decide) span]
  constructor
  · rintro ⟨_,⟨u,hu,rfl⟩,⟨a,ha,he⟩⟩
    refine ⟨p.c*a+u,(SwapFold.image _ _).mpr ⟨a,u,ha,hu,rfl⟩,?_⟩
    rw [← inv.2 a ha,Int.cast_add,Int.cast_mul,mul_comm, (eq_div_iff inv.1).mp he]
    ring
  rintro ⟨z,hz,rfl⟩
  obtain ⟨a,u,ha,hu,rfl⟩ := (SwapFold.image p z).mp hz
  refine ⟨_,⟨_,hu,rfl⟩,⟨a,ha,?_⟩⟩
  rw [eq_div_iff inv.1,← inv.2 a ha]
  push_cast
  ring

def large (a c : ℤ) (r : Z) :=
  ∃ u e, slot B u ∧ pair B 16 e ∧
    pair W (width a c) (r-((a*c:ℤ):Z)*(u+(B:Z)*e))

/--
id: F5479
from: [I0723, F0049, F4442, F4485, F4486, F5476]
keywords: [dense bank, ordinary high digit, two alphabets, guarded complement]

Testing the bank digit separately allows a uniform ordinary main
word even on the high bands. No canonical choice of split is needed.
-/
theorem second (a c : ℤ) (r : Z) (pos : 1 ≤ a) (room : a*B ≤ W)
    (step : 1 ≤ c ∧ c ≤ B) :
    large a c r ↔ slot (denom a 16 c) r := by
  unfold large
  simp only [guard B 16 _ (by decide) (by decide)]
  constructor
  · rintro ⟨_,_,⟨u,hu,rfl⟩,⟨e,he,rfl⟩,hl⟩
    have hv : low W (u+B*e) := by unfold low W UpperBank.W B at *; omega
    have h : UpperBank.accept a c r (u:Z) (e:Z) :=
      ⟨⟨_,hv,by push_cast; ring⟩,hl⟩
    obtain ⟨v,hv',ht⟩ := UpperBank.reconstruct a c _ _ _ pos room step h
    exact ⟨v,(WideLow.image a 16 c W v pos (by decide) step room).mp ht,hv'⟩
  rintro ⟨v,hv,rfl⟩
  obtain ⟨u,e,hu,he,_,ok⟩ := UpperBank.honest a c v pos room step hv
  exact ⟨_,_,⟨u,hu,rfl⟩,⟨e,he,rfl⟩,ok⟩

noncomputable def accepts (p : Point) (r : Z) :=
  if p.k ≤ 20 then small p r else large (2^(p.k-20)) p.c r

/--
id: F5480
from: [I0723, F0049, F3509, F4484, F5478, F5479]
keywords: [uniform poles, two range types, modular reconstruction, denominator]

The two widths cover the complete ladder with the same tests for
the principal coordinate at every band.
-/
theorem image (p : Point) (r : Z) : accepts p r ↔ slot p.d r := by
  unfold accepts
  split
  · exact first _ _ ‹_›
  rename_i h
  obtain ⟨pos,prod,room,_⟩ := UpperBank.band p.k ⟨by omega,p.bits⟩
  have mp := prod.trans p.exp.symm
  have big : 1 < p.m := by rw [p.exp]; exact one_lt_pow₀ (by decide) (by omega)
  obtain ⟨hm,ha,hb,_⟩ := p.band.resolve_left (by omega)
  have hc := (RadiusLadder.start _ hm).1
  rw [second _ _ _ pos room ⟨by omega,hb⟩]
  unfold denom Point.d RadiusLadder.valueAt
  rw [mp]

/--
id: F5481
from: [I0723, F0049, F3039, F4016, F4421, F4499, F5480]
keywords: [chronological source, exact rounding, Q40, signed high correction]

Before lifting any update, acceptance at the field coordinate is
equivalent to a short source with the required integer rounding.
-/
theorem source (p : Point) (h : ℤ) (X : Z) (short : |h| ≤ 98304) :
    accepts p (SwapFold.residual p h X) ↔
    ∃ x : ℤ, (x:Z)=X ∧ |x| < 2^57 ∧ RadiusCrossing.rn x p.d=h := by
  rw [image]
  constructor
  · rintro ⟨r,hr,eq⟩
    obtain ⟨u,l,hu,hl,rfl⟩ := (SwapFold.image p r).mp hr
    have cap := FinePrefix.candidate p h u l short hu hl
    refine ⟨_,?_,cap.1,cap.2.2⟩
    rw [show p.d*h+p.c*u+l-p.d/2=p.d*h-p.d/2+(p.c*u+l) by ring,Int.cast_add,eq]
    unfold SwapFold.residual
    ring
  rintro ⟨x,rfl,_,hr⟩
  have a := (RadiusCrossing.nearest x p.d h (by have := (grid p).1; omega)).mp hr
  exact ⟨x+p.d/2-p.d*h,by unfold low; omega,by unfold SwapFold.residual; push_cast; ring⟩

end Akita.UniformPoles
