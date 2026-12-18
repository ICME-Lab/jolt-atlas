import Akita.ProbeSlices

/-! I0702. Integer probes for the two separate alphabets and
the shared dictionary. The address is a free function. -/
namespace Akita.ProbePrice
open ProbeSlices AffineProbes
open SharedDivisor (low)

variable {S K : Type} [Field K] [Fintype S] {T : S → ℤ → K}

/--
id: F5072
from: [I0569, I0700, I0701, I0702, F3836, F5022, F5063, F5065, F5070, O0371, E04984]
keywords: [four functions, first address, affine obstruction, dyadic probes]

Even completely arbitrary single-word functions require at least
four extra values for these first-word maps.
-/
theorem four (two : (2:K)≠0) (u : covers T id (fun _ => 0)) :
    4≤Fintype.card S := by
  obtain ⟨a,b,c,d⟩ := firstRows u
  have key : 5≤Fintype.card S+1 := by
    refine lower (T:=T) (B:=65536) ![id,first 12 4096,first 9 512,first 6 64,first 3 8]
      ![4096,512,64,8,1] ![12,9,6,3,0] two (by unfold low; decide)
      (by unfold low; decide) (by decide) (by decide) ?_
    intro i
    fin_cases i
    · exact address _ _
    · exact a
    · exact b
    · exact c
    · exact d
  omega

/--
id: F5073
from: [I0569, I0697, I0701, I0702, F3836, F5063, F5065, F5071, O0371, E04984]
keywords: [five functions, signed endpoints, second address, affine obstruction]

Both endpoint effects remain necessary in the family even when
only exact ratios are tested.
-/
theorem five (two : (2:K)≠0) (w : covers T (fun _ => 0) id) :
    5≤Fintype.card S := by
  obtain ⟨e,f,g,h,j⟩ := secondRows w
  have key : 6≤Fintype.card S+1 := by
    refine lower (T:=T) (B:=65536) ![id,offset,mark,pair,single,turn]
      ![8,65528,65520,2,1,4] ![3,17,0,1,0,1] two (by unfold low; decide)
      (by unfold low; decide) (by decide) (by decide) ?_
    intro i
    fin_cases i
    · exact address _ _
    · exact e
    · exact f
    · exact g
    · exact h
    · exact j
  omega

/--
id: F5074
from: [I0310, I0375, I0569, I0701, I0702, F3836, F5059, F5063, F5065, F5070, F5071, O0371, E04984]
keywords: [eight functions, joint dictionary, arbitrary table, triangular lower bound]

Sharing a dictionary across both roles saves at most one
function. Even two independently chosen plans per scale suffice
for this obstruction, one per anchored slice.
-/
theorem eight (two : (2:K)≠0) (u : covers T id (fun _ => 0))
    (w : covers T (fun _ => 0) id) : 8≤Fintype.card S := by
  obtain ⟨a,b,c,_⟩ := firstRows u
  obtain ⟨e,f,g,h,j⟩ := secondRows w
  have key : 9≤Fintype.card S+1 := by
    refine lower (T:=T) (B:=65536)
      ![id,first 12 4096,first 9 512,first 6 64,offset,mark,pair,single,turn]
      ![4096,512,64,8,65528,65520,2,1,4] ![12,9,6,3,17,0,1,0,1] two
      (by unfold low; decide) (by unfold low; decide) (by decide) (by decide) ?_
    intro i
    fin_cases i
    · exact address _ _
    · exact a
    · exact b
    · exact c
    · exact e
    · exact f
    · exact g
    · exact h
    · exact j
  omega

end Akita.ProbePrice
