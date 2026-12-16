"""Patch the isolated compact author. The control and quartet share the pair algebra."""
from pathlib import Path

src = Path("paired.inc")
src.write_text(src.read_text().split("fn paired(")[0] + 'include!("quartet.rs");\n')
p = Path("main.rs")
p.write_text(p.read_text().replace('"activation" => true,',''))
p = Path("fraction.inc")
s = p.read_text()
for a, b in [
    ("|_, _| {},", "|_, _| {}, None,"),
    ("mut tap: impl FnMut(usize, &[Frac]),",
     "mut tap: impl FnMut(usize, &[Frac]), cut: Option<([E;2],&[Pair])>,"),
    ("let prior = (round == 0)", """if depth+1 == depth_bits && round+1 == depth {
                if let Some((z,pairs))=cut {
                    let (c,[l,r])=transfer_four(ch,stage,&y,x[round],rho,sum,z,pairs,&v)?;
                    let a=ext_challenge(ch,site(stage,depth+2))?;
                    y.insert(0,a);
                    y.push(c);
                    return Ok((y,l.line(r,a),[l,r]));
                }
            }
            let prior = (round == 0)""")]:
    assert s.count(a) == 1
    s = s.replace(a, b)
p.write_text(s)
