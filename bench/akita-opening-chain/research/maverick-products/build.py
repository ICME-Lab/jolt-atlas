"""Build the model-opening checker with the public GGUF identity and eight real source blocks."""
from pathlib import Path
import shlex,subprocess,sys
base=Path(__file__).resolve().parent.parent/"model-opening"
src,work=map(lambda x:Path(x).resolve(),sys.argv[1:])
work.mkdir(parents=True,exist_ok=True)
rs=(base/"opening.rs").read_text()
rs=rs.replace("I0233/full-registered-root/v1","I0234/GGUF/v1/8eb2316c2e8b1566df6e50d11052113ba232f777aa0dd1b6c59969b0a9ffc392")
a=rs.index("    cases.into_par_iter()")
b=rs.index("        let mut total",a)
rs=rs[:a]+'''    let raw=receive(cases.len()*S*D*2);
    let blocks=raw.as_chunks::<2>().0;
    cases.into_par_iter().enumerate().for_each(|(slot,(m,b,row,k))| {
'''+rs[b:]
rs=rs.replace("let w = i128::from(word(j as u32 ^ salt) % 8191) - 4095;",
              "let w=i128::from(i16::from_le_bytes(blocks[slot*S*D + j - b*S*D]));")
assert "word(" not in rs and "I0234/GGUF" in rs
(work/"real.rs").write_text(rs)
s=(base/"build.sh").read_text().splitlines()
s=[x for x in s if "fn word(" not in x]
s[3]="here="+shlex.quote(str(base))
(work/"build.sh").write_text("\n".join(s).replace('"$here/opening.rs"','"$work/real.rs"')+"\n")
subprocess.run(["bash",work/"build.sh",src,work],check=True)
