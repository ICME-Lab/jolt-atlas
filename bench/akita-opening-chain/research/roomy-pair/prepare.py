"""Build an isolated I0223 target using the I0142 field and internal model pipe."""
from pathlib import Path
import shutil,sys
here=Path(__file__).resolve().parent
src,dst=map(Path,sys.argv[1:])
folder=dst/'src/bin'
folder.mkdir(parents=True,exist_ok=True)
for name in ['Cargo.toml','Cargo.lock','src/bin/round.rs.inc']:
    shutil.copyfile(src/name,dst/name)
s=(src/'src/bin/shared.inc').read_text()
s=s.replace('else { DIGITS }','else { 2 * DIGITS }')
s=s[:s.index('fn high_round(')] + 'fn advance_claim(r: E, msg: &[E], goal: &mut E) -> Result<()> {\n' + s[s.index('    let mut v = vec![msg[0]'):]
(folder/'shared.inc').write_text(s.replace('    Ok(r)\n}', '    Ok(())\n}'))
s=(here.parent/'roomy/roomy.rs').read_text()
s=s[:s.index('const TAG:')] + '''const TAG: &[u8] = b"atlas/research/flashprove/roomy/greedy/64/pair/v1";
const PIN: &str = env!("PAIR_PIN");
''' + s[s.index('\nfn read('):]
s=s[:s.index('fn reduce(')] + (here/'pair.inc').read_text() + '\n' + s[s.index('fn anchor('):]
s=s.replace('MATRICES + DIGITS)?','MATRICES + 2 * DIGITS)?')
trace=(here.parent/'qwen-fold/main.rs').read_text().split('fn main() -> Result<()> {\n',1)[1].split('    match std::env::args().nth(2)',1)[0]
s=s.replace('    let args: Vec',trace+'    let args: Vec')
s=s.replace('        let req = read(&mut r, 32)?;\n        let h =', '''        let side = usize::from(read(&mut r,1)?[0]);
        if side > 1 { return Err("bad side".into()); }
        let peer = read(&mut r,32)?;
        let mine = read(&mut r,32)?;
        let req = if side == 0 { [mine,peer] } else { [peer,mine] };
        let h =''')
s=s.replace('reduce(&mut ch, &bind, &h, &mut r, &mut w, None)', 'reduce(&mut ch, &bind, &[(side,h)], &mut r, &mut w, None)')
s=s.replace('&req, &bits','&req[0], &req[1], &bits')
i=s.index('        let req = read(&mut r, 32)?;')
j=s.index('            .cloned()',i)
s=s[:i]+'''        let first=read(&mut r,32)?;
        let start=Instant::now();
        let h=Head::read(&mut r)?;
        let left=h.digits(&mut r)?;
        let req=[first,read(&mut r,32)?];
        let other=Head::read(&mut r)?;
        let d=[left,other.digits(&mut r)?];
        let source = d.iter().flatten()
'''+s[j:]
s=s.replace('reduce(&mut ch, &bind, &h, &mut r, &mut w, Some(&d))','reduce(&mut ch, &bind, &[(0,h),(1,other)], &mut r, &mut w, Some(&d))')
s=s.replace('        let red = ch.narg_string().to_vec();', '''        let red = ch.narg_string().to_vec();
        assert_eq!(red.len(),7184);''')
assert s.count('2 * DIGITS')>=1 and s.count('&req[0], &req[1]')==2
(folder/'pair.rs').write_text(s)
