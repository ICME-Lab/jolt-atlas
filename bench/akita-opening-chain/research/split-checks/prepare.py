"""Generate public application schedules and install I0210 in a disposable I0207 build."""
import csv, hashlib, shutil, struct, subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'round-prices'))
from charges import classify
src, profiles, dest = map(Path, sys.argv[1:])
dest.mkdir()
for name in ('Cargo.toml','Cargo.lock'):
    shutil.copyfile(src/name, dest/name)
shutil.copytree(src/'src', dest/'src')
dest = dest/'src'
with (here/'../../results/guard-budget/application.csv').open() as f:
    control = list(csv.DictReader(f))

def schedule(w, g, mode):
    k = w.bit_length()-1
    parts = {'reduction':bytearray(), 'qa-products':bytearray(), 'products':bytearray()}
    def emit(stage, rnd, elements, d):
        out.extend(struct.pack('<IIII', stage, rnd, elements, d))
    for r in control:
        p = r['part']
        out = parts[p]
        s,j,n,d,e = (int(r[key]) for key in ('stage','round','elements','loss','extra'))
        if mode=='-dt' and r['category']=='assumed':
            _,d,e = classify(p,s,j,n)
        if r['category']=='early' and k:
            d = (1 << (28-k))-1
        if r['category']=='late':
            if mode=='-gt':
                emit(12601,0,1,32)
            n,d = g, (28//g << 23) + 65536
        if (p,s)==('products',3030):
            n=d=255*w
            if mode=='-a':
                d=17
            if mode in ('-c','-t','-dt','-gt'):
                n,d = 39,13
        if mode and (p,s,j,n) in {
                ('reduction',4,1,1024),('reduction',0,4,9510),
                ('products',3020,0,1024),('products',12101,0,719)}:
            if mode in ('-t','-dt','-gt'):
                d=(n.bit_length()+1)//2
                n=3*d
            else:
                d=1
        # Each new count level adds a quadratic round at every remaining depth.
        # The last interpolation moves to the new end. Upper cuts lose levels.
        if p=='qa-products':
            if s==14700:
                n=d=2+k
            if 14701 <= s <= 14700+2+k:
                continue
            base,height=9700,23
        elif p=='products':
            if k and s==102 and j==0:
                emit(100,1,k,k)
            if 101 <= s <= 100+k:
                continue
            base,height=3100,21
        else:
            emit(s,j,n,d+e)
            continue
        if s==base:
            n=d=n+k
        if base<s<=base+height:
            assert not e
            if j==height:
                emit(s+k,height+k,1,1)
            else:
                emit(s+k,j,n,d)
                if j==s-base-2:
                    for t in range(k):
                        emit(s+k,j+1+t,1,2)
            continue
        emit(s,j,n,d+e)
    return parts

with (dest/'split.inc').open('w') as f:
    print('const OPTIONS: &[Split] = &[',file=f)
    for path in sorted(profiles.glob('w[124]g*-20.akita')):
        name=path.name.split('-')[0]
        w,g=map(int,name[1:].split('g'))
        assert w in (1,2,4) and g in (1,4,7,14,28)
        h=hashlib.sha3_256()
        for b in (b'atlas/qwen3-q10/grouped-root/v1',path.read_bytes()):
            h.update(struct.pack('<Q',len(b))+b)
        layout=name
        for mode in ('', '-a', '-c', '-t', '-dt', '-gt'):
            name=layout+mode
            plans=[]
            for part,raw in schedule(w,g,mode).items():
                if w==g==1 and not mode:
                    assert raw==(src/'src'/(part+'.bin')).read_bytes()
                file=name+'-'+part+'.bin'
                (dest/file).write_bytes(raw)
                plans.append(f'include_bytes!("{file}")')
            print(f'Split {{ name:"{name}", windows:{w}, groups:{g}, pin:"{h.hexdigest()}", plans:[{",".join(plans)}] }},',file=f)
    print('];',file=f)
shutil.copyfile(here/'tensor.inc', dest/'tensor.inc')
subprocess.run(['git','apply','--no-index','-p1',here/'split.patch'],cwd=dest,check=True)

p=dest/'qa.rs'
mark='        let addresses = if prove && d.selected {'
assert p.read_text().count(mark)==1
p.write_text(p.read_text().replace(mark,(here/'example.inc').read_text()+mark))
