"""Pass the FlashProve checkout with the published full-size layout."""
import csv, sys
from collections import defaultdict
from pathlib import Path

tiles = defaultdict(list)
for line in (Path(sys.argv[1])/'examples/full-size/config/layout.txt').read_text().splitlines():
    a = line.split()
    if not a or a[0]=='#' or len(a)==6:
        continue
    assert len(a)==14
    link,moment,group,index,r,h,c,w = map(int,a[:8])
    tiles[link,moment,index].append((r,r+2**h,c,c+2**w))

def shape(link,moment,index):
    rects = tiles.pop((link,moment,index))
    rows = max(b for a,b,c,d in rects)
    cols = max(d for a,b,c,d in rects)
    assert sum((b-a)*(d-c) for a,b,c,d in rects)==rows*cols
    for k,(a,b,c,d) in enumerate(rects):
        assert all(b<=e or f<=a or d<=g or h<=c for e,f,g,h in rects[:k])
    return rows,cols

# Read multiplicities from format 11.2 through 11.4, specialized to this example.
G = dict(af0=5,af1=5,af2=5,ad=64,ar=32,b=3)
A = dict(as_=3,ah=64,ao=1,bA=3)
H = dict(hf0=2,hf1=2,hf2=2,hf3=2,hd=32,hr=48,bH=3)
data = []
summary = []
for n in range(1,26):
    kind,reads,borrow = (('H',H,('xbO',2)) if n==25 else
        ('A',A,('qa',9)) if n%2==0 else
        ('G0',dict(G,xbI=4,qa=65,xbO=1),None) if n==1 else
        ('G',dict(G,qa=65,xbO=1),('xbO',3)))
    matrices = {}
    for i,(name,count) in enumerate(reads.items()):
        matrices[name.rstrip('_')] = n,*shape(n,1,i),count
    if borrow:
        name,count = borrow
        src,r,c,_ = last_g[name]
        matrices['xbI' if kind=='G' else 'xbL' if kind=='H' else name] = src,r,c,count
    if kind.startswith('G'):
        last_g = matrices
    nx = u = padded = cells = owned = 0
    for name,(src,r,c,k) in matrices.items():
        nx += k
        u += c*k
        padded += 1<<(r-1).bit_length()
        cells += r*c
        owned += (src==n)*r*c
        data.append([n,kind,src,name,r,c,k,k*c])
    assert shape(n,2,0)==(1,u), (n,u)
    for i,name in enumerate(['ZZ','BZ']):
        r,c = shape(n,3,i)
        data.append([n,kind,n,name,r,c,'',''])
    data.append([n,kind,n,'U3',1,u,'',''])
    summary.append([n,kind,len(matrices),nx,u,128*(nx+padded),owned,cells])
assert not tiles
for name,header,rows in [
    ('arrays','reader,kind,owner,array,rows,cols,reads,U3_entries',data),
    ('segments','reader,kind,NM,NX,U3_length,Q,owned_packed_cells,read_packed_cells',summary)]:
    with (Path(__file__).resolve().parents[1]/'results'/f'flashprove-{name}.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(header.split(','))
        writer.writerows(rows)
print(*map(sum,zip(*(s[2:] for s in summary))))
