"""Count original layout transitions. Test projected residuals over Akita Q."""
from pathlib import Path
from collections import Counter
from random import Random
from math import log2
p = 2**64-59
rng = Random(1983)
def f(): return rng.randrange(p)
def q(): return (f(),f())
def add(x,y): return ((x[0]+y[0])%p,(x[1]+y[1])%p)
def sub(x,y): return ((x[0]-y[0])%p,(x[1]-y[1])%p)
def scale(x,c): return (x[0]*c%p,x[1]*c%p)
zero = (0,0)
def dot(a,b):
    r = zero
    for x,y in zip(a,b): r=add(r,scale(x,y))
    return r
root = Path(__file__).resolve().parents[4]/'FlashProve/examples'
for example in ['accepted-proof','full-size']:
    life,words = {},Counter()
    for line in (root/example/'config/layout.txt').read_text().splitlines():
        a=line.split()
        if not a or a[0].startswith('#'): continue
        key=tuple(map(int,a[:3]))
        if len(a)==6:
            life[key]=int(a[5])
            width=3 if a[3]=='W' else 1
        else:
            words[key]+=width << (int(a[5])+int(a[7]))
    n=max(k[0] for k in life)
    repeat=sum(life[k]*w for k,w in words.items())
    print(example,'segments',n,'groups',len(life),'transitions',sum(life.values()),
          'words',sum(words.values()),'transit words',repeat,
          'ratio %.5f'%(repeat/sum(words.values())))
    if n==25: assert sum(words.values())==10585335373 and repeat==612387072
    # Random scalar table per group. Three F components of each K equation.
    X = {k:f() for k in life}
    def test(bad):
        c={}
        target=zero
        for i in range(1,n+1):
            row={k:[f(),f(),f()] for k,d in life.items() if i in (k[0],k[0]+d)}
            t=[sum(a[j]*X[k] for k,a in row.items())%p for j in range(3)]
            if i==bad: t[i%3]+=1
            pi=[q(),q(),q()]
            target=add(target,dot(pi,t))
            for k,a in row.items(): c[k]=add(c.get(k,zero),dot(pi,a))
            due=[k for k in c if k[0]+life[k]==i]
            subtotal=dot([c.pop(k) for k in due],[X[k] for k in due])
            target=sub(target,subtotal)
            if not c and target!=zero: return False
        assert not c
        return target==zero
    assert test(0) and all(not test(i) for i in range(1,n+1))
    print('honest accepted, single bad equations rejected',n)
print('conditional interactive bits for 25 projections + 56 sumcheck units',log2(p*p/81))
for h in [10,12,14,16]:
    print('tile rows',2**h,'logical MiB at one byte/digit',2**(h+18-20),'tiles',(3076096+2**h-1)//2**h)
