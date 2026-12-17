"""Check each actual draw and reprice the application under the same ideal-owner model."""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
import csv,math,sys,gzip,hashlib
if not __debug__:raise RuntimeError('enable checks')
raw,dst=map(Path,sys.argv[1:])
models=Path(__file__).resolve().parent.parent/'qwen3-soundness'
cost=(models/'ledger.py').read_text()
owner=(models/'owners.py').read_text()
def read(stem):return list(csv.DictReader((dst/(stem+'.csv')).open()))
def save(stem,rows):
    with (dst/(stem+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
# Preserve the previous ledger labels as event keys even if the lines moved.
def build(arm):
    hide=arm in ('hidden','slack','price','gaps','counts','cover','tree','wide','stride','packed','joined','weighted','contracted')
    extra=hide or arm in ('final','box','four','eight')
    count=dict(four=4,eight=8).get(arm,0)
    f=arm=='factored' or extra
    reduced=arm in ('interval','factored') or extra
    planes=470 if hide else 456+count if extra else 455 if reduced else 453 if arm=='center' else 451
    words=959 if hide else 944+count if extra and arm!='final' else 943 if reduced else 1023 if arm=='center' else 1021
    s=cost[cost.index('p = 2**64'):cost.index('calls = defaultdict')]
    s+=owner[owner.index('def prices'):owner.index('profiles = []')]
    def change(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    change('4*57+2*112+5*84+149',str(words))
    change('2*451',f'2*{planes}')
    change('assert sum(2**d for d in r) == 2**(20+b)',
           'assert words*1024*n <= sum(2**d for d in r) <= 2**(20+b)')
    change('nr = n*2**20','nr = sum(2**d for d in r)')
    if reduced:change("draw('moments','moments.rs:167',672*t)",'')
    if f:
        change("'linear.rs:79',57*t","'linear.rs:79',57+t")
        change("'vocab.rs:240',2**18","'vocab.rs:240',1024")
        change('(42,896*t)','(42,896+t)')
        change("'moments.rs:166',114*t","'moments.rs:166',114+t")
        for k in ['linear.rs:79','vocab.rs:240','moments.rs:166']:
            change("'"+k+"':1","'"+k+"':2")
        change('int(costs[\'all_units\'])-1','int(costs[\'all_units\'])-1+3')
    if extra:
        change("draw('prescribed','linear.rs:97',10)",'')
        change("draw('prescribed','linear.rs:98',targets)",'')
        change("'moments.rs:166',114+t","'moments.rs:166',116+t")
        change("'moments.rs:186',394,394","'moments.rs:186',396,396")
        change('- 17 - (9+b+8 if vectors else 0)','- 17 - (9+b+8 if vectors else 0) - (2 if vectors else 11)')
    if hide:
        change("'moments.rs:166',116+t",f"'moments.rs:166',{4934 if arm in ('slack','price','gaps','counts','cover','tree','wide','stride','packed','joined','weighted','contracted') else 4820}+t")
        change("'moments.rs:186',396,396","'moments.rs:186',410,410")
    if arm in ('counts','cover','tree','wide','stride','packed','joined','weighted','contracted'):
        # The fixed table and the public part are bound before all four coordinates.
        change("    for _ in range(2):\n        draw('range poles','ranges.rs:276')",
               "    draw('range poles','ranges.rs:276',4)")
        change("    for _ in ranges:\n        draw('range terminals'", """    r = min(6,b)
    draw('count roots','count vector',r,1<<r)
    for j in range(16):
        layer('count',r+j,1)
        draw('count','gkr.rs:177')
    draw('count terminal','ranges.rs:316')
    for _ in ranges:
        draw('range terminals'""")
        change("'device.rs:117',27,2*470","'device.rs:117',27,2*(470+min(32,2048>>b))")
        change("rp = F((nr-1)**2,q)","""digits = min(32,n//2)
    degree = 65536*((1<<digits)-1)+(nr if digits<32 else 0)
    assert degree < 2**48
    rp = F(degree**2,q)
    rc.append(min(6,b)+3*(16*min(6,b)+120)+16)""")
        change("'ranges.rs:276':F(costs['range_pair'])","'count vector':min(6,b),'ranges.rs:276':F(costs['range_pair'])")
    if arm in ('wide','stride','packed','joined','weighted','contracted'):
        # F4321. Use the largest public high mass permitted at the given height.
        change("degree = 65536*((1<<digits)-1)+(nr if digits<32 else 0)\n    assert degree < 2**48",
            """degree = 65536*((1<<digits)-1)+(nr if digits<32 else 0)
    if b>=8:
        degree += 262144*((1<<24)-1)+((149*1024*n)>>24)*(1<<24)
        assert 2**48<degree<2**49 and degree**2*2**159<q**2
    else:assert degree<2**48""")
        assert s.count("min(6,b)")==4
        s=s.replace("min(6,b)","(8 if b>=8 else min(6,b))")
        change("470+min(32,2048>>b)","470+((8192>>b) if b>=8 else min(32,2048>>b))")
    if arm in ('stride','packed','joined','weighted','contracted'):
        change("'moments.rs:166',4934+t","'moments.rs:166',4991+t")
        change("    batch('trace',v,2,", """    pending += 16
    batch('stride',6+b,2)
    draw('stride endpoints','stride mix',2,2)
    batch('trace',v,2,""")
        change('trace=2*v, high=', 'trace=2*v, stride=2*(6+b)+1, high=')
        change("'moments.rs:186':1","'moments.rs:186':1,'stride mix':1")
    if arm=='tree':
        a='    pending += 16*25*(2+8)'
        block=s[s.index('    for d in fractions:'):s.index("    draw('dictionary','dictionary.rs:187')")]
        change(a,a+"\n    draw('public dictionary','public projection',25)\n"+block.replace('in fractions:', 'in [23]:').rstrip())
        # 1 projection unit and 3*276 + 2*23 + 1 for the independent tree.
        change("dictionary=1+2*18","dictionary=1+2*18+1+875")
        change("'count vector':min(6,b)","'public projection':1,'count vector':min(6,b)")
    if arm in ('packed','joined','weighted','contracted'):
        u,v=(29,27) if arm=='packed' else (30,28)
        change('r = pieces(words,1024*n,27)', f'r = pieces(words,1024*n,{u})')
        i=s.index('    f = []',s.index('def trees('))
        j=s.index('    assert words*1024*n',i)
        s=s[:i]+f'    f = pieces(84*n*1024+224*n*(n+1),1,{v})\n'+s[j:]
        # Nonzero poles let the reader cancel these public factors first.
        change('nr = sum(2**d for d in r)','nr = sum(2**d for d in r) - (64*2**20 if n==1024 else 0)')
    if arm in ('weighted','contracted'):
        change("for _ in range(depth):\n            draw(phase,'gkr.rs:125',fields=3)",
               "for i in range(depth):\n            draw(phase,'gkr.rs:125',fields=1 if i==0 else 2)")
        change("layer('range',j,1)","layer('range',min(j,d-1),1)")
        change("3*d*(d+1)//2+d+1","d*(d+1)-2+d+1")
        change("3*d*(d+1)//2+2*d+1","d*(d+1)+2*d+1")
        change("3*(16*","2*(16*")
        change("3 if src=='gkr.rs:125'","2 if src=='gkr.rs:125'")
    if arm=='contracted':
        change("draw('row','matrix.rs:258',2*783,3*783)",
               "batch('term',8,2)\n    draw('term','matrix.rs:258',1,1)")
        change("draw('column','matrix.rs:314',867,3*867+737)",
               "draw('column','matrix.rs:314',1,737)")
        change("matrix=2*(3*10+1)","matrix=2*(3*10+1)+2*8")
    env=dict(math=math,F=F,defaultdict=defaultdict)
    exec(s,env)
    return env
checks=[];profiles=[]
for arm in dict.fromkeys(r['arm'] for r in read('verified')):
    env=build(arm)
    for b in range(4,11):
        for j in range(b+1):
            for vectors in (True,False):
                groups,steps=env['prices'](2**b,2**j,vectors)
                peak=max(g[1] for g in groups)
                profiles.append(dict(arm=arm,positions=2**b,targets=2**j,vectors=int(vectors),
                    groups=len(groups),steps=steps,peak=peak,site=next(g[0] for g in groups if g[1]==peak),
                    peak_bits=env['bits'](peak/env['q']),sum_bits=env['bits'](sum(g[1] for g in groups)/env['q'])))
    for r in read('verified'):
        if r['arm']!=arm:continue
        k=r['case']
        live,targets,prefix,app=map(int,(r['sources'],r['targets'],r['prefix'],r['first_app']))
        vec=k!='basefresh'
        lanes=1 if k in ('vfresh','basefresh') else 2
        data=gzip.decompress((raw/(arm+'-'+k+'.gz')).read_bytes())
        calls=[tuple(map(int,l.split())) for l in data.splitlines()]
        expected=[]
        for phase,(offset,inc,n,src) in env['schedule'](live,targets,prefix):
            if vec:n={'linear.rs:97':1024,'joint.rs:36':1<<max(4,env['height'](live)),'joint.rs:39':1024}.get(src,n)
            expected.append((offset,inc,n))
        assert len(calls)==lanes*len(expected),(arm,k,len(calls),len(expected))
        for i,(a,b) in enumerate(zip(calls,expected*lanes,strict=True)):
            assert a==b,(arm,k,i,a,b)
        assert expected[-1][0]-prefix==app
        groups,steps=env['prices'](live,targets,vec)
        bulk=sum((n+7)//8 if n>6 else 0 for _,_,n in expected)
        assert len(expected)+bulk==steps
        assert sum(inc>0 for _,inc,_ in expected)==len(groups)
        mode='vectors-split' if k=='vfresh' else 'split' if k=='basefresh' else 'pair-'
        setups=[s for s in read('setup') if s['arm']==arm and int(s['sources'])==live and
                int(s['targets'])==targets and s['method'].startswith(mode)]
        assert setups and all(int(s['fields'])*16==app for s in setups)
        checks.append(dict(arm=arm,case=k,lanes=lanes,app_B=app,draws=len(expected),groups=len(groups),
                        elements=sum(n for _,_,n in expected),bulk=bulk,steps=steps,peak=max(g[1] for g in groups),
                        full_schedule_sha256=hashlib.sha256(data).hexdigest()))
    print(arm,[(x['elements'],x['steps'],x['peak']) for x in checks if x['arm']==arm and x['case'] in ('vfresh','basefresh')])
save('challenges',checks)
save('prices',profiles)
