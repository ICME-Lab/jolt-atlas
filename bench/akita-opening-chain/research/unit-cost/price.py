"""I0427. Direct score domains at each Akita capacity boundary, one request per slot."""
from collections import defaultdict
from pathlib import Path
import csv, math, subprocess, sys

src=Path(__file__).resolve().parents[2]/'results'
prog=Path(sys.argv[1]).resolve()
out=src/'unit-cost'
out.mkdir(exist_ok=True)
poly=1<<20
U=poly//8
p=(1<<64)-59
def ceildiv(n,d):return (n+d-1)//d
def bits(n):return (max(n,1)-1).bit_length()
def read(path):
    with (src/path).open() as f:return list(csv.DictReader(f))
def save(name,rs):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,rs[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rs)

def radius(w,phase):
    # Ceiling in units of 2^-16, m=32.
    a=65536**2*4295*(int(w)*((1<<phase)+1))**2
    b=4294*32*(1<<(2*(phase-1)))
    v=math.isqrt(a//b)
    r=v+int(v*v*b<a)
    assert (r-1)**2*b<a<=r*r*b
    return r

catalog={}
def plan(w,m):
    if (w,m) not in catalog:
        names=list(read('window-cost/catalog.csv')[0])
        r,=list(csv.reader(subprocess.check_output([prog,str(w),'20',str(m)],text=True).splitlines()))
        assert r[:4]==['trace','1','20',str(m)]
        a=dict(zip(names,[str(w),'20',str(m)]+r[4:],strict=True))
        for old in read('window-cost/catalog.csv'):
            if (old['width'],old['polys'])==(str(w),str(m)):
                assert old==a
        catalog[w,m]=a
    return catalog[w,m]

def tables(name):
    typed=name=='unit-calibration'
    head={r['mode']:r for r in read(name+'/summary.csv')}
    lookup=defaultdict(dict)
    for r in read(name+'/labels.csv'):
        tag=r['mode']
        if tag in ('joint10fit','repair'):continue
        if not typed: head[tag].update(r)
        lookup[tag][int(r['n']) if typed else 0]=int(r['T' if typed else 'first_zero'])
    cases=defaultdict(list)
    for r in read(name+'/trace.csv'):
        if r['mode'] in lookup:
            cases[r['mode'],int(r['offset']),int(r['length'])].append(r)
    for (tag,off,N),part in cases.items():
        assert len(part)==(224 if typed else 28)
        meta=head[tag]
        Q,K=[radius(meta[k],int(meta['phase'])) for k in ('qmax','kmax')]
        cap=(Q+6*65536)*(K+6*65536)//65536**2
        assert max(int(r['q']) for r in part)<=(Q+32768)//65536
        assert max(int(r['k']) for r in part)<=(K+32768)//65536
        assert max(int(r['row_max']) for r in part)<=cap
        g=max(int(r['gap']) for r in part)
        assert g<=2*cap
        labels=lookup[tag]
        high=max(labels.values())
        pairs=448*N*(N+1)//2
        assert N&(N-1)==0 and 65536*pairs<p
        shape=dict(mode=tag,offset=off,length=N,pairs=pairs,peak=g,zero=high,
                   units=len(labels),score_cap=cap,score_bits=1+cap.bit_length())
        # One application output, displaced and row directions, one unit guard.
        cross=16*(2*bits(len(labels)+2) if typed else 8)
        smallest=max(high,g)+1
        endpoints=[i*U for i in range(1,ceildiv(smallest,U)+1)]
        variants=[('bucket',b) for b in endpoints if b>high]
        if high<65536:variants.append(('small',65536))
        variants.append(('full',smallest))
        estimates=[]
        for key,b in variants:
            assert b>high
            J=0
            for r in part:
                T=labels[int(r.get('n',0))]
                L=b-T
                m=max(0,int(r['gap'])-T)//L
                J=max(J,m)
            k=0 if b>g else sum(int(r['ge'+str(b)]) for r in part)
            assert (J==0)==(k==0)==(b>g) and max(J,k)<2**32
            assert max(2*cap+J*(b-t)+b for t in labels.values())<p
            a=bits(pairs)
            body=ceildiv(k*(a+bits(J)),8)
            tight=''
            if not k:
                tight=smallest
            elif typed and b<=U:
                M=1<<(body*8//k-a)
                low=max(int(r['low'+str(b)]) for r in part)
                tight=max(high+1,low+1,*[labels[int(r['n'])]+1+
                     max(0,int(r['gap'])-labels[int(r['n'])])//(M+1) for r in part])
                assert tight<=b
                JJ=max(max(0,int(r['gap'])-labels[int(r['n'])])//(tight-labels[int(r['n'])]) for r in part)
                assert ceildiv(k*(a+bits(JJ)),8)==body
            common=shape|dict(choice=key,B=b,k=k,J=J,position_bits=a,class_bits=bits(J),
                              list_body=body,tight=tight,public=16+body+cross)
            picks=[]
            for w in (8,16):
                words=(448*N)*ceildiv(shape['score_bits'],w)
                ep,hp=ceildiv(words,poly),ceildiv(b,U)
                e,v=plan(w,ep),plan(16,hp)
                sent=sum(int(x[t]) for x in (e,v) for t in ('commitment_B','payload_B'))
                rec=sum(int(x[t]) for x in (e,v) for t in ('first','recursive'))
                data=common['public']+words*(w//8)+b*16
                padded=common['public']+poly*(ep*(w//8)+2*hp)
                picks.append(common|dict(width=w,ep=ep,hp=hp,raw=data,padded=padded,
                                 first_recursive=rec,recipient=common['public']+sent))
            estimates.append(min(picks,key=lambda r:(r['padded'],r['raw'],r['public'])))
        win=min([r for r in estimates if r['choice']=='bucket'],key=lambda r:(r['padded'],r['B']))
        assert all(win['padded']<=r['padded'] for r in estimates)
        yield from estimates
        yield win|dict(choice='selected')

def main():
    arms=['grid-transfer','unit-calibration'] if len(sys.argv)>2 else ['grid-transfer']
    costs=[r for arm in arms for r in tables(arm)]
    save('catalog',[catalog[k] for k in sorted(catalog)])
    save('request',costs)
    by=defaultdict(list)
    for r in costs:
        if r['choice']=='bucket' and r['B']!=U: continue
        by[r['mode'],r['length'],r['choice']].append(r)
    summary=[]
    for (tag,n,key),rows in by.items():
        assert len(rows)==8
        assert len({r['offset'] for r in rows})==8
        report=dict(mode=tag,length=n,choice=key,score_bits=rows[0]['score_bits'],
                 width=rows[0]['width'],ep=rows[0]['ep'],units=rows[0]['units'],
                 peak=max(r['peak'] for r in rows),k=sum(r['k'] for r in rows),
                 list_body=sum(r['list_body'] for r in rows),
                 nonempty=sum(r['k']>0 for r in rows),hp1=sum(r['hp']==1 for r in rows),
                 hp2=sum(r['hp']==2 for r in rows),hp3=sum(r['hp']==3 for r in rows))
        for k in ('padded','recipient','first_recursive','public','raw'):
            report[k+'_mean']=sum(r[k] for r in rows)/8
            report[k+'_max']=max(r[k] for r in rows)
        summary.append(report)
        if n==1024 and key=='selected':
            print(tag,report['score_bits'],report['hp1'],report['hp2'],report['k'],
                  report['padded_mean'],report['recipient_mean'])
    save('summary',summary)
if __name__=='__main__':main()
