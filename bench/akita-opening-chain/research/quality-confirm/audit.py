from pathlib import Path
from math import comb
import csv,hashlib,json,sys,re
from decimal import Decimal
import pyarrow.parquet as pq
from transformers import AutoTokenizer
p,cache,checkpoint=map(Path,sys.argv[1:])
def sha(text):return hashlib.sha256(text.encode()).hexdigest()
questions=sorted(pq.read_table(cache/'test.parquet').to_pylist(),key=lambda x:sha(x['question']))
tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
def grade(seq,rec):
    target=questions[int(rec['item'])]
    assert sha(target['question'])==rec['question_sha256']
    truth=int(target['answer'].split('#### ')[-1].replace(',',''))
    stop=seq[-1] in (151643,151645)
    assert not set(seq[:-1])&{151643,151645} and (stop or len(seq)==512)
    answer=tok.decode(seq[:-1] if stop else seq)
    simple=re.findall(r'\\boxed\s*\{([^{}]*)\}',answer)
    term=simple[-1].replace('\\$','').replace('$','').strip() if simple else ''
    num=r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
    literal=re.findall(num,answer)
    box=bool(re.fullmatch(num,term))
    def valid(x):return stop and Decimal(x.replace(',',''))==truth
    assert [int(rec[k]) for k in ('boxed','correct','last')]==[box,box and valid(term),bool(literal) and valid(literal[-1])]
def read(f):return list(csv.DictReader((p/(f+'.csv')).open()))
d=read('items')
a=read('quality')
s=read('summary')
assert len(d)==7441 and len(a)==24 and len(s)==7
base={int(i['item']):i for i in d if i['mode']=='base'}
assert sorted(base)==list(range(256,1319))
D=1<<28
def check(k,n,x,r):
    def toobig(t):
        if t==D:return True
        tail=sum(comb(n,j)*t**j*(D-t)**(n-j) for j in range(x+1))
        return tail*6000<=r*D**n
    assert toobig(k) and not toobig(k-1)
for v in s:
    arm=v['mode']
    group=sorted((x for x in d if x['mode']==arm),key=lambda r:(int(r['prompt']),int(r['item'])))
    assert len(group)==1063
    for j in range(0,1063,16):
        key,kk,seqs,gaps=json.loads((cache/f'{arm}-{j}.json').read_bytes())
        assert key=='eca272df8e3cec914fb3ce26759c9a40083472587132bf51d2d79575f84d20ae' and kk==arm
        for rec,seq,g in zip(group[j:j+16],seqs,gaps,strict=True):
            assert rec['question_sha256']==base[int(rec['item'])]['question_sha256']
            assert len(seq)==int(rec['generated']) and bool(int(rec['stop']))==(seq[-1] in (151643,151645))
            assert hashlib.sha256(b''.join(i.to_bytes(4,'little') for i in seq)).hexdigest()==rec['token_sha256']
            assert rec['gap']==(str(g) if g is not None else '')
            grade(seq,rec)
            assert int(rec['overflow'])==(g is not None and g>=131072)
            assert int(rec['eligible'])==int(rec['correct'])*(g is None or g<131072)
    for k in ['correct','stop','eligible','overflow']:
        assert sum(int(r[k]) for r in group)==int(v[k])
    print(arm,'cache and grades checked',len(group))
    if arm=='base':continue
    r=next(r for r in a if r['mode']==arm and r['judge']=='eligible')
    diff=[int(x['eligible'])-int(base[int(x['item'])]['correct']) for x in group]
    w,l=diff.count(1),diff.count(-1)
    assert w==int(r['gain']) and l==int(r['loss'])
    x=round(float(r['d_upper'])*D)
    z=round(float(r['u_lower'])*D)
    check(x,1063,w+l,1)
    check(D-z,w+l,l,49)
    assert abs(float(r['joint_lower'])-100*x*min(0,2*z-D)/D**2)<1e-12
    # Coefficients via packing a polynomial into a single integer.
    bits=1063*11
    num=l+((1063-w-l)<<bits)+(w<<(2*bits))
    b=(num**1063).to_bytes((2127*bits+7)//8,'little')
    den=1063**1063
    # Read each non-overlapping coefficient directly.
    cum=0
    limits=[]
    for j in range(2127):
        t,bitskip=divmod(j*bits,8)
        val=(int.from_bytes(b[t:t+(bitskip+bits+7)//8],'little')>>bitskip)&((1<<bits)-1)
        cum+=val
        while len(limits)<2 and 40*cum>=(1,39)[len(limits)]*den:
            limits.append((j-1063)*100/1063)
    assert cum==den and all(abs(float(r[k])-q)<1e-11 for k,q in zip(('lo','hi'),limits,strict=True))
    print(arm,v['eligible'],w,l,r['joint_lower'],limits)
