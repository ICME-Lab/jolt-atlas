"""I0576. Paired streams at the same seed, with no generation truncation added."""
from pathlib import Path
from decimal import Decimal
from math import comb
import csv,hashlib,json,re,statistics,struct,sys
from transformers import AutoTokenizer
if not __debug__:raise RuntimeError('enable assertions')
out,work,checkpoint=map(Path,sys.argv[1:])
tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
def read(k):return list(csv.DictReader((out/(k+'.csv')).open()))
def save(k,rows):
    with (out/(k+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
items=read('items')
def decode(arm):
    rows=[r for r in items if r['mode']==arm]
    data=[]
    for j in range(0,1063,16):
        key,name,seqs,gaps=json.loads((work/f'{arm}-{j}.json').read_bytes())
        assert name==arm and len(key)==64
        for x,s in zip(rows[j:j+16],seqs,strict=True):
            assert x['token_sha256']==hashlib.sha256(struct.pack(f'<{len(s)}i',*s)).hexdigest()
            stop=s[-1] in (151643,151645)
            assert int(x['stop'])==stop and int(x['generated'])==len(s) and (stop or len(s)==512)
            num=None
            if stop:
                text=tok.decode(s[:-1])
                a=re.findall(r'\\boxed\s*\{([^{}]*)\}',text)
                literal=a[-1].replace('\\$','').replace('$','').strip() if a else ''
                if re.fullmatch(r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?',literal):
                    num=Decimal(literal.replace(',',''))
                assert (num is not None)==int(x['boxed'])
            data.append((x,s,num))
    assert len(data)==len(rows)==1063
    return data
ref=decode('once24')
summary,blocks,pairs=[],[],[]
for arm in dict.fromkeys(x['mode'] for x in items):
    if arm=='once24':continue
    records=[]
    for (x,s,a),(y,t,b) in zip(ref,decode(arm),strict=True):
        assert x['item']==y['item'] and x['question_sha256']==y['question_sha256']
        diff=next((k+1 for k,(i,j) in enumerate(zip(s,t)) if i!=j),0)
        assert bool(diff)==(s!=t)
        u,v=int(x['correct']),int(y['correct'])
        valid=a is not None and b is not None
        same=valid and a==b
        if same:assert u==v
        if u and v:assert same
        if not diff:assert u==v
        records.append(dict(arm=arm,item=x['item'],original=len(s),variant=len(t),first=diff,
                paired=int(valid),same_answer=int(same),right_right=u*v,
                wrong_wrong=(1-u)*(1-v),gain=v*(1-u),loss=u*(1-v)))
    pairs.extend(records)
    first=[r['first'] for r in records if r['first']]
    totals={k:sum(r[k] for r in records) for k in list(records[0])[5:]}
    w,l=totals['gain'],totals['loss']
    assert totals['right_right']+totals['wrong_wrong']+w+l==1063
    p=min(1,2*sum(comb(w+l,k) for k in range(min(w,l)+1))/(1<<(w+l)))
    different_same=sum(r['same_answer'] for r in records if r['first'])
    summary.append(dict(arm=arm,n=len(records),identical=len(records)-len(first),
                first_changed_median=statistics.median(first),same_answer_changed_stream=different_same,
                **totals,paired_sign_p=p))
    for lo,hi in [(1,32),(33,64),(65,128),(129,256),(257,384),(385,512)]:
        z=[r for r in records if min(r['original'],r['variant'])>=lo and (r['first']==0 or r['first']>=lo)]
        changed=sum(lo<=r['first']<=hi for r in z)
        ended=sum(r['first']==0 and r['original']<=hi for r in z)
        blocks.append(dict(arm=arm,start=lo,end=hi,remaining=len(z),first=changed,identical_end=ended))
        assert len(z)==changed+ended+sum(min(r['original'],r['variant'])>hi and (not r['first'] or r['first']>hi) for r in records)
    assert sum(b['first'] for b in blocks if b['arm']==arm)==len(first)
save('paths',pairs);save('milestones',blocks);save('streams',summary)
