"""I0766, I0768, I0769, I0772. Compare independent process medians to the matched controls."""
import csv
import json
from pathlib import Path
from statistics import median
import sys


def write(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    root=Path(sys.argv[1])
    cases=json.loads((root/'requests.json').read_text())
    assert json.loads((root/'failures.json').read_text())==[]
    assert json.loads((root/'arithmetic.json').read_text())=={str(q['arith']):True for q in cases}
    timings={r['id']:r for r in csv.DictReader((root/'warmed.csv').open())}
    series=list(timings)
    cut=series.index('profile')
    assert series[cut:]==['profile','profile2'] and cut%2==0 and series[0]=='four'
    assert series[cut//2:cut]==[t+'2' for t in reversed(series[:cut//2])]
    activation=[]
    detail=[]
    for case in cases:
        tag=case['id']
        info=[]
        extra={}
        for line in (root/(tag+'.log')).read_text().splitlines():
            row=line.split()
            if not row:continue
            if row[0]=='twist':
                live,degree,primes,planes,basis,eligible,mode=map(int,row[1:])
                assert eligible==int((degree,primes,planes,basis)==(2048,2,1,16))
                assert mode==case['twist']*eligible
                info.append((live,eligible,mode))
            elif row[0]=='detail':
                _,i,key,count,ms=row
                rec=extra.setdefault(key,{})
                assert int(i) not in rec
                rec[int(i)]=(int(count),float(ms))
        assert bool(extra)==bool(case['arith']&64)
        for key,d in extra.items():
            assert sorted(d)==list(range(len(case['inputs']))) and len(set(t[0] for t in d.values()))==1
            detail.append(dict(id=tag,stage=key,calls=d[0][0],ms=round(median(t[1] for i,t in d.items() if i>=2),6)))
        activation.append(dict(id=tag,arith=case['arith'],requested=case['twist'],seen=len(info),
                            eligible=sum(t[1] for t in info),active=sum(bool(t[2]) for t in info),
                            words=sum(t[0]*t[1] for t in info)))
    write(root/'twist.csv',activation)
    write(root/'stages.csv',detail)
    active={a['id']:a['active'] for a in activation}
    deltas=[]
    for tag in series[:cut//2]:
        keys=[tag,tag+'2']
        times=[float(timings[k]['ms']) for k in keys]
        def delta(field):
            return [round(float(timings[x][field])-float(timings[y][field]),6)
                    for x,y in zip(keys,('four','four2'))]
        assert active[keys[0]]==active[keys[1]]
        row=dict(id=tag,active=active[tag],first=times[0],second=times[1],
                 delta1=delta('ms')[0],delta2=delta('ms')[1],tps=round(1001000/median(times),3))
        for field in ['forward','lead','range','prefix','lookup','moments','matrix','trace','openings']:
            row[field]=round(median(delta(field)),6)
        deltas.append(row)
        print(tag,*times,*delta('ms'),row['tps'],row['active'])
    write(root/'matched.csv',deltas)


if __name__=='__main__':
    main()
