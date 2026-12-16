"""I0518. Match all reduction messages and use the same reader for each pair."""
from pathlib import Path
import csv, hashlib, os, re, statistics, struct, subprocess, sys, time

out=Path(__file__).resolve().parents[2]/'results/lane-gram'
prior=out.parent/'centered-normalization'
def read(name):
    return list(csv.DictReader((prior/(name+'.csv')).open()))
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def digest(a):
    return hashlib.sha256(a).hexdigest()

exe,verify,root=(Path(x).resolve() for x in sys.argv[1:4])
data={(r['case'],r['rule']):r for r in read('reference')}
trust={(r['case'],r['rule']):r for r in read('registered')}
expected={(r['case'],r['mode']):r for r in read('trials')}
fields='setup read io prepare commit support product time_channel transpose scatter opening warm'.split()
fees='peak index_bytes support_bytes side_bytes reply_bytes commitment_bytes reduction_bytes opening_bytes'.split()
os.environ.update(RAYON_NUM_THREADS='4',RUST_MIN_STACK='67108864',VECLIB_MAXIMUM_THREADS='1')
os.chdir(root)
packet=Path('packet')
def measure(binary,action,case,mode):
    k=case,('switch' if mode=='single' else 'old')
    d=data[k]
    r=trust[k]
    read=action=='verify'
    common=[mode,d['t'],d['hp'],root/f"plan-{d['T']}-{d['cols']}.akita",r['pin'],r['receipt']]
    args=[binary,action,root/('public' if read else 'data')/case,*common]
    clock=time.monotonic()
    p=subprocess.run(['/usr/bin/time','-l',*args],capture_output=True,text=True)
    wall=time.monotonic()-clock
    if p.returncode:raise RuntimeError((case,mode,action,p.returncode,p.stderr[:800]))
    rss=int(re.search(r'(\d+)\s+maximum resident set size',p.stderr)[1])
    method,*values=p.stdout.strip().splitlines()[-1].split(',')
    assert method==action
    row=dict(wall=wall,rss=rss,**dict(zip(fields if read else fields+fees,values,strict=True)))
    if read:return row
    payload=packet.read_bytes()
    i=0
    for name in ('commitment','side','reply','reduction','opening'):
        n=struct.unpack_from('<I',payload,i)[0]
        i+=4
        assert n==int(row[name+'_bytes']) and i+n<=len(payload)
        row[name+'_sha']=digest(payload[i:i+n])
        i+=n
    row.update(packet=len(payload),digest=digest(payload))
    assert i==len(payload) and row['packet']==int(expected[case,mode]['packet'])
    return row
def report(rows,pairs):
    outrows=[]
    for case,mode in dict.fromkeys((r['case'],r['mode']) for r in rows):
        matched=[r for r in rows if r['case']==case and r['mode']==mode]
        a=[r for r in matched if r['method']=='prove']
        b=[r for r in matched if r['method']=='gram']
        assert len(a)==len(b)
        item=dict(case=case,mode=mode,n=len(a),packet=a[0]['packet'])
        for field in ['warm','time_channel','rss','wall','v_warm','v_rss']:
            before=[float(r[field]) for r in a]
            after=[float(r[field]) for r in b]
            ratio=[y/x for x,y in zip(before,after)]
            for tag,values in zip(['before','after','ratio'],[before,after,ratio]):
                item[field+'_'+tag]=statistics.median(values)
            item[field+'_min']=min(ratio)
            item[field+'_max']=max(ratio)
        outrows.append(item)
    save('trials',rows)
    save('pairs',pairs)
    save('summary',outrows)
rows=[]
pairs=[]
for case in dict.fromkeys(c for c,r in data):
    for i in range(4):
        order=['legacy','centered','single']
        if i>=2:order.reverse()
        for k,mode in enumerate(order[i%3:]+order[:i%3]):
            methods=['prove','gram']
            if (i+['legacy','centered','single'].index(mode))%2:methods.reverse()
            match={}
            for pos,method in enumerate(methods):
                v=measure(exe,method,case,mode)
                u=measure(verify,'verify',case,mode)
                match[method]=v
                rows.append(dict(case=case,mode=mode,rotation=i,arm=k,pos=pos,method=method,**v,
                              **{'v_'+key:val for key,val in u.items()}))
                print(case,mode,i,method,*(round(float(v[x]),4) for x in ['warm','time_channel']),
                       round(v['rss']/2**30,2),flush=True)
            a,b=match['prove'],match['gram']
            keys=('commitment_sha','side_sha','reply_sha','reduction_sha','opening_sha','digest')
            flags={key:int(a[key]==b[key]) for key in keys}
            assert all(flags[key] for key in keys[:4]),(case,mode,i,flags)
            pairs.append(dict(case=case,mode=mode,rotation=i,**flags))
            report(rows,pairs)
