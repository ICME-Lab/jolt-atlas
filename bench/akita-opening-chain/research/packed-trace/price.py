"""I0254. Exact per-layer catalog geometry for the biased signed trace."""
from pathlib import Path
import csv,itertools,math,subprocess,sys
exe,root=map(Path,sys.argv[1:])
def planes(b,routed):
    # (plane count, signed bits). Gate uses a +128 offset.
    widths=[(6,27),(1,16),(10,41),(16,23),(16,16),(15,12),(16,13)]
    if routed:widths.extend([(1,19),(5,12)])
    return sum(c*((w+b-1)//b) for c,w in widths)
def out(name,header):
    f=csv.writer((root/(name+'.csv')).open('w',newline='',buffering=1),lineterminator='\n')
    f.writerow(header.split())
    return f
fields='slots routed width planes bits polys padded queries'
metric='digits partials packed images responses first recursive setup commitment_B payload_B catalog_B geometry'
extra='source_B partial_B image_B response_B local_B first24 recursive24 digits24 recipient_B'
rows=out('catalog',fields+' '+metric+' '+extra)
bad=out('declined',fields+' reason')
def run(slots,routed,b,k):
    p=planes(b,routed)
    q=p+7*routed
    m=(slots*p+(1<<k)-1)>>k
    n=20+k
    pad=(m<<k)-slots*p
    key=[slots,routed,b,p,k,m,pad,q]
    result=subprocess.run([exe,str(b),str(n),str(m)],capture_output=True,text=True,timeout=1200)
    if result.returncode:
        bad.writerow(key+[result.stderr.strip().splitlines()[-1]])
        return
    item,=csv.reader(result.stdout.splitlines())
    assert item[:4]==['trace','1',str(n),str(m)]
    a=list(map(int,item[4:-1]))
    assert len(a)==11 and int(item[-1].split('/')[0])==m
    dig,partial,pk,img,z,first,rec,setup,com,pay,cat=a
    assert dig==(m<<n)*int(item[-1].split('/')[5])
    h=160 if slots==24 else 0
    local=16*(q+m)+(32+h)*(10+k)+h
    rows.writerow(key+a+[item[-1]]+[m<<(n+1),16*partial,8*img,4*z,local,first*24//slots,
        rec*24//slots,dig*24//slots,local+pay+com])
for slots in (24,1):
    for b in (13,16,14,12,11,8,15,10,9):
        for routed in range(2):
            for k in range(11 if slots==24 else 8):
                run(slots,routed,b,k)
        print('completed',slots,b)
