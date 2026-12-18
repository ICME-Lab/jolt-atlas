"""Measure independent GPU searches while only the public limit changes."""
import csv
from pathlib import Path
import json
from statistics import median,mean
import subprocess as sp
import sys

reader,app,work,raw,dest=map(Path,sys.argv[1:6])
at={}
rows=[]
tag=sys.argv[6] if len(sys.argv)>6 else 'limits'
for line in (raw/(tag+'.log')).read_text().splitlines():
    line=line.split()
    if line[0]=='work_index':
        at[int(line[1])]=int(line[2])
    if line[0]=='work_ms':
        stamp=list(map(float,line[1:]))
    if line[0]=='replay':
        assert int(line[1])==len(rows) and int(line[4])==0
        rows.append(dict(limit=1001+len(rows),ms=float(line[2]),size=int(line[3]),
                         guard24=stamp[0],guard22=stamp[1]))
    if line[0]=='phase':
        rows[-1][line[1]]=float(line[2])
assert at[24]==0 and at[22]>0 and len(rows)==24
reg=work/'large/device.reg'
for j,row in enumerate(rows):
    path=raw/f'{tag}-{j}.bin'
    inp=work/('limit'+str(1001+j)+'.json') if j else app/'demo/history.json'
    packet=path.read_bytes()
    assert len(packet)==row['size']
    if tag!='limits':
        assert packet==(raw/f'limits-{j}.bin').read_bytes()
    h=int.from_bytes(packet[8:12],'little')
    for bits in (24,22):
        a=h+16*at[bits]
        nonce=int.from_bytes(packet[a:a+16],'little')
        assert 0<=nonce<2**32-1
        row[f'nonce{bits}']=nonce
    report=json.loads(sp.check_output([reader,'report',reg,inp,path],stderr=sp.PIPE))
    assert report['matches']==1001 and report['predictions']==json.loads(inp.read_text())['response']
    assert report['boundary']==report['generated']==(j==0)
    r=sp.run([reader,'check',reg,inp,path],capture_output=True)
    assert r.returncode==int(j>0) and (not j or b'response or boundary mismatch' in r.stderr)
    row['boundary']=report['boundary']
    row['net']=round(row['ms']-row['guard24']-row['guard22'],6)
    row['total_work']=round(row['guard24']+row['guard22'],6)
with (dest/(tag+'.csv')).open('w') as out:
    writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
for name in ['nonce24','nonce22','guard24','guard22','total_work','range','lookup','net','ms']:
    col=[r[name] for r in rows]
    print(name,*[round(f(col),4) for f in (min,median,mean,max)])
