"""Compare the independent reader across split, paired and public-tape schedules."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess as sp
import sys

tool,app,work,out=map(Path,sys.argv[1:])
reg0=work/'large/device.reg'
if not __debug__:
    raise RuntimeError("enable assertions")


def check(case,data,strict=True,paired=False,ok=True,reason=None,reg=None):
    with TemporaryDirectory() as d:
        d=Path(d)
        if isinstance(data,bytes):
            (d/'proof').write_bytes(data)
            data=d/'proof'
        if isinstance(case,str):
            name=case
            case=(app/'demo' if case in ('sum','history','space') else work)/(case+'.json')
        else:
            (d/'request.json').write_text(json.dumps(case))
            name,case='modified',d/'request.json'
        mode=('check' if strict else 'report')+('-pair' if paired else '')
        p=sp.run([tool,mode,reg or reg0,case,data],capture_output=True,text=True)
        lines=p.stderr.strip().splitlines()
        print(name,mode,lines[-1],flush=True)
        assert p.returncode==(0 if ok else 1) and ('rejected ' in lines[-1])!=ok,(name,mode,p.stderr)
        if reason:
            assert reason in lines[-1]
        if not strict and ok:
            obj=json.loads(p.stdout)
            print('matched',obj['matches'],'boundary',obj['boundary'],'generated',obj['generated'],
                  'first',obj['first_difference'],'winner',obj['predictions'][0])
            return obj


def word(data,i):
    return int.from_bytes(data[i:i+4],'little')


def flip(data,i):
    return data[:i]+bytes([data[i]^1])+data[i+1:]


def verify():
    fields=int(next(row for row in (out/'detail.log').read_text().splitlines() if row.startswith('ready ')).split()[-2])
    for i,name in enumerate(['history','space']):
        single=(out/f'packed-{i}.bin').read_bytes()
        pair=(out/f'pair-{i}.bin').read_bytes()
        assert (out/f'detail-{i}.bin').read_bytes()==single
        assert word(pair,12)==len(single) and pair[16:16+len(single)]==single
        print('schedules match including paired prefix',name)
        check(name,single)
        check(name,pair,paired=True)
    for label,path,m,b,diff in [
        ('tail','packed-3.bin',1000,True,1000),('early','early-0.bin',11,False,None),
        ('sample','policy-0.bin',None,True,None),('samplelong','top-0.bin',None,True,None)]:
        obj=check(label,out/path,strict=False)
        assert obj['boundary']==b
        if m is not None:
            assert obj['matches']==m and obj['first_difference']==diff
        check(label,out/path,ok=obj['generated'],reason=None if obj['generated'] else 'response or boundary mismatch')
    return fields


def controls(fields):
    single=(out/'packed-0.bin').read_bytes()
    pair=(out/'pair-0.bin').read_bytes()
    h=word(single,8)
    assert word(pair,8)==h
    at=h+16*fields
    edits={'domain':0,'length':8,'trace-root':12,'direction':268,'public-end':h-1,
           'first-field':h,'middle-field':h+8*fields,'last-field':at-1}
    count=word(single,268)
    assert 0<count<2048 and word(single,272)>0
    start=276
    if single.startswith((b'Q4Head36',b'Q4Head37',b'Q4Head38')):
        edits.update({'weight':276,'column':400,'nonce-pad':h+8})
        start+=128
    if single.startswith((b'Q4Head37',b'Q4Head38')):
        # Q4Head37/38 share a fixed prefix. The second guard starts after
        # 3147 fields, regardless of the public fallback length.
        idx=3147
        edits.update({'second-guard':h+16*idx,'second-pad':h+16*idx+8})
    if single.startswith(b'Q4Head38'):
        # Two corrections and the two scalar children at each final layer.
        start_field=idx+1+2*18+256
        width=lambda d:d*d+2*d+3
        for slab,depth in enumerate([28,28,28,27,25]):
            c=start_field+width(depth-1)
            start_field+=width(depth)
            for term,k in zip(['T0','T1','left','right'],[c,c+1,start_field-2,start_field-1]):
                edits[f'slab-{slab}-{term}']=h+16*k
    change=start+count*30+sum(single[start+29:start+30*count:30])*3
    edits.update({'outside':start,'stride':start+5,'energy':start+9,'change':change,'changes':272,
                  'row-total':at-16*(61+84),'row-claim':at-16*(61+32),
                  'row-cubic':at-16*(61+38),'row-last':at-16*62})
    print('fallback and edits',count,word(single,272))
    for i in range(1 if single.startswith((b'Q4Head34',b'Q4Head35',b'Q4Head36',b'Q4Head37',b'Q4Head38')) else 3):
        n=word(single,at)
        print('opening',i,'offset',at,'bytes',n)
        assert 0<n<=1<<23
        edits['opening'+str(i)]=at+4+n//2
        at+=4+n
    assert at==len(single)
    for label,j in edits.items():
        print('edit',label)
        check('history',flip(single,j),ok=False)
    for data in (single[:-1],single+b'\x00',single[:h]+b'\xff'*8+single[h+8:],pair):
        check('history',data,ok=False)
    first=16+len(single)
    for data in (single,flip(pair,8),flip(pair,12),flip(pair,16+h),
                 flip(pair,first),pair[:first]+single[h:],pair[:-1],pair+b'\x00'):
        check('history',data,paired=True,ok=False)
    a=json.loads((app/'demo/history.json').read_bytes())
    check('tail',single,ok=False)
    a['prompt'][4]+=1
    check(a,single,ok=False)
    a=json.loads((work/'sample.json').read_bytes())
    for x in ['seed','key']:
        a['policy']['sample'][x]^=1
        check(a,out/'policy-0.bin',ok=False)
        a['policy']['sample'][x]^=1
    a['policy']='greedy'
    check(a,out/'policy-0.bin',ok=False)
    a['limit']=33
    check(a,out/'policy-0.bin',ok=False)
    short=json.loads((app/'demo/sum.json').read_bytes())
    short['limit']+=1
    check(short,out/'short-0.bin',ok=False)
    with TemporaryDirectory() as d:
        p=Path(d)/'reg'
        p.write_bytes(flip((reg0).read_bytes(),911655))
        check('history',single,ok=False,reg=p,reason='unrecognized model root')
    print('all controls passed')


controls(verify())
