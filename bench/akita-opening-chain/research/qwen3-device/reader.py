"""Run the independent reader on complete packets and isolated corruptions."""
from pathlib import Path
import copy,csv,hashlib,json,struct,subprocess as sp,sys,tempfile
if not __debug__:raise RuntimeError('enable checks')
exe,reg,pinfile,sample,small,large,source,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
pin=pinfile.read_text().strip()
records=[]
def run(name,op,request,payload,accept,identity=pin):
    f=sp.run([exe,op,reg,identity,request,payload],capture_output=True,text=True,timeout=90)
    assert f.returncode==int(not accept),(name,f.returncode,f.stderr[-140:])
    why=f.stderr.strip().splitlines()[-1] if f.stderr.strip() else ''
    assert accept or why.startswith('qwen3-proof: '),(name,why)
    records.append(dict(name=name,operation=op,accepted=int(accept),reason=why.removeprefix('qwen3-proof: ')))
    return json.loads(f.stdout) if f.stdout.strip() else {}
short=source/'small-0.proof'
top=source/'sample-0.proof'
long=source/'large-0.proof'
x=run('original','verify',small,short,True)
assert run('exact_sample','check',sample,top,True)['report']['generated']
assert not run('evaluation_only','check',large,long,False)['report']['generated']
run('wrong_pin','verify',small,short,False,('0' if pin[0]!='0' else '1')+pin[1:])
packet=short.read_bytes()
with tempfile.TemporaryDirectory() as temp:
    path=Path(temp)/'changed'
    def trial(name,data):
        path.write_bytes(data)
        run(name,'verify',small,path,False)
    def flip(name,index):
        data=bytearray(packet)
        data[index]^=1
        trial(name,data)
    pos=0
    for phase in x['profile']:
        if phase['phase']=='stacked_openings':break
        if phase['phase']=='vocabulary' and packet[8]==2:
            flip('projection_step',pos)
            trial('fixed_layout',packet[:8]+b'\0'+packet[9:pos]+packet[pos+int(x['targets']):])
            trial('small_step',packet[:pos]+b'\0'+packet[pos+1:])
        flip(phase['phase'],pos+phase['bytes']//2)
        pos+=phase['bytes']
    frames=[]
    for label in ('histogram','trace','weights'):
        size=struct.unpack_from('<I',packet,pos)[0]
        frames.append(packet[pos:pos+4+size])
        flip(label+'_length',pos)
        flip(label+'_body',pos+4+size//2)
        pos+=4+size
    assert pos==len(packet)
    trial('frame_order',packet[:pos-sum(map(len,frames))]+frames[1]+frames[0]+frames[2])
    flip('route',8)
    trial('truncated',packet[:-1])
    trial('trailing',packet+b'X')
    for label in ('prompt','response','limit','boundary','key','seed'):
        sample_policy=label in ('seed','key')
        req=json.loads((sample if sample_policy else small).read_bytes())
        if label in ('prompt','response'):req[label][-1]=(req[label][-1]+1)%151936
        if label=='limit':req['limit']+=1
        if label=='boundary':req['prompt'].append(req['response'].pop(0))
        if sample_policy:req['policy']['sample'][label]^=1
        path.write_text(json.dumps(req))
        run(label,'verify',path,top if sample_policy else short,False)
with (out/'reader.csv').open('w') as f:
    w=csv.DictWriter(f,records[0],lineterminator='\n')
    w.writeheader()
    w.writerows(records)
print('accepted',sum(r['accepted'] for r in records),'rejected',sum(1-r['accepted'] for r in records))
