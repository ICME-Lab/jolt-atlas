from pathlib import Path
import json
base=Path(__file__).resolve().parents[2]/'results'
first=base/'shift-opening/h100'
second=base/'row-sum/h100'
def load(path,name):return json.loads((path/(name+'.json')).read_text())
for name in ['pin.txt','reuse.json','registered.bin']:
    assert (first/name).read_bytes()==(second/name).read_bytes()
a,b=[load(path,'prefix') for path in (first,second)]
assert a['inputs']==b['inputs'] and a['rounds'][:7]==b['rounds']
assert load(first,'machine')==load(second,'machine')
print('scope,passes,source_s,GB_s,prepare_s,registration_s,inferences_s,transition_s,proof_s,online_s,worker_s,GB_read_from_host,peak_allocated_GB,peak_reserved_GB,cgroup_GB,proof_B,large_packet_B,small_packet_B')
for path in first,second:
    def get(k):return load(path,k)
    def secs(k,f):return round(get(k)[f],6)
    replay=path==first
    names=['shift-trace']+['trace']*replay
    stages=['source-audit','registration','shift-memory','transition','capture','opening','completed']
    def peak(field):return round(max(get(k)[field] for k in stages)/1e9,6)
    scans=get('traffic')
    assert set(scans)=={'comparison','shift','first','second'}|({'inference'} if replay else set())
    assert len(get('opening')['scans'])==1
    size=get('audit')['sizes']
    n=get('opening')['proof_bytes']
    assert size[0]==n+4+373*16+(len(get('prefix')['rounds'])+20)*32+(len(get('prefix')['rounds'])+22)*160
    assert size[-1]==size[0]-(len(get('prefix')['rounds'])+22)*32
    print(path.parent.name,len(names),secs('volume','read_s'),secs('volume','GB_s'),
          secs('source-audit','prepared_s'),secs('registration','complete_s'),
          round(sum(get(k)['total_s'] for k in names),6),secs('transition','elapsed_s'),
          secs('opening','elapsed_s'),secs('completed','online_s'),secs('completed','worker_s'),
          round(sum(v['bytes'] for k,v in scans.items() if k!='comparison')/1e9,6),
          peak('allocated'),peak('reserved'),peak('cgroup'),n,max(size),min(size),sep=',')
