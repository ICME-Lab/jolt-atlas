"""Keep the 1024 executed IDs fixed, increase only the public response limit."""
import json
from pathlib import Path
import subprocess as sp
import sys

reader,app,base=map(Path,sys.argv[1:])
original=json.loads((app/'demo/history.json').read_text())
assert original['limit']==len(original['response'])==1001
for limit in range(1002,1025):
    request=base/f'limit{limit}.json'
    request.write_text(json.dumps(dict(original,limit=limit))+'\n')
    ids=request.with_suffix('.ids')
    if not ids.exists():
        assert sp.check_output([reader,'encode',request,ids],text=True).strip()=='1024 1001 1'
    assert ids.read_bytes() == ((base/'history.ids').read_bytes()[:8]+limit.to_bytes(4,'little')+
                                (base/'history.ids').read_bytes()[12:])
