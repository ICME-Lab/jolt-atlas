"""I0535. Fix the three levels used at E=30, in layer then Up, Down, V, O order."""
import sys,csv,hashlib
from pathlib import Path
import numpy as np
folder=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(folder/'folded-prefix'))
import registered as reg
get=reg.read(Path(sys.argv[1]))
d=Path(sys.argv[2])
r=folder.parent/'results/level-model'
proof={(int(x['layer']),x['matrix'],int(x['b'])):x for x in csv.DictReader((r/'blocks.csv').open()) if x['bits']=='10'}
sha=hashlib.sha256()
with (d/'fine').open('wb') as out:
    for layer in range(28):
        def w(key):return get(f'model.layers.{layer}.'+key)
        for tag,weight in [('U',w('mlp.up_proj')*w('post_attention_layernorm')),
                            ('D',w('mlp.down_proj')),('V',w('self_attn.v_proj')*w('input_layernorm')),
                            ('O',w('self_attn.o_proj'))]:
            b=10 if tag in 'UD' else 8
            code=np.ascontiguousarray(np.floor(np.ldexp(weight.astype(float),b+6)+.5),dtype='<i4')
            assert hashlib.sha256(code).hexdigest()==proof[layer,tag,b]['digest']
            sha.update(code)
            out.write(code)
    assert out.tell()==(63<<24)
(d/'pin').write_text(sha.hexdigest()+'\n')
print(sha.hexdigest())
