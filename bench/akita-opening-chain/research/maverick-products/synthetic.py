"""Small device control while fetching the public source. Read no model data."""
import ctypes as ct
from pathlib import Path
import trace,dense as d,torch,boundary
from source import Store
from integer_model import Parameters
from integer_model.model import _RangeChecks

torch.cuda.init()
torch.cuda.set_per_process_memory_fraction(0.11)
torch.manual_seed(7)
assert torch.cuda.current_stream().cuda_stream==0
torch.empty(1,device="cuda")
d.lib=ct.CDLL("libcuda.so.1")
d.mod,d.kernels=d.module(Path("model.ptx").read_bytes())
boundary.bind(bytes(32))
store=Store(Parameters.read("policy.txt"))
# Only slot zero is live.
trace.L=1
m=trace.Trace(store)
seq=m.new_sequence()
x=torch.randint(-37,38,(1,1024,5120),device="cuda",dtype=torch.int64)
with torch.inference_mode():
    for l in (0,1):
        store.bank.clear()
        for key,(name,layer,_) in store.order.items():
            if layer!=l:continue
            ne,y,k=store.shape[key]
            w=torch.randint(-4,5,(1,y,k),device="cuda",dtype=torch.int16)
            store.bank[name]=w.expand(ne,y,k)
        m.attention_pass(l,x,seq)
        checks=_RangeChecks(1024,x.device)
        x.copy_(m._feed_forward(l,x[0],checks,m.note)[None])
        assert checks.first_failure() is None
        torch.cuda.synchronize()
        print("synthetic layer",l,m.visits,m.output_count)
    a=trace.collapse(m.claims,1,202048)
    assert a!=[(0,0)] and m.v.count_nonzero().item()>0
    print("synthetic anchor",a,torch.cuda.max_memory_allocated())
