"""Instrument only a staging copy. CUDA events are read after the output barrier."""
from pathlib import Path
import csv, shutil, sys
if not __debug__:raise RuntimeError("enable assertions")
src,dst=map(Path,sys.argv[1:])
if (src/'machine.json').exists():
    out=[]
    for f in sorted(src.glob('*.log')):
        for line in f.read_text(errors='replace').splitlines():
            if line.startswith('detail '):
                _,idx,k,count,ms=line.split()
                out.append(dict(run=f.stem,index=idx,part=k,count=count,ms=ms))
    assert out
    with dst.open('x') as f:
        w=csv.DictWriter(f,out[0],lineterminator='\n')
        w.writeheader();w.writerows(out)
    sys.exit(0)

dst.mkdir(parents=True)
(dst/'build').symlink_to((src/'build').resolve(),target_is_directory=True)
dev=dst/'device'
shutil.copytree(src/'device',dev)
def replace(name,pairs):
    f=dev/name
    s=f.read_text()
    for a,b in pairs:
        assert s.count(a)==1,(name,a,s.count(a))
        s=s.replace(a,b)
    f.write_text(s)

events=r"""
#include <map>
#include <string>
namespace q3 {
struct Mark {
    cudaEvent_t event[2048];
    std::string label[2048];
    int count{};
    void prepare(){
        if(std::getenv("Q3_DETAIL"))for(auto& e:event)GPU(cudaEventCreate(&e));
    }
    void at(cudaStream_t s,std::string key){
        if(!event[0])return;
        need(count<2048,"event count");
        label[count]=key;
        GPU(cudaEventRecordWithFlags(event[count++],s,cudaEventRecordExternal));
    }
    void report(int id){
        std::map<std::string,std::pair<int,float>> totals;
        for(int i=1;i<count;i++){
            float ms=0;
            GPU(cudaEventElapsedTime(&ms,event[i-1],event[i]));
            auto& t=totals[label[i]];
            t.first++;t.second+=ms;
        }
        for(const auto& [key,c]:totals)
            printf("detail %d %s %d %.6f\n",id,key.c_str(),c.first,c.second);
    }
};
static Mark marks{};
}
"""
with (dev/'core.cuh').open('a') as f:f.write(events)
replace('main.cu',[
    ('    Graphs g;', '    marks.prepare();\n    Graphs g;'),
    ('        advice(p,blas,trace,method);', '        marks.at(s,"start");\n        advice(p,blas,trace,method);'),
    ('        if(status[1]||', '        marks.report((step-8)/2);\n        if(status[1]||'),
    ('f.r=ranges(p);','f.r=ranges(p);marks.at(s,"range-weights");'),
    ('f.e=exact(p,single);','f.e=exact(p,single);marks.at(s,"exact");'),
    ('f.o=lookup(p,f.a,late,single,q[0]);','f.o=lookup(p,f.a,late,single,q[0]);marks.at(s,"discharge");'),
    ('f.m=moments(p,f.o);','f.m=moments(p,f.o);marks.at(s,"moments");'),
    ('f.q=matrix(p,f.r,f.e,f.a,f.o,single,q[2]);','f.q=matrix(p,f.r,f.e,f.a,f.o,single,q[2]);marks.at(s,"matrix");'),
    ('bind_all(p,groups,q);','bind_all(p,groups,q);marks.at(s,"trace-bind");')])
def boundaries(name,items):
    f=dev/name
    lines=f.read_text().splitlines()
    new=[]
    matched=set()
    for line in lines:
        new.append(line)
        for k,label in items:
            if line.lstrip().startswith(k):
                assert line.endswith(';') and k not in matched,(line,k)
                matched.add(k)
                new.append(' '*8+'marks.at(p.s,"'+label+'");')
    assert len(matched)==len(items),set(k for k,l in items)-matched
    f.write_text('\n'.join(new)+'\n')
boundaries('inference.cuh',[
    ('direction<<<h.n,256,0,s>>>(h,0','input'),('gemm.product(4,','qkv-gemm'),
    ('qkv<<<','qkv'),('rotate<<<','rotate'),('expand_attention<<<','expand'),
    ('gemm.product(16,h.n','score-gemm'),('soft<<<','soft'),('gemm.product(16,128','context-gemm'),
    ('unhead<<<','unhead'),('gemm.product(2,','out-gemm'),('update<2','att-update'),
    ('direction<<<h.n,256,0,s>>>(h,l*2+1','direction'),('gemm.product(9,','gate-gemm'),
    ('activation<<<','activation'),('gemm.product(6,','down-gemm'),('update<6','ffn-update'),
    ('direction<<<h.n,256,0,s>>>(h,l*2+2','direction2'),('readout_input<<<','readout-input'),
    ('gemm.product(EMB,K,h.n,K,true,model.mat,hv,','logits-gemm'),('leaders<<<','leaders'),
    ('project_readout<<<','project'),('gemm.product(EMB,K,h.n,K,true,model.mat,hv+','coarse-gemm'),
    ('compare_vocab<<<','compare')])
boundaries('advice.cuh',[('source_words<<<','trace-words'),('trace.commit','trace-commit'),
    ('dictionary(p);','dictionary'),('write_rows<<<','serialize'),('count_range(h','range-hist'),
    ('write_root<<<','range-root')])
boundaries('lookup.cuh',[('ff_hist<<<','gate-hist'),('att_hist<<<','att-hist'),
    ('late.commit','hist-commit'),('occurrences<<<','sites'),('fractions<<<','leaves'),
    ('x.point=descend_layer','sites-check'),('table_pairs<<<','table'),('auto last=batch<2>(p,pairs','table-fold')])
boundaries('moments.cuh',[('other(p,a);','other'),('query=dictionary_end','dictionary-end'),
    ('causal_pairs<<<','causal'),('energy_pairs<<<','energy')])
boundaries('sumcheck.cuh',[('four_words<<<','word-base'),('point=parent_layer','word-parent'),
    ('pairs<2><<<1,32,0,p.s>>>(p.emit(2),heap','word-final')])
replace('sumcheck.cuh',[
    ('    copy(p,p.emit(2),heap+2,2);','    marks.at(p.s,C==1?"ascend":"rational-ascend");\n    copy(p,p.emit(2),heap+2,2);'),
    ('        point=descend_layer<C>(p,heap,point,i+(C==1),tag,true);',
     '        point=descend_layer<C>(p,heap,point,i+(C==1),tag,true);\n        marks.at(p.s,std::string(C==1?"product-":"fraction-")+std::to_string(i));')])
boundaries('linear.cuh',[('jumps<<<','trace-forms'),('else batch<2>','trace-product'),
    ('signed_eval(p,trace.source','trace-read')])
