"""Fine CUDA events in separate, unpaired binaries only."""
from pathlib import Path


def instrument(files):
    for name in list(files):
        if name.startswith('app/'):
            files['probe/'+name[4:]]=files[name]
    template=(Path(__file__).parent.parent/'qwen3-device/detail.py').read_text()
    marks=template.split('events=r"""')[1].split('"""')[0].replace('Q3_DETAIL','Q4_DETAIL').replace('namespace q3','namespace q4')
    files['probe/core.cuh']+=marks.encode()

    def sub(name,pairs):
        name='probe/'+name
        text=files[name].decode()
        for old,new in pairs:
            assert text.count(old)==1,(name,old)
            text=text.replace(old,new)
        files[name]=text.encode()

    def after(name,pairs):
        file='probe/'+name+'.cuh'
        lines=files[file].decode().splitlines()
        out=[]
        for line in lines:
            out.append(line)
            for word in list(pairs):
                if line.lstrip().startswith(word):
                    assert line.endswith(';'),line
                    out.append('        marks.at(p.s,"'+pairs.pop(word)+'");')
        assert not pairs,(name,pairs)
        files[file]=('\n'.join(out)+'\n').encode()

    sub('main.cu',[
        ('    Graphs g;', '    marks.prepare();\n    Graphs g;'),
        ('        infer(p,blas);','        marks.at(s,"begin");\n        infer(p,blas);'),
        ('        if(status[1]||','        if(marks.count)marks.report((step-7)/2);\n        if(status[1]||'),
        ('f.r=ranges(p,src);','f.r=ranges(p,src);marks.at(s,"counts");'),
        ('f.a=directions(p,f.r);','f.a=directions(p,f.r);marks.at(s,"prefix");'),
        ('f.e=exact(p,single);','f.e=exact(p,single);marks.at(s,"exact");'),
        ('late,single,q[0]);','late,single,q[0]);marks.at(s,"discharge");'),
        ('f.m=moments(p,f.r,f.o);','f.m=moments(p,f.r,f.o);marks.at(s,"moments");'),
        ('single,q+2);','single,q+2);marks.at(s,"matrix");'),
        ('bind_all(p,groups,q);','bind_all(p,groups,q);marks.at(s,"bind");')])
    after('inference',dict(zip([
        'auto d=words(p,gemm,hv,l,false','word_qkv<<<','rotate<<<','unpack_qkv<<<','gemm.product(32,T,T',
        'narrow_soft<128>','gemm.product(32,128','transpose_heads<<<','expand_weights<<<blocks(4096',
        'gemm.product(1,H,T,4096','update<<<blocks(T*H),256,0,s>>>(state,y,nullptr',
        'direction<true><<<T,K,0,s>>>(2*l+1','auto d=words(p,gemm,hv,l,true','word_activate<<<',
        'expand_weights<<<blocks(F*H','guard_down<<<','gemm.product(1,H,T,F',
        'update<<<blocks(T*H),256,0,s>>>(state,y,base','direction<true><<<T,K,0,s>>>(2*l+2',
        'bank_pack<<<','readout_input<<<','gemm.product(1,PAD,T,H,true,w,hv','leaders<<<',
        'gemm.product(1,PAD,T,H,true,w,coarse','list_edges<<<'],
        'qkv-matrix qkv rotate unpack score-gemm soft av-gemm transpose out-expand out-gemm out-update direction1 ff-matrix activate down-expand guard down-gemm ff-update direction2 bank tied-expand tied-gemm leaders screen-gemm gaps'.split(),strict=True)))
    after('lead',{'exterior(p':'exterior','row_witness<<<':'rows','histogram<16':'hist16','histogram<20':'hist20',
        'ordinary_source<<<':'signed','count_bits<20':'bits','trace.commit':'commit','lead_bytes<<<':'early'})
    after('sumcheck',{'four_words<<<':'four','point=parent_layer':'parents','nine<<<':'nine',
        'second,point+2,after3':'restore','auto v=start_words':'words'})
    sub('sumcheck.cuh',[
        ('    copy(p,p.emit(2),heap+2,2);','    marks.at(p.s,C==1?"product-tree":"fraction-tree");\n    copy(p,p.emit(2),heap+2,2);'),
        ('        point=descend_layer<C>(p,heap,point,i+(C==1),tag,true);',
         '        point=descend_layer<C>(p,heap,point,i+(C==1),tag,true);\n        if(i>=16)marks.at(p.s,std::string(C==1?"product-":"fraction-")+std::to_string(i));')])
    after('lookup',{'other(p,a)':'other','ff_hist<<<':'ff-hist','att_hist<<<':'att-hist',
        'pack_hist<<<':'pack-hist','late.commit':'late','query=dictionary_end':'dictionary',
        'end+=m->step':'leaves','cross_sum<<<':'cross','dual_scalar<<<':'scalar',
        'auto x=last_scalar':'bottom'})
    after('trace',{'auto check=private_rows':'private-rows','state_columns<<<':'states',
        'rotation_columns<<<':'rotations','value_columns<<<':'values','tail_columns<<<':'tails',
        'digits<16>':'digits','trace_grid<<<':'trace-grid','grid_write<<<':'trace-write',
        'trace_fused(p':'trace-tail'})
