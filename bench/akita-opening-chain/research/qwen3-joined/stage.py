"""I0721. Independently stage the reference and four typed families."""
from pathlib import Path
import re,subprocess as sp,sys
if not __debug__:raise RuntimeError("enable assertions")
here=Path(__file__).resolve().parent
base=here.parent/'qwen3-row-cost'
app,work=map(lambda p:Path(p).resolve(),sys.argv[1:])
history="center interval factored final box four cached projective hidden slack price gaps counts cover wide stride packed joined weighted contracted".split()
def build(arm,domain):
    dst=work/arm
    sp.run([sys.executable,'-B',base/'stage.py',app,dst,*history],check=True)
    if domain=='s':return
    def update(path,*pairs):
        file=dst/path
        body=file.read_text()
        for old,new in pairs:
            if body.count(old)!=1:raise ValueError((path,old,body.count(old)))
            body=body.replace(old,new)
        file.write_text(body)
    def insert(name):
        return (here/name).read_text()+'\n'
    private=str(domain in 'vw').lower()
    proj=str(domain in 'uw').lower()
    for name in ('src/device.rs','device/transcript.cuh','device/advice.cuh'):
        f=dst/name
        f.write_text(re.sub(r'Q3([a-z]{4})s([12])',r'Q3\g<1>'+domain+r'\g<2>',f.read_text()))
    update('src/device.rs',('[200, trace_width, 737]','[8*crate::dictionary::BLOCKS, trace_width, 737]'))
    update('src/trace.rs',('pub fn trace_width(self) -> usize {','''pub fn trace_width(self) -> usize {
        self.count_end()+if crate::dictionary::EXTERIOR && self.n>=256 {(34usize<<14).div_ceil(self.size())}else{0}
    }
    pub fn count_end(self) -> usize {'''))
    update('src/dictionary.rs',
        ('let tail = GAP + 2 * self.core as usize;\n        let mut i = start.max(GAP);','''let tail = if EXTERIOR && self.blocks==26 {25*SIZE}else{GAP+2*self.core as usize};
        let mut i = start.max(GAP);'''),
        ('#[cfg(test)]\nmod tests {',insert('column.rs.in').replace('@EXTERIOR@',private).replace('@PROJECTED@',proj)+'#[cfg(test)]\nmod tests {'))
    update('src/protocol.rs',('Alphabet::exchange(&mut io, advice.shape, t)?','Alphabet::joined(&mut io,advice.shape)?'))
    update('src/ranges.rs',
        ('let b = eq(&x[..10]);\n            let a = masked', '''if crate::dictionary::EXTERIOR {
                crate::dictionary::exterior_range(terminal.f,p.shape,&x,tag);
            }
            let b = eq(&x[..10]);
            let a = masked'''),
        ('shape.trace_width() - PLANES','shape.count_end() - PLANES'))
    update('src/joint.rs',
        ('let mut kernel = E::zero();','''let column=crate::dictionary::Column::begin(io,d,table.total,c,z)?;
        let mut kernel = E::zero();'''),
        ('let query = table.finish(io, d, c, z, poles, kernel)?;','let last=ends.len()-1;'),
        ('for (slab, end) in ends {','for (id,(slab,end)) in ends.into_iter().enumerate(){'),
        ('for piece in slab {\n            sink.terminal(piece, &end.x, g, w);','''if id==last{column.sites(d,p.shape,&end.x,g,w,sink.f)?}
            for piece in slab {
            sink.terminal(piece,&end.x,g,if column.active{w}else{E::zero()});'''),
        ('let total = table.total - other[0]', '''column.finish(sink.f,p.shape,z,kernel,io.coin());
        let query=column.query;
        let total = table.total - other[0]'''))
    sp.run(['rustfmt','+1.99.1','--edition','2021',*[dst/'src'/(p+'.rs') for p in ('dictionary','protocol','trace','ranges','joint','device')]],check=True,cwd=dst)
    update('device/core.cuh',
        ('constexpr int BITS=18, DICT=1<<BITS, DB=25,',f'''constexpr bool EXTERIOR={private},PROJECTED={proj};
constexpr int SL=1<<14,NEG=15*SL,BELOW=2224128,ABOVE=4198400;
constexpr int BITS=18, DICT=1<<BITS, DB=EXTERIOR?26:25,'''),
        ('core=1<<std::min(21,b+13);','core=1<<std::min(21,b+13);\n        need(n>=256&&width()<=512,"joined height");'),
        ('int width()const{return PLANES+65536*digits()/m;}','''int count_end()const{return PLANES+65536*digits()/m;}
    __host__ __device__ int width()const{return count_end()+(EXTERIOR?(34*SL+m-1)/m:0);}'''),
        ('D int digit(int i)const{','''D int exterior(int i,int m)const{return i<34*SL?int(word[WORDS*m+i])-32768:0;}
    D int digit(int i)const{'''))
    update('device/transcript.cuh',('cols[]={200,','cols[]={8*DB,'))
    update('device/advice.cuh',
        ('(g < -h.core||g>=h.core)','(EXTERIOR?(g< -BELOW||g>=ABOVE):(g < -h.core||g>=h.core))'),
        ('inline void dictionary(Program& p){',insert('exterior.cuh')+'inline void dictionary(Program& p){'),
        ('auto hist=p.a.get<int>(18),','''if(EXTERIOR){
        split_exterior<<<1,1,0,p.s>>>(p.x,src,count,p.mail);
        fill_exterior<<<blocks(DICT),256,0,p.s>>>(p.h,p.x,src);
        return;
    }
    auto hist=p.a.get<int>(18),'''),
        ('store32(f,(unsigned(x.ntail[1])','store32(f,EXTERIOR?0:(unsigned(x.ntail[1])'),
        ('source_words<<<32768,256,0,s>>>(trace.source,h,x);','''source_words<<<32768,256,0,s>>>(trace.source,h,x);
    if(EXTERIOR){
        dictionary(p);
        seal_exterior<<<blocks(h.m*3),256,0,s>>>(h,x,trace.source);
    }'''),
        ('trace.commit(s);\n    dictionary(p);','trace.commit(s);\n    if(!EXTERIOR)dictionary(p);'))
    update('device/sumcheck.cuh',('a[i]=i%h.n<h.t?','a[i]=(i%h.n<h.t||(EXTERIOR&&i>=WORDS*h.n))?'))
    update('device/lookup.cuh',
        ('return GAP+2*h.core+x.ntail[2];','return EXTERIOR?DB*DICT:GAP+2*h.core+x.ntail[2];'),
        ('if(-h.core<=g && g<h.core)', '''if(EXTERIOR){
            if(-BELOW<=g&&g<ABOVE)return GAP+BELOW+g;
            int a=g<0?0:NEG,hi=a+x.ntail[g<0?1:2],lo=a,r=hi;
            while(lo<r){int j=(lo+r)/2;if(x.tails[j]<g)lo=j+1;else r=j;}
            if(lo>=hi||x.tails[lo]!=g){bad(err,21);return 0;}
            return 25*DICT+lo;
        }
        if(-h.core<=g && g<h.core)'''),
        ('if(j<2*h.core)return j-h.core;','''if(EXTERIOR)return j<25*DICT-GAP?j-BELOW:x.tails[j+GAP-25*DICT];
        if(j<2*h.core)return j-h.core;'''),
        ('G void occurrences(Shape h,Trace x,Test a,Piece piece,E* sites){',insert('column.cuh')+'''G void occurrences(Shape h,Trace x,Test a,Piece piece,E* sites,const E* unit){'''),
        ('sites[2*i]=key;sites[2*i+1]=v;','sites[2*i]=key;sites[2*i+1]=zero(*unit)?E{}:v;'),
        ('Piece* finish,Poles z){','Piece* finish,Poles z,Column& col,bool last){'),
        ('p.h,p.x,a,*m,sites+2*end);','p.h,p.x,a,*m,sites+2*end,col.unit);'),
        ('fractions<<<blocks(n)', '''if(last){
        col.start=(end+DICT-1)/DICT;
        col.high=depth-BITS;
        need((col.start+DB)*DICT<=n,"joined capacity");
        auto weights=p.eq(col.r,BITS);
        dictionary_sites<<<blocks(CELLS),256,0,p.s>>>(sites+2*col.start*DICT,p.h,p.x,col,weights);
    }
    fractions<<<blocks(n)'''),
        ('for(auto m=first;m<finish;m++)m->point=x;', 'for(auto m=first;m<finish;m++)m->point=x;\n    if(last)col.point=x;'),
        ('Poles z,const device::Stack& late){','Poles z,const device::Stack& late,Column& col){'),
        ('batch<2>(p,pairs,DB,BITS);','batch<2>(p,pairs,DB,BITS,!PROJECTED);'),
        ('return {last.point,y};','''auto tags=PROJECTED?nullptr:p.draw(DB);
    auto alpha=p.grab(DB+2);
    column_tags<<<1,32,0,p.s>>>(alpha,y,tags,last.point,p.mail);
    col.r=last.point;col.alpha=alpha;col.unit=alpha+DB;
    return {last.point,y};'''))
    update('device/moments.cuh',
        ('E *value,*shift,*eta;','E *value,*shift,*eta;\n    Column column{};'),
        ('auto v=pieces(h);','auto v=pieces(h); Column col{};'),
        ('Poles poles{p.draw(),p.draw(),p.draw()};','''Poles poles{p.draw(),p.draw(),p.draw()};
        query=dictionary_end(p,a,table,poles,late,col);'''),
        ('v.data()+j,poles);','v.data()+j,poles,col,j==v.size());'),
        ('        query=dictionary_end(p,a,table,poles,late);\n',''),
        ('if(!t.offset){gTag=p.draw();wTag=p.draw();}', '''if(!t.offset){
            gTag=p.draw();auto raw=p.draw();wTag=p.grab();
            weight_tag<<<1,1,0,s>>>(wTag,raw,col.unit);
        }'''),
        ('auto eta=p.draw();\n    discharge','''col.g=gTag;col.rho=p.draw();o.column=col;
    auto eta=p.draw();
    discharge'''),
        ('if(id>=PLANES)return x.digit', '''if(EXTERIOR&&id>=h.count_end())return x.exterior((id-h.count_end())*h.m+pos,h.m);
    if(id>=PLANES)return x.digit'''))
    update('device/linear.cuh',
        ('inline Query finish_trace(',insert('projection.cuh')+'inline Query finish_trace('),
        ('h,f.r,db,cl,ch,coef);','''h,f.r,db,cl,ch,coef);
        if(EXTERIOR)exterior_columns<<<blocks(3*h.m),256,0,s>>>(h,f,coef);'''))
for arm,domain in [('base','s'),('tagged','t'),('projected','u'),('exterior','v'),('both','w')]:
    build(arm,domain)
