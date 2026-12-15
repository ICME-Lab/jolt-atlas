"""Two product proofs and a joint trace evaluator for I0261."""
from pathlib import Path
import subprocess,sys
here=Path(__file__).resolve().parent
dest=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'state-link/kernel.py'),str(dest)],check=True)
src=dest.read_text()
def edit(old,new,n=1):
    global src
    assert src.count(old)==n,(old,src.count(old))
    src=src.replace(old,new)
edit('tm=237','tm=267')
edit('tn=158','tn=178')
edit('U(s)*158*N','U(s)*178*N',2)
edit('h<165','h<185')
edit('h-165','h-185')
edit('s*170+h','s*190+h')
edit('lambda[165+','lambda[185+',2)
edit('fields=44','fields=81')
edit('controls=149,pubs=26','controls=242,pubs=32')
edit('points+=s*9216+i','points+=s*15360+i')
edit('k<4;k++)tab[(22+k)', 'k<10;k++)tab[(22+k)')
edit('||j==23||j==25;', '||(j>=22&&(j&1));')
edit('        I x=decodeT(src+hfirst(c)*N,c,N);', '''        I x;
        if(c>=12&&c<28){
            int g=c-12;
            int u=src[(28+2*g)*N], v=src[(29+2*g)*N], t=src[(158+g)*N];
            x=u+I(65536)*v-128;
            data[(44+2*g)*N]=wordT(v);
            data[(45+2*g)*N]=wordT(t);
        }else x=decodeT(src+hfirst(c)*N,c,N);''')
edit('    data[41*N]=norm;', '''    E typed={};
    for(int k=0;k<16;k++){
        const E *coef=a+149+5*k;
        typed=typed+scale(coef[0],src[(28+2*k)*N])+scale(coef[1],src[(29+2*k)*N])+
              scale(coef[2],src[(106+k)*N])+scale(coef[3],src[(158+k)*N])+scale(coef[4],src[(60+k)*N]);
    }
    for(int k=0;k<4;k++)data[(76+k)*N]=wordT(src[(174+k)*N]);
    data[80*N]=typed;
    data[41*N]=norm;''')
edit('GPU void mixT(const E *data,','GPU void mixT(const E *publicG,const E *data,')
edit('            E direct=pairT(x,2,n,k),','''            E wide={};
            for(int g0=0;g0<16;g0++)
                wide=wide+a[12+g0]*(pairT(x,44+2*g0,n,k)*pairT(x,45+2*g0,n,k));
            h=h+sampleT(v,time,0,i,t,k)*wide;
            E direct=pairT(x,2,n,k),''')
edit('            sum=sum+low*read+mass*totalC+bit*test;', '''            sum=sum+low*read+mass*totalC+bit*test;
            E keys=sampleT(v,time,26,i,t,k)*sampleT(v,time,27,i,t,k);
            E countWeight=sampleT(v,time,28,i,t,k)*sampleT(v,time,29,i,t,k);
            E binary=sampleT(v,time,30,i,t,k)*sampleT(v,time,31,i,t,k);
            E key=lineT(publicG[2*j],publicG[2*j+1],k);
            E factorG=countWeight*(a[229]-key);
            E readG={},massG={},testG={};
            for(int g0=0;g0<4;g0++){
                E d=pairT(x,76+g0,n,k);
                readG=readG+a[230+g0]*d;
                massG=massG+a[234+g0]*d;
                testG=testG+a[238+g0]*d*(d-tOne);
            }
            sum=sum+keys*pairT(x,80,n,k)+factorG*readG+mass*massG+binary*testG;''')

# All head bit masks share a common binary weight, and only two linear masks.
edit('a+=U(s)*30*N+i;', 'a+=U(s)*13*N+i;')
edit('''    for(int j=0;j<10;j++){
        a[(3*j)*N]=wordT(w[j*N]);
        a[(3*j+1)*N]=j<9?scale(x,1LL<<(4*j)):y;
        a[(3*j+2)*N]=bit*mix[j];
    }''', '''    for(int j=0;j<10;j++)a[j*N]=wordT(w[j*N]);
    a[10*N]=x;
    a[11*N]=y;
    a[12*N]=bit;''')
edit('evalD(const E *data,int n,','evalD(const E *data,const E *mix,int n,')
edit('data+=s*30*n;','data+=s*13*n;mix+=10*s;')
edit('''            for(int h=0;h<30;h+=3){
                E v=pairT(row,h,n,k),a=pairT(row,h+1,n,k),b=pairT(row,h+2,n,k);
                sum=sum+v*(a+b*(v-tOne));
            }''','''            E x=pairT(row,10,n,k),y=pairT(row,11,n,k),bit=pairT(row,12,n,k);
            E top={},binary={};
            for(int h=0;h<10;h++){
                E v=pairT(row,h,n,k);
                if(h<9)top=top+scale(v,1LL<<(4*h));
                else sum=sum+v*y;
                binary=binary+mix[h]*(v*(v-tOne));
            }
            sum=sum+top*x+binary*bit;''')

# The new product uses the same layout and descent, with a public extension key per index.
low=(here.parent/'low-products/low.cu').read_text()
def function(text,op):
    token=text.index(' '+op+'(')
    first=text.rindex('\n',0,token)+1
    last=text.index('\n}',token)+2
    return text[first:last]
def derived(code,op,newname):
    a=function(code,op).replace(' '+op+'(',' '+newname+'(const E *entries,',1)
    for old,new in [('child','gChild'),('getPair','gPair'),('pairC','pairG'),('leafC','leafG')]:
        a=a.replace(old+'(',new+'(entries,')
    return a.replace('tn+129','tn+174')
extra=['#ifdef __CUDA__','DEV E gChild(const E *entries,E z,int i){return i<0?tOne:z-entries[i];}']
for op,name in [('getPair','gPair'),('countRoots','rootsG'),('products','productsG'),
                ('proveRound','proveG'),('reduceRound','reduceG'),('directWord','directG')]:
    extra.append(derived(low,op,name))
extra.append(function(src,'storeC').replace('storeC(','storeG(').replace('tn+129','tn+174'))
for op in ['leafC','pairC','buildC','roundC','foldC']:
    extra.append(derived(src,op,op[:-1]+'G'))
extra.append('#endif')
dest.write_text(src+'\n'+(here/'gate.cu').read_text()+'\n'+'\n'.join(extra)+'\n')
