"""I0262. Add seven tagged starts and seven tagged residuals to the second occurrence tree."""
import re,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
dest=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'gate-intervals/kernel.py'),str(dest)],check=True)
src=dest.read_text()
def edit(a,b,n=1):
    global src
    assert src.count(a)==n,(a,src.count(a))
    src=src.replace(a,b)
for i,j in [(267,291),(178,194),(185,201),(190,206),(242,270),(32512,16640),
            (130432,98688),(130644,98900)]:
    src,n=re.subn(r'\b'+str(i)+r'\b',str(j),src)
    assert n
edit('int b=1;\n    while(b<32&&v>=98176*b-256)', 'int b=v>=82048?2:1;\n    while(b>=2&&b<32&&v>=98176*b-256)')
edit('int base=b==43?-27264:-256;', 'int base=b==1?-16128:b==43?-27264:-256;')
edit('int base=d==43?-27264:-256;', 'int base=d==1?-16128:d==43?-27264:-256;')
edit('struct CodeG', (here/'clamp.cu').read_text()+'\nstruct CodeG')
edit('    keys[48*N]=-1;', '''    if(k<7){
        keys[48*N]=startK(w[2*k*N]);
        keys[55*N]=partK(w[(k==6?178:2*k+1)*N],w[(186+k)*N],k==6);
    }
    if(k>=14)keys[48*N]=-1;''')
edit('        }else x=decodeT(src+hfirst(c)*N,c,N);','''        }else if(c<7)x=(c==6?1:2048)*int(src[2*c*N])+src[(186+c)*N];
        else x=decodeT(src+hfirst(c)*N,c,N);''')
edit('    data[80*N]=typed;', '''    for(int k=0;k<7;k++){
        const E *coef=a+242+4*k;
        typed=typed+scale(coef[0],src[2*k*N])+scale(coef[1],src[(k==6?178:2*k+1)*N])+
                    scale(coef[2],src[(179+k)*N])+scale(coef[3],src[(186+k)*N]);
    }
    data[80*N]=typed;''')
# 4095 * 32768 = 134184960. A sentinel outside that interval fails sealT.
edit('The down inputs retain all signed 64 bits.', 'Check the signed 32-bit down inputs against their exact factors.')
edit('I *wide,','int *wide,',4)
edit('else wide[U(s)*wideX+t*16384+(use-4)*8192+i]=a;',
    'else wide[U(s)*wideX+t*16384+(use-4)*8192+i]=(a< -134184960||a>134184960)?2147483647:int(a);')
dest.write_text(src)
