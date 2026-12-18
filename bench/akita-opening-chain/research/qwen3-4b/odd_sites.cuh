// I0767. Each distinct current value starts with one positive jump,
// optionally followed by a plateau. Codes store 4*e + (f-e).
constexpr int ODD=16,TOP=12,OFF=20000,WALK=(CLASSES+255)/256;
struct OddCounts {
    int runs,chunks,plain,plain_bits,selected,extra,weighted,partial;
    D void record(int n) {
        runs+=n!=0;chunks+=__popc(n);
    }
    D void visit(const W* code,const U32* count,int i,int& left) {
        int e=code[i]/4,d=code[i]%4,c=count[i];
        if(!d)return;
        int used=min(2*d*c,max(0,left));
        left-=2*d*c;
        int whole=used/(2*d),rem=used-2*d*whole,pivot=rem!=0;
        int shifted=whole+pivot;
        int same=c+(i+1<CLASSES&&code[i+1]==4*e?count[i+1]:0);
        weighted+=2*e*same+used;
        selected+=shifted;
        partial+=rem&1;
        record(whole);record(pivot);
        if(e){
            record(same-shifted);
            plain+=same!=0;plain_bits+=__popc(same);
        }else extra=shifted;
    }
};
