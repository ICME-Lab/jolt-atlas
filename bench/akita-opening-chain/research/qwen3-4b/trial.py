"""Research-only author variants, assembled before the isolated GPU job."""
from pathlib import Path

FOLD = r'''// F5507-F5509. Both products enter one biased canonical cut.
AKITA_HD uint64_t fold59(uint64_t lo, uint64_t hi, uint32_t carry) {
    uint64_t x = uint64_t(uint32_t(hi)) * 59 + uint32_t(lo);
    uint64_t y = (hi >> 32) * 59 + (lo >> 32) + (x >> 32);
    uint64_t r = (y << 32) | uint32_t(x);
    uint32_t d = 59 * (uint32_t(y >> 32) + 1) + 3481 * carry;
    uint64_t w = r + d;
    return w < r ? w : w - 59;
}
AKITA_HD uint64_t reduce(Wide a) { return fold59(a.lo, a.hi, 0); }
AKITA_HD uint64_t reduce_pair(Wide a, Wide b) {
    uint64_t lo = a.lo + b.lo;
    uint64_t hi = a.hi + b.hi;
    uint64_t z = hi + (lo < a.lo);
    return fold59(lo, z, (hi < a.hi) | (z < hi));
}

'''


def fold59(b):
    return b[:b.index(b'// Replace every carry')] + FOLD.encode() + b[b.index(b'// An exact sum'):]


def experiments(files,batch):
    def edit(name,old,new):
        p=files[name].decode()
        assert p.count(old)==1,name
        files[name]=p.replace(old,new).encode()
    if any(a.get('limbs') for a in batch):
        for a in batch:
            if a.get('limbs'):
                assert a['inputs']==['history']*53 and a['mode']=='split'
        edit('app/lead.cuh','G void row_witness', '__device__ int trial_limb;\nG void row_witness')
        site='for(int j=0;j<53;j++)x.word[limb_site(j,u)]'
        edit('app/lead.cuh',site,
            'if(!u&&trial_limb>=0&&trial_limb<53)words[trial_limb]^=1;\n    '+site)
        edit('app/main.cu','        auto input=file(',
             '''        int j=std::getenv("Q4_LIMBS")?(step-7)/2:-1;
        GPU(cudaMemcpyToSymbol(trial_limb,&j,sizeof j));
        auto input=file(''')
        edit('h100.py',"['detail','serial','global']","['detail','serial','global','limbs']")
        edit('h100.py','if x in seen:',"if x in seen and not a.get('limbs'):")
    if any(a.get('fold59') for a in batch):
        files['fp64.fold']=fold59(files['fp64.cuh'])
        edit('h100.py',"    for a in json.loads((root/'proofs.json').read_bytes()):",
            """    meta=info.copy()
    for a in json.loads((root/'proofs.json').read_bytes()):
        if a.get('fold59') and not Path('folded').is_file():
            shutil.copyfile('fp64.fold','fp64.cuh')
            lib=build()
            save('machine.json',{**info,'control_library':meta['library']})
            assert run('variant',[nvcc,'-arch=sm_90','-std=c++17','-O3','--expt-relaxed-constexpr','-I.',
                'app/main.cu',lib,'-lcublas','-l:libcrypto.so.3','-o','folded'])""")
        edit('h100.py',"cmd=['./author',source", "cmd=['./folded' if a.get('fold59') else './author',source")


if __name__=='__main__':
    import sys
    Path(sys.argv[2]).write_bytes(fold59(Path(sys.argv[1]).read_bytes()))
