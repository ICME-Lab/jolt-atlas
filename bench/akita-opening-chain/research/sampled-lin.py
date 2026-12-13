"""Instrument FlashProve's own toy member sessions. Use a scratch include tree, never edit the checkout."""
import subprocess,sys,tempfile
from pathlib import Path
blocks=Path(sys.argv[1]).resolve()/"blocks"
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    (p/"iop/tests").mkdir(parents=True)
    def inject(file,at,extra):
        src=(blocks/file).read_text()
        assert src.count(at)==1
        (p/file).write_text(src.replace(at,at+"\n"+extra))
    inject("iop/member.h","namespace blk {", "inline std::vector<E> observed_w; inline size_t residual_tests=0;")
    f=p/"iop/member.h"
    f.write_text(f.read_text().replace("std::vector<E> w = heavy.combine(a);","std::vector<E> w = heavy.combine(a); observed_w=w;"))
    inject("iop/tests/member_world.h","r.lin = member_first_prove(*r.P, r.bound.lin, masks, std::move(rows), heavy);",r"""
    {
      const auto& claim=r.lin.claim;
      const auto& exposed=observed_w;
      const auto expected=lin_w(S,claim,M);
      assert(exposed==expected);
      const auto lay=vector_lay(r.P->st.codes(),S.w,S.w_rows_high);
      const auto eval=lin_eval_row(S,claim,r.lin.w,lay);
      E dot=E::zero(), mu=E::zero();
      for(size_t i=0;i<exposed.size();i++) dot+=exposed[i]*eval.coefficient(r.lin.w,Part::MAIN,lay.index(i));
      assert(dot==mle_eval(exposed.data(),exposed.size(),claim.psi.data(),S.k_col()));
      assert(eval.units.size()==claim.masks.size()&&!eval.units.empty());
      for(auto& u:eval.units) {
        assert(u.oracle==masks&&u.part==Part::MASK);
        mu+=u.coeff*r.P->behind[u.oracle].mask.entry(u.index);
      }
      assert(mu==eval.target-dot);
      assert(!(mu==eval.target+E::one()-dot));
      assert(!(mu+E::one()==eval.target-dot));
      auto changed=exposed;
      for(size_t i=0;i<exposed.size();i++){
          if(eval.coefficient(r.lin.w,Part::MAIN,lay.index(i))==E::zero())continue;
          changed[i]+=E::one();break;
      }
      E other_dot=mle_eval(changed.data(),changed.size(),claim.psi.data(),S.k_col());
      assert(!(mu==eval.target-other_dot));
      // A freely selectable mask can make even the changed equation true.
      E unrestricted=eval.target-other_dot;
      assert(unrestricted+other_dot==eval.target);
      residual_tests++;
    }
    """)
    (p/"lin.cpp").write_text(r"""
#define BLK_PLANS_BY_HAND_FOR_A_TEST
#define BLK_TESTED_TABLE_FOR_A_TEST
#include <cassert>
#include "iop/tests/member_world.h"
using namespace blk;
int main(){
    EngineCpu engine;
    size_t verified=0;
    for(LinCase t:MEMBER_CASES)for(size_t pending:{1u,3u,13u}){
        t.index_mask_rows=pending>3?4:1;
        const LinWorld w=member_world(t,pending);
        assert(!lin_fault(w.codes,w.S));
        const auto M=lin_matrix(w.S,11),other=lin_matrix(w.S,12);
        TestCoins commit_coins(21);
        IndexCpu index(w.S.fold.index,lin_table_rows(w.S,M),commit_coins);
        const IndexKey key=index.key();
        auto views=member_session(t,w,pending,index,key.rec,M,other,31,41,engine,MemberOptions{});
        assert(views.size()==t.requests);
        for(unsigned c=0;c<t.requests;c++){
            assert(member_verify_view(w,pending,key,31,c,views[c]));
            verified++;
        }
    }
    assert(residual_tests==verified&&verified>0);
    printf("FlashProve toy views=%zu BATT inputs=1,3,13 original_verified=%zu w=direct residual_ok=%zu modified_target_mask_vector_rejected=%zu free_mask_counterexamples=%zu\n",
        verified,verified,verified,3*verified,verified);
}
""")
    subprocess.run(["c++","-O2","-std=c++17","-DBLK_FIELD=2","-I"+str(p),"-I"+str(blocks),str(p/"lin.cpp"),"-o",str(p/"lin")],check=True)
    subprocess.run([str(p/"lin")],check=True)
