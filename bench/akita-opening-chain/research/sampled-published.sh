#!/bin/bash
# Pass the published checkout and an empty directory for temporary public coefficients.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=$(cd "$2" && pwd)
cd "$1"
docker run -i --rm --platform linux/amd64 --user "$(id -u):$(id -g)" -v "$PWD:/src:ro" -v "$here:/experiment:ro" -v "$out:/output" -w /src nvidia/cuda:13.3.0-devel-ubuntu24.04 bash -s <<'INNER'
set -eu
cp -R verifier/src /tmp/v
cp -R blocks /tmp/blocks
sed -i '/if (const char \*f = iopp_fault(codes, \*test, s.samples))/r /experiment/sampled-plan.inc' /tmp/blocks/frame/lin_frame.h
grep -q 'detached-resized' /tmp/blocks/frame/lin_frame.h
cat >/tmp/layout.inc <<'CPP'
    if (m0==3076096) {
      FILE* units=fopen("/tmp/units","w");
      if (!units) abort();
      for(const auto& u:U) fprintf(units,"%llu %llu %u %u\n",(unsigned long long)u.off,(unsigned long long)u.rows,unsigned(u.nlw),u.X);
      if(fclose(units))abort();
    }
CPP
sed -i '/m0 = (m0 + s.D - 1)/r /tmp/layout.inc' /tmp/v/vf_weights_layout.h
cat >/tmp/check.inc <<'CPP'
  {
    const auto& s=first_ch.get(x.lin.shape);
    std::vector<E> weights(size_t(1)<<s.k_row(),E::zero());
    for(const auto& term:first.claim.g)term.add_to(weights.data());
    FILE* file=fopen("/tmp/units","r");
    FILE* dump=fopen("/output/weights","wb");
    static_assert(sizeof(E)==24);
    if (!dump || first.claim.psi.size()!=18 || first.claim.masks.size()!=50) abort();
    if(fwrite(first.claim.psi.data(),24,18,dump)!=18)abort();
    for(const auto &u:first.claim.masks){
      if(u.part!=Part::MASK || fwrite(&u.index,8,1,dump)!=1 || fwrite(&u.coeff,24,1,dump)!=1) abort();
    }
    if(!file)abort();
    unsigned long long off,n;
    unsigned digits,kind;
    size_t count=0,rows=0,folded=0,products=0,active=0;
    while(fscanf(file,"%llu %llu %u %u",&off,&n,&digits,&kind)==4){
      if(off!=rows||n%digits||(digits!=2&&digits!=4)||off+n>s.matrix_rows)abort();
      if(fwrite(weights.data()+off,24,n/digits,dump)!=n/digits)abort();
      for(size_t i=0;i<n/digits;i++){
        E g=weights[off+i];
        if(!(g==E::zero()))active++;
        for(unsigned a=1;a<digits;a++){
          g=g*from_u64(256);
          if(!(g==weights[off+i+a*(n/digits)]))abort();
          ++products;
        }
      }
      rows+=n;folded+=n/digits;++count;
    }
    if(fclose(file)||fclose(dump))abort();
    size_t tail=0;
    for(size_t i=rows;i<s.matrix_rows;i++)tail+=!(weights[i]==E::zero());
    fprintf(stderr,"published pending=%zu terms=%zu masks=%zu units=%zu columns=%zu digit_rows=%zu padded_rows=%zu folded=%zu nonzero=%zu scale_checks=%zu tail_nonzero=%zu\n",
      (size_t)first_ch.get(x.pending_rows),first.claim.g.size(),first.claim.masks.size(),count,size_t(1)<<s.k_col(),rows,(size_t)s.matrix_rows,folded,active,products,tail);
    fprintf(stderr,"published W_rows=%llu W_main_length=%llu mask_ahead=%d own_split=%d own_stages=%zu\n",
      (unsigned long long)s.w.main_rows,(unsigned long long)first_V.st.codes().base[s.w.code].ell,int(s.masks_ahead),int(s.own_split_needed()),s.test_own.size());
  }
CPP
sed -i '/if (!member_first_verify(first_V, x.lin, r.index_masks/r /tmp/check.inc' /tmp/blocks/frame/check.h
sed -i '
/if ((why = read_head(file, TAG_PROOF, made_on)))/i\  const auto archive_start=file.take(0);
/stands("between the first chain and the shared chain");/a\  const auto after_first=file.take(0);
/Binder shared_b(LABEL_PROOF_SHARED_CHAIN/i\  const auto before_shared=file.take(0);
/Binder second_b(LABEL_PROOF_SECOND_CHAIN/i\  const auto before_second=file.take(0);
/stands("behind the chains");/a\  fprintf(stderr, "published bytes through_first=%zu binding=%zu shared=%zu own=%zu entire=%zu\\n",size_t(after_first-archive_start),size_t(before_shared-after_first),size_t(before_second-before_shared),size_t(file.take(0)-before_second),size_t(file.take(0)-archive_start));
' /tmp/blocks/frame/check.h
g++ -std=c++17 -O1 -fno-ipa-modref -pthread -I/tmp/v -I/tmp/blocks -Iprover -DBLK_FIELD=2 -DBLK_COUNT_HASH_CALLS=1 -DDIGEST_WORDS=8 -DVF_SOURCE_DIGEST="\"$(sha256sum /tmp/v/* /tmp/blocks/frame/check.h /tmp/blocks/frame/lin_frame.h | sha256sum |cut -c1-64)\"" /tmp/v/cp_verify.cpp -o /tmp/check
x=examples/full-size
/tmp/check "$x/config" "$x/ivk" "$x/example.req" "$x/example.y" "$x/example.proof" -id "$(cat "$x/ID.txt")" -q
cat /tmp/own-summary
INNER
