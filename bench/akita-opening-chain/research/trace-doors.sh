#!/bin/bash
# Non-serving instrumentation of the original verifier on the published fixture.
set -eu
mkdir -p "$2"
out=$(cd "$2" && pwd)
cd "$1"
docker run -i --rm --platform linux/amd64 --user "$(id -u):$(id -g)" -v "$PWD:/src:ro" -v "$out:/out" -w /src nvidia/cuda:13.3.0-devel-ubuntu24.04 bash -s <<'INNER'
set -eu
cp -R verifier/src /tmp/v
# Check the actual Row handed to the frame. Constructing it twice would consume masks twice.
cat >/tmp/v/sources.h <<'CPP'
    auto row = rows_.row(equation);
    if (row.forms.size() != equation.terms.size()) abort();
    size_t shared = 0;
    for (size_t i = 0; i < row.forms.size(); ++i) {
      const auto oracle = row.forms[i].oracle;
      const auto key = frame_.source_of(oracle);
      const auto &term = equation.terms[i];
      const auto *a = layout_.find(term.born, term.array);
      if (!a || key.first != term.born || key.second != a->message ||
          frame_.where(key.first, key.second) != oracle) abort();
      if (key.first != frame_.link()) {
        ++shared;
        fprintf(stderr, "source reader=%zu owner=%zu message=%zu array=%s oracle=%u\n",
                frame_.link(), key.first, key.second, term.array.c_str(), unsigned(oracle));
      }
    }
    fprintf(stderr, "resolved link=%zu forms=%zu shared=%zu\n", frame_.link(), row.forms.size(), shared);
    V_.st.add_row(frame_.group(), std::move(row));
CPP
sed -i -e '/V_\.st\.add_row(frame_\.group(), rows_\.row(equation));/r /tmp/v/sources.h' \
       -e '/V_\.st\.add_row(frame_\.group(), rows_\.row(equation));/d' \
       -e 's/rows_(V, frame_, fixed.layout) {}/rows_(V, frame_, fixed.layout), layout_(V.ch.get(fixed.layout)) {}/' \
       -e '/blk::ReqRows<blk::VerifierContext> rows_;/a\  const blk::ReqLayout \&layout_;' /tmp/v/vf_request_chain.h
sed -i '/const unsigned moment = currentSegment->moments;/a\  fprintf(stderr,"later %zu %u\\n",currentSegment->link,moment);' /tmp/v/vf_subproof_segment.h
sed -i '/currentSegment->terms = eq.terms.size();/a\  fprintf(stderr,"close %zu moments=%u claims=%zu terms=%zu masks=%zu columns=%zu cuts=%zu\\n",currentSegment->link,currentSegment->moments,(size_t)F.nClaim,eq.terms.size(),eq.on_masks.size(),currentSegment->written,currentSegment->rowsCut); for(const auto \&a:*currentSegment->arrayOf) if(a.first!=currentSegment->link) fprintf(stderr,"reuse %zu %zu %s\\n",currentSegment->link,a.first,a.second.c_str());' /tmp/v/vf_subproof_segment.h
cat >/tmp/v/export.h <<'CPP'
{
  FILE *f=fopen("/tmp/terms","ab");
  if(!f) abort();
  auto put=[&](const void *data,size_t size){ if(size && fwrite(data,1,size,f)!=size) abort(); };
  const auto &v=t.on_rows;
  const u64 fields[]={currentSegment->link,t.born,t.array.size(),X.R,X.K,v.lo.size()};
  put(fields,sizeof fields);
  put(t.array.data(),t.array.size());
  put(v.lo.data(),v.lo.size()*24);
  put(v.hi.data(),v.hi.size()*24);
  put(t.on_columns.values->data(),X.K*24);
  if(fclose(f)) abort();
}
CPP
sed -i '/t.on_rows = rowWeights(F, X, r);/r /tmp/v/export.h' /tmp/v/vf_subproof_segment.h
g++ -std=c++17 -O1 -fno-ipa-modref -pthread -I/tmp/v -Iblocks -Iprover -DBLK_FIELD=2 -DBLK_COUNT_HASH_CALLS=1 -DDIGEST_WORDS=8 -DVF_SOURCE_DIGEST="\"$(sha256sum /tmp/v/* | sha256sum|cut -c1-64)\"" /tmp/v/cp_verify.cpp -o /tmp/check
x=examples/accepted-proof
/tmp/check "$x/config" "$x/ivk" "$x/example.req" "$x/example.y" "$x/example.proof" -id "$(cat "$x/ID.txt")"
cp /tmp/terms /out/terms
INNER
