"""Generate a single-stream research build with the unmodified Akita grinding plan.
Run with the CUDA library source at ./gpu and the generated ./pcs.cu. Only write to ./stdgpu/ and ./stdpcs.cu.
"""

import shutil
from pathlib import Path

out = Path("stdgpu")
shutil.copytree("gpu", out, dirs_exist_ok=True)
sites = {
    "stage1": [("r", "my_word", "2*Degree"), ("challenge", "word", "2*(Degree+1)")],
    "stage2": [("r", "input_word", "6")],
    "stage3": [("challenge", "words[lane & 3]", "4")],
    "eor": [
        (
            "challenge",
            "(threadIdx.x & 2 ? (threadIdx.x & 1 ? quadratic.c1 : quadratic.c0) : (threadIdx.x & 1 ? constant.c1 : constant.c0))",
            "4",
        )
    ],
}
header = r"""
#include "duplex.cuh"
struct RoundRecord { uint64_t words[32]; unsigned count,nonce; };
struct RoundWork { unsigned at,n; uint8_t bits[512]; RoundRecord rec[512]; };
"""
grind = r"""
namespace akita_cuda {
static __device__ RoundWork* round_work;
extern "C" cudaError_t install_SITE(RoundWork* ptr) {
    return cudaMemcpyToSymbol(round_work,&ptr,sizeof(ptr));
}
// Exactly one transcript per serial opening graph. All 32 lanes enter for each round.
static __device__ bool sample_round(DuplexWarp& tx, Ext& challenge, uint64_t input, unsigned count) {
    const unsigned lane = threadIdx.x & 31;
    auto* work = round_work;
    const unsigned i = __shfl_sync(0xffffffffu, lane ? 0u : atomicAdd(&work->at,1u), 0);
    if (i >= work->n || count>32) return false;
    const unsigned b = work->bits[i];
    if (lane < count) work->rec[i].words[lane] = input;
    if (!lane) work->rec[i].count = count;
    for (unsigned nonce=0; nonce < (1u << (7+b)); ++nonce) {
        auto trial = tx;
        trial.absorb_words(nonce,1);
        trial.word = keccak(trial.word,lane);
        trial.absorb_at = 0;
        trial.squeeze_at = 1;
        if (!(lane_word(trial.word,0) & ((1ull<<b)-1))) {
            if (!lane) work->rec[i].nonce = nonce;
            tx = trial;
            return tx.challenge(challenge);
        }
    }
    return false;
}
} // namespace akita_cuda
"""
for name, calls in sites.items():
    path = out / (name + ".cu")
    source = path.read_text()
    for var, word, count in calls:
        call = f"transcript.challenge({var})"
        assert source.count(call) == 1
        source = source.replace(call, f"sample_round(transcript, {var}, {word}, {count})")
    path.write_text(header + grind.replace("SITE", name) + source)

src = Path("pcs.cu").read_text()
init = r"""
    RoundWork work_host{};
    std::ifstream schedule(dir + "/work", std::ios::binary);
    schedule.read(reinterpret_cast<char*>(work_host.bits),512);
    work_host.n = schedule.gcount();
    if (!work_host.n || work_host.n>=512) throw std::runtime_error("missing standard schedule");
    for (unsigned i=0; i<work_host.n; ++i)
        if (work_host.bits[i]<1 || work_host.bits[i]>3) throw std::runtime_error("unexpected target");
    Buffer<RoundWork> rounds(1);
    check(cudaMemcpy(rounds.pointer,&work_host,sizeof(work_host),cudaMemcpyHostToDevice),"schedule");
"""
for name in sites:
    header += f'extern "C" cudaError_t install_{name}(RoundWork*);\n'
    init += f'    check(install_{name}(rounds.pointer),"install {name}");\n'
# The kernels already emit the absorbed field words in transcript order.
# Interleave the nonces on the host to leave the fixed-size CUDA buffers untouched.
pack = r"""
        check(cudaMemcpy(&work_host,rounds.pointer,sizeof(work_host),cudaMemcpyDeviceToHost),"nonces");
        if (work_host.at != work_host.n) throw std::runtime_error("wrong work count "+std::to_string(work_host.at));
        const auto start_pack = std::chrono::steady_clock::now();
        std::vector<char> wire;
        auto cursor=proof_bytes.begin();
        for (unsigned i=0; i<work_host.at; ++i) {
            const auto& entry=work_host.rec[i];
            auto begin=reinterpret_cast<const char*>(entry.words);
            auto p=std::search(cursor,proof_bytes.end(),begin,begin+8*entry.count);
            if (p==proof_bytes.end()) throw std::runtime_error("missing sumcheck message "+std::to_string(i));
            p+=8*entry.count;
            wire.insert(wire.end(),cursor,p);
            cursor=p;
            unsigned v=entry.nonce;
            do {
                const uint8_t byte=v&127;
                v>>=7;
                wire.push_back(char(byte | (v?128:0)));
            } while(v);
        }
        wire.insert(wire.end(),cursor,proof_bytes.end());
        proof_bytes.swap(wire);
        std::cout << "pow_rounds="<<work_host.at<<" nonce_bytes="<<proof_bytes.size()-output.size
                  <<" pack_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start_pack).count()<<" ";
"""
for old, new in [
    ("Peak peak;", init + "    Peak peak;"),
    (
        "check(launch_opening_graph",
        'check(cudaMemsetAsync(rounds.pointer,0,sizeof(unsigned),stream),"reset"); check(launch_opening_graph',
    ),
    ("proof.write(", pack + "        proof.write("),
    ('" proof_bytes=" << output.size', '" proof_bytes=" << proof_bytes.size()'),
]:
    assert src.count(old) == 1
    src = src.replace(old, new)
Path("stdpcs.cu").write_text(header + src)
