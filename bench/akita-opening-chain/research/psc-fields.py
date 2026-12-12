"""Build two isolated host variants of the pinned FlashProve headers."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, shutil, subprocess, sys, tempfile

fp, cuda = [Path(x).resolve() for x in sys.argv[1:]]
here = Path(__file__).resolve().parent
pin = "9e2bdd8ff5bf9c62f18263d7dac189b0400b260c"
assert (
    subprocess.check_output(["git", "-C", fp, "rev-parse", "HEAD"], text=True).strip()
    == pin
)
tests = ["psc_chain_test", "batt_test", "batt_shown_test", "psc-cross"]


def edit(path, *pairs):
    s = path.read_text()
    for a, b in pairs:
        assert a in s, (path, a)
        s = s.replace(a, b)
    path.write_text(s)


def ext2(root):
    path = root / "field/field.h"
    s = path.read_text()
    # Reuse FlashProve's base operators, powering, encoding and rejection checks.
    s = (
        s[: s.index("// The base field")]
        + r"""
// Experimental Akita field. The upstream format ID is not valid for this build.
#pragma once
#include "base.h"
#include "fp64.cuh"
namespace blk {
struct BaseField {
 static constexpr u64 P=akita_cuda::modulus, NR=2;
 static constexpr unsigned BITS=64;
 static constexpr double LOG2_P=63.99999999999999, LOG2_REFUSAL=-58.;
 static BLK_HD u64 add(u64 a,u64 b){return akita_cuda::add(a,b);}
 static BLK_HD u64 sub(u64 a,u64 b){return akita_cuda::sub(a,b);}
 static BLK_HD u64 neg(u64 a){return a?P-a:0;}
 static BLK_HD u64 mul(u64 a,u64 b){return akita_cuda::reduce(akita_cuda::wide(a,b));}
 static BLK_HD u64 from_u64(u64 a){return a>=P?a-P:a;}
 static BLK_HD bool from_word(u64 a,u64& v){v=a<P?a:0;return a<P;}
};
"""
        + s[s.index("constexpr u64 P = BaseField") :]
    )
    s = (
        s.replace("X^3", "X^2")
        .replace("3 * BaseField::LOG2_P", "2 * BaseField::LOG2_P")
        .replace("E_BYTES = 24", "E_BYTES = 16")
        .replace("E_DEGREE = 3", "E_DEGREE = 2")
    )
    s = (
        s[: s.index("struct E {")]
        + r"""
struct alignas(16) E {
 F c[2];
 static BLK_HD E zero(){return {{F{0},F{0}}};}
 static BLK_HD E one(){return {{F{1},F{0}}};}
 static BLK_HD E from(F a,F b=F{0}){return {{a,b}};}
 static BLK_HD E theta(unsigned i){return from(F{u64(i==0)},F{u64(i==1)});}
};
static_assert(sizeof(E)==E_BYTES);
BLK_HD inline E operator+(E a,E b){return E::from(a.c[0]+b.c[0],a.c[1]+b.c[1]);}
BLK_HD inline E operator-(E a,E b){return E::from(a.c[0]-b.c[0],a.c[1]-b.c[1]);}
BLK_HD inline E operator-(E a){return E::zero()-a;}
BLK_HD inline E operator*(E a,E b){
 auto r=akita_cuda::Ext{a.c[0].v,a.c[1].v}*akita_cuda::Ext{b.c[0].v,b.c[1].v};
 return E::from(F{r.c0},F{r.c1});
}
BLK_HD inline E operator*(E a,F b){return E::from(a.c[0]*b,a.c[1]*b);}
BLK_HD inline E operator*(F b,E a){return a*b;}
BLK_HD inline E operator+(E a,F b){return E::from(a.c[0]+b,a.c[1]);}
BLK_HD inline E operator-(E a,F b){return E::from(a.c[0]-b,a.c[1]);}
BLK_HD inline bool operator==(E a,E b){return a.c[0]==b.c[0] && a.c[1]==b.c[1];}
"""
        + s[s.index("BLK_HD inline bool operator!=(const E") :]
    )
    s = (
        s[: s.index("// With x = a + b X")]
        + r"""
BLK_HD inline E inv(const E& x){
 F a=x.c[0],b=x.c[1],n=inv(a*a-F{2}*(b*b));
 return E::from(a*n,-b*n);
}
"""
        + s[s.index("// Bytes. F_from_bytes") :]
    )
    path.write_text(s.replace(" | a.c[2].v", "").replace("i < 3;", "i < E_DEGREE;"))
    edit(
        root / "chain/chain.h",
        ("i < 3; i++) x.c[i]", "i < E_DEGREE; i++) x.c[i]"),
        (" & (int)F_from_word(w2, x.c[2])", ""),
    )
    edit(root / "iop/tensor.h", (" | a.c[2].v", ""))
    edit(
        root / "engine/table.h",
        ("deg == 3", "deg == E_DEGREE"),
        (", x.c[2] = p[2]", ""),
        (" && x.c[2] == F::zero()", ""),
        (", p[2] = x.c[2]", ""),
    )
    edit(
        root / "iop/context.h",
        ("E::from(c[3 * b], c[3 * b + 1], c[3 * b + 2])", "E::from(c[2*b],c[2*b+1])"),
    )
    edit(
        root / "numbers/setting.h",
        ("#pragma once", "#pragma once\n#include <cstdlib>"),
        (
            's.field_name = "2^64 - 2^32 + 1";',
            's.field_name = "atlas-fp64-ext2"; s.degree=2; s.e_bytes=16; if (std::getenv("PSC_TEST_120")) s.target=120; if (std::getenv("PSC_TEST_WORK")) s.set_work(ErrorKind::FIELD, Scope::REQUEST, 5);',
        ),
        ("Big::two_to(64) - Big::two_to(32) + Big(1)", "Big::two_to(64) - Big(59)"),
    )
    # Separate experiment domain, never emit a production proof.
    edit(
        root / "chain/public.h",
        ("(u64)BLK_FIELD, (u64)BLK_HASH", "(u64)0x41544c32, (u64)BLK_HASH"),
    )
    # Three levels pay for epsilon, i variable challenges, y and a line challenge.
    edit(
        root / "iop/tests/psc_chain_test.cpp",
        (
            "w.row.size() * E_BYTES",
            "w.row.size() * E_BYTES + 12 * (setting().work_of(ErrorKind::FIELD,Scope::REQUEST)?setting().nonce_bytes:0)",
        ),
    )
    edit(
        root / "iop/tests/batt_test.cpp",
        (
            "batt_masks(c.k_col) * E_BYTES",
            "(batt_masks(c.k_col) * E_BYTES + (c.k_col+2)*(setting().work_of(ErrorKind::FIELD,Scope::REQUEST)?setting().nonce_bytes:0))",
        ),
    )
    edit(
        root / "iop/tests/batt_shown_test.cpp",
        (
            "scalars * E_BYTES",
            "scalars * E_BYTES + (c.links*(c.k_col+3)+(c.links>1?c.k_col+2:0))*(setting().work_of(ErrorKind::FIELD,Scope::REQUEST)?setting().nonce_bytes:0)",
        ),
    )
    for test in tests[:-1]:
        edit(
            root / f"iop/tests/{test}.cpp",
            (
                "from_u64(rng.word()), from_u64(rng.word()), from_u64(rng.word())",
                "from_u64(rng.word()), from_u64(rng.word())",
            ),
        )


def build(item):
    root, test = item
    src = (
        here / "psc-cross.cpp"
        if test == "psc-cross"
        else root / f"iop/tests/{test}.cpp"
    )
    exe = root / test
    subprocess.run(
        [
            os.environ.get("CXX", "clang++"),
            "-std=c++20",
            "-O3",
            "-DBLK_FIELD=2",
            "-I",
            root,
            "-I",
            cuda,
            "-iquote",
            fp,
            src,
            "-o",
            exe,
        ],
        check=True,
    )
    return exe


with tempfile.TemporaryDirectory() as tmp:
    roots = [fp / "blocks", Path(tmp) / "ext2"]
    shutil.copytree(roots[0], roots[1])
    ext2(roots[1])
    # Both builds write only to temporary directories.
    roots[0] = Path(tmp) / "ext3"
    shutil.copytree(fp / "blocks", roots[0])
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(build, (root, test)) for root in roots for test in tests]
    for j in jobs:
        exe = j.result()
        print(exe.parent.name, exe.name, flush=True)
        env = os.environ.copy()
        env.pop("PSC_TEST_WORK", None)
        env.pop("PSC_TEST_120", None)
        if exe.parent.name == "ext2":
            if exe.name == "psc_chain_test":
                r = subprocess.run(
                    [exe], cwd=exe.parent, env=env, capture_output=True, text=True
                )
                assert (
                    r.returncode
                    and "PSC epsilon, tree: the error is above the target" in r.stderr
                ), r.stderr
                print("work=0 expected rejection", r.stderr.splitlines()[0])
                print("work=5 FIELD/REQUEST, target=128", flush=True)
                subprocess.run(
                    [exe], cwd=exe.parent, env=dict(env, PSC_TEST_WORK="5"), check=True
                )
                print("target=120 work=0 (host chain tests only)", flush=True)
            if exe.name == "batt_test":
                # A different valid final nonce can change the final evaluation point.
                r = subprocess.run(
                    [exe],
                    cwd=exe.parent,
                    env=dict(env, PSC_TEST_WORK="5"),
                    capture_output=True,
                    text=True,
                )
                assert (
                    r.returncode == 1 and "ACCEPTED with byte 101 altered" in r.stdout
                ), r
                print(
                    "target=128 work=5 mutation counterexample (last nonce)",
                    r.stdout.strip(),
                    flush=True,
                )
            env["PSC_TEST_120"] = "1"
        subprocess.run([exe], cwd=exe.parent, env=env, check=True)
