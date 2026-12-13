"""Build three isolated host variants of the pinned FlashProve headers."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, shutil, subprocess, sys, tempfile

fp, cuda = [Path(x).resolve() for x in sys.argv[1:3]]
here = Path(__file__).resolve().parent
pin = "9e2bdd8ff5bf9c62f18263d7dac189b0400b260c"
native = sys.argv[3:] == ["--native"]
subprocess.run(["git", "-C", fp, "merge-base", "--is-ancestor", pin, "HEAD"], check=True)
if not native:
    # Keep the historical overlay comparisons pinned even on the port branch.
    archive = tempfile.TemporaryDirectory()
    data = subprocess.check_output(["git", "-C", fp, "archive", pin, "blocks", "prover", "verifier/src"])
    fp = Path(archive.name)
    subprocess.run(["tar", "-xf", "-"], input=data, cwd=fp, check=True)
tests = ["psc_chain_test", "batt_test", "batt_shown_test", "psc-cross"]


def edit(path, *pairs):
    s = path.read_text()
    for a, b in pairs:
        assert a in s, (path, a)
        s = s.replace(a, b)
    path.write_text(s)


def akita_base(root):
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
    return s


def akita3(root):
    import sympy as sp

    p = 2**64 - 59
    x = sp.Symbol("x")
    f = sp.Poly(x**3 - x - 1, x, modulus=p)
    assert f.is_irreducible
    r = pow(2, pow(3, -1, p - 1), p)
    assert pow(r, 3, p) == 2
    print(f"p={p} cube_root_2={r} X^3-X-1 irreducible", flush=True)
    path = root / "field/field.h"
    s = akita_base(root).replace(", NR=2", "")
    s = s[: s.index("constexpr u64 NR =")] + s[s.index("constexpr unsigned F_BITS") :]
    s = (
        s[: s.index("// (a b)_0")]
        + r"""
// Six products. X^3 = 1 + X and X^4 = X + X^2.
BLK_HD inline E operator*(const E& x,const E& y){
 const F a=x.c[0],b=x.c[1],c=x.c[2],d=y.c[0],e=y.c[1],f=y.c[2];
 const F t0=a*d,t4=c*f,m=b*e;
 const F t1=(a+b)*(d+e)-t0-m,t2=(a+c)*(d+f)-t0-t4+m,t3=(b+c)*(e+f)-m-t4;
 return E::from(t0+t3,t1+t3+t4,t2+t4);
}
"""
        + s[s.index("BLK_HD inline E operator*(const E &a, F b)") :]
    )
    s = (
        s[: s.index("// With x = a + b X")]
        + r"""
BLK_HD inline E inv(const E& x){
 const F a=x.c[0],b=x.c[1],c=x.c[2];
 const F A=(a+c)*(a+c)-b*(b+c),B=c*c-a*b,C=b*b-c*(a+c);
 const F n=inv(a*A+c*B+b*C);
 return E::from(A*n,B*n,C*n);
}
"""
        + s[s.index("// Bytes. F_from_bytes") :]
    )
    path.write_text(s)
    edit(
        root / "numbers/setting.h",
        ('s.field_name = "2^64 - 2^32 + 1";', 's.field_name = "atlas-fp64-X3-X-1";'),
        ("Big::two_to(64) - Big::two_to(32) + Big(1)", "Big::two_to(64) - Big(59)"),
    )
    edit(
        root / "chain/public.h",
        ("(u64)BLK_FIELD, (u64)BLK_HASH", "(u64)0x41544c33, (u64)BLK_HASH"),
    )


def ext2(root):
    path = root / "field/field.h"
    s = akita_base(root)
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
            *(["-DBLK_AKITA"] if native else []),
            *(["-DSEGMENT_CHECK"] if root.name == "boundary" else []),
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


def boundary(root):
    vf = fp / "verifier/src"
    # toy_support and send.h have mutually exclusive SendAccess definitions.
    req = (root / "iop/req_rows.h").read_text()
    (root / "req-slice.h").write_text(
        "namespace blk {\n"
        + req[req.index("struct ReqTerm {") : req.index("// Builds a segment")]
        + "}\n"
    )
    engine = (vf / "vf_subproof_engine.h").read_text()
    engine = engine[engine.index("struct HRow {") : engine.index("/* A plan (such as")]
    (root / "engine-slice.h").write_text(
        engine.replace('#include "vf_transcript_calls.h"', "")
    )
    door = (vf / "vf_subproof_segment.h").read_text()
    (root / "door-slice.h").write_text(
        door[door.index("static blk::IndexWeights rowWeights(") :]
    )
    # Keep the chain, mask-slot counts, field and target checks. Use known zero masks.
    edit(
        root / "iop/tests/psc_chain_test.cpp",
        ("row = random_Es(rng, masks);", "row.assign(masks,E::zero());"),
        ("mask = random_Es(rng, fresh);", "mask(fresh,E::zero());"),
    )
    for test in ("psc_chain_test", "psc-cross"):
        subprocess.run([build((root, test))], cwd=root, check=True)


if native or sys.argv[3:] == ["--boundary"]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "boundary"
        shutil.copytree(fp / "blocks", root)
        if not native:
            akita3(root)
        boundary(root)
    sys.exit()

with tempfile.TemporaryDirectory() as tmp:
    roots = [fp / "blocks", Path(tmp) / "ext2"]
    shutil.copytree(roots[0], roots[1])
    ext2(roots[1])
    roots.append(Path(tmp) / "akita3")
    shutil.copytree(roots[0], roots[2])
    akita3(roots[2])
    # All builds write only to temporary directories.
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
