"""Build sources for the optional paged experiment. Only edit newly copied files."""
from pathlib import Path
import shutil
import sys

akita, plain, dst = (Path(x).resolve() for x in sys.argv[1:])
dst.mkdir()
base = dst.with_name(dst.name + "-source")
shutil.copytree(akita, base, ignore=shutil.ignore_patterns(".git", "target"))
shutil.copytree(plain / "src", dst / "src")
shutil.copyfile(plain / "Cargo.lock", dst / "Cargo.lock")
manifest = (plain / "Cargo.toml").read_text()
prefix = manifest.split('akita-config = { path = "', 1)[1].split('/crates/akita-config"', 1)[0]
assert prefix and 'path = "' + prefix + '/crates/akita-verifier"' in manifest
(dst / "Cargo.toml").write_text(manifest.replace('path = "'+prefix+'/crates/', 'path = "'+str(base)+'/crates/'))


def edit(p, *pairs):
    source=p.read_text()
    for a,b in pairs:
        assert source.count(a)==1,(p,a)
        source=source.replace(a,b)
    p.write_text(source)


verifier = base / "crates/akita-verifier/src"
# The new case supplies no input. Prepare the original terminal cache on
# exactly its schedule from the seed. Keep all admission and Defer checks.
edit(verifier/"prepared_cache.rs",
     ("pub enum TrustedTerminalCache<'a> {","""pub enum TrustedTerminalCache<'a> {
    /// Recompute locally, no supplied artifact.
    Seeded,"""),
     ("let (metadata, prepared) = match artifact {","""let (metadata, prepared) = match artifact {
                    TrustedTerminalCache::Seeded => {
                        let seed = setup.expanded().descriptor().setup_seed.clone();
                        let local = akita_types::AkitaExpandedSetup::<F>::derive_stream(
                            seed.clone(), expected_binding.setup_field_elements)?;
                        let raw = AkitaVerifierSetup::from_parts(std::sync::Arc::new(local),
                            akita_types::SetupPrefixVerifierRegistry::new(seed))?;
                        return Self::prepare(&raw, [requirement]);
                    }"""))
# Read-only reference logging for the independent direct scan. Never use
# printed values as input to any verification.
edit(verifier/"setup_contribution/scan/mod.rs",
     ("let plan = &self.plan;\n        match &self.mode {",
      "let plan = &self.plan;\n        let result = match &self.mode {"),
     ("        }\n    }\n}\n\nfn evaluate_reduced_direct","""        };
        if std::env::var_os("AKITA_SCAN_VALUES").is_some() {
            if let Ok(v) = &result { eprintln!("direct value {:?}", v); }
        }
        result
    }
}

fn evaluate_reduced_direct"""))
shutil.copyfile(Path(__file__).with_name("pages.inc"),dst / "src/pages.inc")
call = "verifier.batched_verify(proof, domain, statement, BasisMode::Lagrange, SetupPolicy::Check(None))?;"
if call not in (dst / "src/residual.rs").read_text():
    call = """verifier.batched_verify(
            proof,
            domain,
            statement,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        )?;"""
edit(dst / "src/residual.rs",
     ('include!("joint.inc");','include!("joint.inc");\ninclude!("pages.inc");'),
     ('let verifier = judge.verifier(setup.verifier(judge)?)?;',
      'let verifier = pages::Reader::new(setup,judge)?;'),
     (call,
      'verifier.verify(proof,domain,statement)?;'))
