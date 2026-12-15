"""Instrument a disposable copy of a standalone plain Q10 verifier build.

Keep the stock Akita checkout untouched. The binary is for recording the
accepted application transcript, outside all time and memory measurements.
"""
from pathlib import Path
import shutil
import sys


src, out = map(Path, sys.argv[1:])
out.mkdir()
for f in ("Cargo.toml", "Cargo.lock"):
    shutil.copyfile(src / f, out / f)
out = out / "src"
shutil.copytree(src / "src", out)


def edit(name, old, new):
    p = out / name
    s = p.read_text()
    assert s.count(old) == 1, (name, old)
    p.write_text(s.replace(old, new))


with (out / "main.rs").open("a") as f:
    f.write("""
// The application uses Jolt's work method directly. Its raw nonce is
// outside the stock Akita context records.
thread_local! {
    static WORK: std::cell::RefCell<Vec<(usize,u32)>> = const { std::cell::RefCell::new(Vec::new()) };
}
fn mark_guard(bits: u32) {
    if bits > 0 {
        WORK.with(|v|v.borrow_mut().push((akita_transcript::thread_events().len(), bits)));
    }
}
fn record_app(part: &str, red: &[u8]) -> Result<()> {
    use akita_transcript::{thread_events, ChallengeCodec, ProtocolMessageKind as Kind, TranscriptEvent};
    let mut total = 0;
    let work = WORK.with(|v| v.take());
    let mut pending = work.into_iter().peekable();
    for (pos,TranscriptEvent::Context(e)) in thread_events().into_iter().enumerate() {
        if let Some(&(_,bits)) = pending.next_if(|x| x.0 == pos).as_ref() {
            let size = 1+red[total..].iter().position(|z| z & 128 == 0).ok_or("work length")?;
            eprintln!("guard,{part},{total},{bits},{size}");
            total += size;
        }
        let stage = u32::from_le_bytes(e.site_id[12..16].try_into()?);
        let j = u32::from_le_bytes(e.site_id[16..20].try_into()?);
        let n = if e.kind == Kind::Challenge as u32 {
            let size = e.challenge_bytes as usize;
            let hi = size / 16;
            let mut candidates = (1..=hi).rev().filter(|&n| E::challenge_bytes(n) == Some(size));
            let n = candidates.next().ok_or("unknown squeeze")?;
            if candidates.next().is_some() { return Err("ambiguous squeeze".into()); }
            n
        } else { 0 };
        if e.kind == Kind::ProofAtoms as u32 { total += e.encoded_bytes as usize; }
        eprintln!("context,{part},{stage},{j},{},{},{},{},{n}",
            e.kind, e.atom_count, e.encoded_bytes, e.challenge_bytes);
    }
    if red.len() != total || pending.next().is_some() { return Err("application length".into()); }
    Ok(())
}
""")
for file, part in (("columns.rs", "reduction"), ("qa.rs", "qa-products"), ("residual.rs", "products")):
    if file != "columns.rs":
        call = "let mut ch = new_verifier_channel(self.tag(), &red);"
        edit(file, call, "akita_transcript::clear_thread_events();\n        " + call)
    check = "        ch.check_eof()?;"
    edit(file, check, check + f'\n        crate::record_app("{part}", &red)?;')
for name, kind, limit in (("residual.rs", "scalar", "n"), ("fraction.inc", "fraction", "depth_bits")):
    start = "    for depth in x.len().." + limit + " {"
    edit(name, start, f'    eprintln!("tree,{kind},{{first}},{{}},{{{limit}}},{{weighted}}", x.len());\n' + start)
if (out / "shift_work.inc").exists():
    edit("shift_work.inc", "        jolt_transcript::VerifierTranscript::check_grind(self, difficulty)",
         "        crate::mark_guard(difficulty);\n        jolt_transcript::VerifierTranscript::check_grind(self, difficulty)")
