"""Add plan and opening diagnostics to a disposable context-recording verifier."""
from pathlib import Path
import sys

p = Path(sys.argv[1])/'src/residual.rs'
code = p.read_text()
needle = '    check(&points, &groups)?;\n    // Hold all arithmetic transcripts fixed'
assert code.count(needle)==1
code = code.replace(needle,'''    let layout = row.profiles().opening_layout()?;
    let plan = akita_config::derive_transcript_grinding_plan::<Coef>(row.schedule(), &layout, None)?;
    eprintln!("plan,{},{},{},{},{}", plan.nominal_capacity_bits(), plan.expanded_query_count(),
              plan.total_nonce_bits(), plan.nonce_max_bytes(), proof.len());
    for (i, run) in plan.runs().iter().enumerate() {
        let id = format!("{:?}",run.site()).replace(',',"|");
        eprintln!("run,{i},{:?},{},{},{},{},{},{},{},{}", run.kind(), run.site().level(),
                  run.loss_factor(),run.multiplicity(),run.grind_bits(),run.nonce_bits(),
                  run.challenge_set_bits(),run.nonce_max_bytes()?, id);
    }
    for (i,(x,y)) in points.iter().enumerate() {
        eprintln!("group,{i},{},{}", x.len(), y.len());
    }
    akita_transcript::clear_thread_events();
    check(&points, &groups)?;
    for akita_transcript::TranscriptEvent::Context(e) in akita_transcript::thread_events() {
        let [family,inv,level,stage,rnd,lane,sub,detail]: [u32;8] = e.site_id.as_chunks::<4>().0
            .iter().map(|a| u32::from_le_bytes(*a)).collect::<Vec<u32>>().try_into().unwrap();
        eprintln!("pcs,{family},{inv},{level},{stage},{rnd},{lane},{sub},{detail},{},{},{},{}",
                  e.kind,e.atom_count,e.encoded_bytes,e.challenge_bytes);
    }
    // Hold all arithmetic transcripts fixed''')
p.write_text(code)
