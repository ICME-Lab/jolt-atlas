//! Count physical elements and semantic operations for one public workload.
use qwen3_proof::{
    dictionary::*, forward::*, model::*, pcs::Registration, policy::*, ranges, trace::*,
    vocab::Top, wire::Wire, Result,
};
use serde_json::json;
use std::{env, path::Path};
fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    let host = Host(Model::load(Path::new(&args[1]))?);
    let r = Registration::load(Path::new(&args[2]), &args[3])?;
    let req = Request::read(Path::new(&args[4]))?;
    let mut io = Wire::new(&r.pin, &req.bytes(), None)?;
    let tr = run(&host, &req)?;
    let report = decide(&req, &tr.leaders)?;
    let p = Advice::exchange(&mut io, &req, Some(&tr))?;
    let a = io.position();
    let alpha = Alphabet::exchange(&mut io, p.shape, Some(&tr))?;
    let b = io.position();
    let (top, words) = Top::exchange(&mut io, &r, &p, req.policy, Some((&host, &tr)), false)?;
    let m = io.position();
    let n = p.shape.n;
    let t = p.shape.live;
    let mut max_gap = 0;
    let mut gt = 0;
    let mut zsum = 0;
    for (l, block) in tr.blocks.iter().enumerate() {
        for h in 0..16 {
            for j in 0..t {
                let row = p.row(l, j, h);
                let q = &block.rot[h / 8][j * K + h % 8 * 128..][..128];
                for k in 0..=j {
                    let v = &block.rot[2][k * K + h / 2 * 128..][..128];
                    let s = q
                        .iter()
                        .zip(v)
                        .map(|(&a, &b)| i64::from(a) * i64::from(b))
                        .sum::<i64>();
                    let gap = row.shift - s;
                    gt += usize::from(gap >= 131072);
                    max_gap = max_gap.max(gap);
                    zsum += usize::from(gap < 131072 && r.c.mass[gap as usize] > 0)
                }
            }
        }
    }
    let groups = ranges::layout_size(&p);
    let raw = groups * n * K;
    let out = words.iter().map(|w| w.len()).sum::<usize>();
    let size = p.shape.size();
    let padded = (groups / (4194304 / size)) * 4194304
        + if groups.is_multiple_of(4194304 / size) {
            0
        } else {
            (groups % (4194304 / size)).next_power_of_two() * size
        };
    let live = STAGES * t * K;
    let qkv = 4 * L * t * K;
    let rot = 3 * L * t * K;
    let xy = STAGES * t * 8
        + live * 12
        + qkv * 4
        + rot * 2
        + rot * 4
        + L * 16 * t * 24
        + req.response.len() * 20 * 8;
    println!(
        "{}",
        json!({"targets":req.response.len(),"live":t,"padded_time":n,"matches":report.matches,
            "first_difference":report.first_difference,"registration":r.pin,"model_cells":M*TILE,
            "trace_cells":PLANES*size,"early_words":PLANES,"uncompressed_numeric_trace":xy,
            "histogram_cells":alpha.size()*8,"range_planes":groups,"range_sites":raw,"range_sites_padded":padded,
            "output_range":out,"live_vocabulary":V*req.response.len(),"live_gates":rot,
            "live_causal":L*16*t*(t+1)/2,"nonzero_exp":zsum,"gap_peak":max_gap,"displaced":gt,
            "lookup_padding_rectangle":L*16*n*n,"advice_bytes":a-17,"tail_bytes":b-a,"readout_bytes":m-b,
            "score_reads":top.reports(),"wide_qkv":p.extra[Y..ROT].iter().map(Vec::len).sum::<usize>(),
            "directions_high":p.extra[U..LO].iter().map(Vec::len).sum::<usize>(),
            "small_heads":p.roots.iter().filter(|r|r.d<65536).count()
        })
    );
    Ok(())
}
