//! I0150. One extra signed Akita group for 28 layers. All reader
//! challenges follow the outer commitments. The selected format omits the
//! index list. Counts commits the multiplicities too. Slots commits the signed
//! corrections, leaving their channel directory public.
use super::*;
include!("fraction.inc");
include!("late.inc");
include!("saturated.inc");
include!("fraction_cut.inc");
include!("pooled.inc");
#[path = "qa_interval.rs"]
mod interval;
#[path = "qa_reads.rs"]
mod reads;
use reads::{Book, Rect, Weighted};

pub(super) const TAG: &[u8] = b"atlas/qwen3-q10/qa-winner/v1";
const D: usize = 128;
const Y: usize = 24;
const A: usize = 48;
const ROT: usize = 72;
const V: usize = 96;
const OUT: usize = 104;
const U: usize = 120;
const SHAPES: [(usize, usize); 3] = [(0, 128), (128, 64), (192, 8)];
fn plan(n: usize) -> Result<AkitaCommitmentScheme<Coef>> {
    let pin = match n {
        15 => "9dd8c3afc7f0137067a608539ffe1ff6eafc7bbb3b3cf45b2367b0cac139a3ce",
        17 => "b121378586db82b61b3b3054973d710e83ab51e8de3f13d229ab5959955e6418",
        19 => "28fa095795a5ed6478265c594861c012a8be8df151f36c8b586ffc082d8578dd",
        _ => return Err("unsupported attention height".into()),
    };
    let bytes = bounded(Path::new(&format!("qa-{n}.akita")), 1 << 18)?;
    if catalog_pin(TAG, &bytes) != pin {
        return Err("qa catalog pin".into());
    }
    Ok(AkitaCommitmentScheme::<Coef>::new(
        TrustedScheduleCatalog::<Coef>::from_artifact_bytes(&bytes, CHUNKS)?,
    ))
}

fn scale(s: i64) -> Result<i64> {
    if !(0..=1 << 53).contains(&s) {
        return Err("QK energy".into());
    }
    let h = (32 * s + 4295).isqrt();
    Ok(((1 << 31) + h) / (2 * h))
}
fn plane(h: usize) -> usize {
    if h < 24 {
        h
    } else {
        V + h - 24
    }
}

// At high positions move the known winner to the omitted diagonal,
// even when it was already there. The other query of a GQA pair may
// select a different winner.
fn source(t: usize, r: usize, s: usize, p: &[usize]) -> (usize, usize) {
    if s <= r {
        return (r, s);
    }
    let i = t - 1 - r;
    let j = t - 1 - s;
    (i, if j == p[i] { i } else { j })
}

// Each new format retains the earlier reductions, with new encodings.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Format {
    Raw,
    Interval,
    Weighted,
    Grouped,
    Rows,
    Selected,
    Counts,
    Slots,
    Packed,
    Reciprocals,
}

pub(super) fn expanded() -> bool {
    matches!(
        std::env::var("AKITA_QA").as_deref(),
        Ok("linear"
            | "linearall"
            | "cut"
            | "cutall"
            | "window"
            | "windowall"
            | "compact"
            | "stage"
            | "scores"
            | "compactall"
            | "stageall"
            | "scoresall"
            | "paired"
            | "chunked")
    )
}

struct Data {
    expanded: bool,
    bands: bool,
    weighted: bool,
    grouped: bool,
    norm: bool,
    selected: bool,
    counted: bool,
    slots: bool,
    format: Format,
    trig: Vec<i64>,
    exp: Vec<i64>,
    t: usize,
    rows: usize,
}
struct Layer {
    gain: Vec<i64>,
    bounds: Vec<interval::Window>,
    energy: Vec<i64>,
    sigma: Vec<i64>,
    peak: Vec<usize>,
    high: Vec<Vec<u32>>,
    // Prover only. U uses query, mirror row, key in that order.
    words: Arc<Vec<i16>>,
    rem: Vec<u16>,
    slack: Vec<u16>,
    shifts: Vec<(usize, u32)>,
    carries: std::collections::BTreeMap<usize, Vec<u8>>,
}
impl Layer {
    fn new(gain: Vec<i64>) -> Self {
        Self {
            gain,
            bounds: vec![],
            energy: vec![],
            sigma: vec![],
            peak: vec![],
            high: vec![vec![]; U],
            words: Arc::default(),
            rem: vec![],
            slack: vec![],
            shifts: vec![],
            carries: Default::default(),
        }
    }
    // Zero-initialize the entire pair, including unobserved rows and
    // the other slack. The signed offset is applied at commitment time.
    fn carry(cells: &mut std::collections::BTreeMap<usize, Vec<u8>>, h: usize, i: usize, row: &[u8; 2 * D]) {
        let tile = cells.entry(128 * h + i / 8).or_insert_with(|| vec![0; 2048]);
        for (dst, src) in tile.chunks_exact_mut(1024).zip(row.chunks_exact(D)) {
            dst[(i % 8) * D..][..D].copy_from_slice(src);
        }
    }
    fn data(&self, t: usize, j: usize) -> &[i16] {
        &self.words[j * t * D..][..t * D]
    }
    fn keys(&self, t: usize, h: usize) -> &[usize] {
        &self.peak[h * t..][..t]
    }
    fn full(&self, t: usize, j: usize) -> Vec<i32> {
        let mut x: Vec<_> = self.data(t, j).iter().map(|&a| i32::from(a)).collect();
        if j < U {
            for &w in &self.high[j] {
                x[idx(w)] += (val(w) as i32) << 16;
            }
        }
        x
    }
    fn put(words: &mut [i16], high: &mut Vec<u32>, i: usize, x: i64) -> Result<()> {
        let short = x as i16;
        let h = (x - i64::from(short)) >> 16;
        if !(-127..=127).contains(&h) {
            return Err("qa high coefficient".into());
        }
        words[i] = short;
        if h != 0 {
            high.push(((i as u32) << 8) | (h + 128) as u32)
        }
        Ok(())
    }
    fn write(&self, wire: &mut Vec<u8>, d: &Data) {
        if !d.norm && self.bounds.is_empty() {
            for s in &self.energy {
                wire.extend_from_slice(&s.to_le_bytes())
            }
        } else if !d.norm {
            interval::encode(self, wire)
        }
        if !d.selected {
            for &p in &self.peak {
                wire.extend_from_slice(&(p as u16).to_le_bytes())
            }
        }
        if d.slots {
            return;
        }
        for hi in &self.high {
            wire.extend_from_slice(&(hi.len() as u32).to_le_bytes());
            for &w in hi {
                wire.extend_from_slice(&w.to_le_bytes())
            }
        }
    }
    fn read(&mut self, src: &mut &[u8], d: &Data) -> Result<()> {
        let t = d.t;
        if d.bands && !d.norm {
            interval::parse(self, src, t)?
        } else if !d.norm {
            for _ in 0..24 * t {
                let s = i64::from_le_bytes(pop(src)?);
                self.sigma.push(scale(s)?);
                self.energy.push(s);
            }
        }
        if !d.selected {
            for i in 0..16 * t {
                let p = u16::from_le_bytes(pop(src)?) as usize;
                if p > i % t || (i % t >= d.rows && p != 0) {
                    return Err("noncausal qa key".into());
                }
                self.peak.push(p);
            }
        }
        if d.slots {
            return Ok(());
        }
        for (j, row) in self.high.iter_mut().enumerate() {
            let n = u32::from_le_bytes(pop(src)?) as usize;
            if n > t * D || ((A..ROT).contains(&j) && n != 0) {
                return Err("qa correction count".into());
            }
            for _ in 0..n {
                let w = u32::from_le_bytes(pop(src)?);
                if val(w) == 0
                    || val(w).unsigned_abs() > 127
                    || idx(w) >= t * D
                    || row.last().is_some_and(|&v| idx(v) >= idx(w))
                {
                    return Err("noncanonical qa high".into());
                }
                row.push(w)
            }
        }
        Ok(())
    }

    fn inputs(&mut self, d: &Data, a: &[Vec<i64>], hist: &mut [u32]) -> Result<attention::QueryBatch> {
        let t = d.t;
        let n = t * D;
        self.words = Arc::new(vec![0; (U + t / 16) * n]);
        let words = Arc::get_mut(&mut self.words).ok_or("qa layer already shared")?;
        let mut rotated = [vec![], vec![], vec![]];
        self.energy = vec![0; 24 * t];
        self.sigma = vec![scale(0)?; 24 * t];
        for h in 0..32 {
            let mut raw = Vec::with_capacity(d.rows * D);
            for line in a[h / 8].chunks_exact(K) {
                raw.extend_from_slice(&line[(h % 8) * D..][..D]);
            }
            for (i, &x) in raw.iter().enumerate() {
                Self::put(&mut words[plane(h) * n..], &mut self.high[plane(h)], i, x)?;
            }
            if h >= 24 {
                continue;
            }
            let g = &self.gain[usize::from(h >= 16) * D..][..D];
            let y = norm(&raw, g)?;
            for i in 0..d.rows {
                let s = raw[i * D..][..D].iter().map(|x| x * x).sum::<i64>();
                self.energy[h * t + i] = s;
                self.sigma[h * t + i] = scale(s)?;
                let rot = rotate(&y[i * D..][..D], &d.trig, i)?;
                for (c, &v) in rot.iter().enumerate() {
                    let z = i * D + c;
                    Self::put(&mut words[(Y + h) * n..], &mut self.high[Y + h], z, y[z])?;
                    Self::put(&mut words[(ROT + h) * n..], &mut self.high[ROT + h], z, v)?;
                    let g = self.gain[usize::from(h >= 16) * D + c];
                    let num = raw[z] * self.sigma[h * t + i] * g + (1 << 23);
                    words[(A + h) * n + z] = (((num >> 8) & 65535) - H) as i16;
                    hist[((num & 255) << 8) as usize] += 1;
                    let k = i * 64 + c % 64;
                    let trig =
                        y[z] * d.trig[k] + y[z ^ 64] * d.trig[64 * t + k] * if c < 64 { -1 } else { 1 };
                    hist[(((trig + 8) & 15) << 12) as usize] += 1;
                }
            }
        }
        hist[0] += (24 * (t - d.rows) * D) as u32;
        hist[32768] += (24 * (t - d.rows) * D) as u32;
        for (dst, (start, heads)) in rotated.iter_mut().zip([(ROT, 16), (ROT + 16, 8), (V, 8)]) {
            let all: Vec<_> = (start..start + heads).map(|j| self.full(t, j)).collect();
            for i in 0..d.rows {
                for h in &all {
                    dst.push(h[i * D..][..D].try_into()?)
                }
            }
        }
        let [q, k, v] = rotated;
        attention::QueryBatch::new(q, k, v, &d.exp)
    }
    fn generate(&mut self, d: &Data, src: &mut &[u8], m: &mut [u32], hist: &mut [u32]) -> Result<()> {
        let t = d.t;
        let n = t * D;
        let a = (0..4)
            .map(|_| bridge(src, 24, d.rows))
            .collect::<Result<Vec<_>>>()?;
        let batch = self.inputs(d, &a, hist)?;
        // Never round a score or mask a bad row to fit a lookup.
        let outputs: Vec<_> = (0..16)
            .into_par_iter()
            .map(|h| {
                let mut p = vec![0usize; t];
                let mut gaps = vec![0i64; t * t / 2];
                let mut o = vec![0; n];
                let mut slack = vec![0u16; 2 * n];
                let mut carries = vec![];
                for i in 0..d.rows {
                    let out = &mut o[i * D..][..D];
                    let den = batch.products(i * 16 + h, false, &mut [0i64; 1024], out, |peak, scores| {
                        let key = scores.iter().position(|&q| q == peak).unwrap();
                        p[i] = key;
                        if i < t / 2 {
                            for (j, &s) in scores.iter().enumerate() {
                                gaps[i * t + j] = peak - s
                            }
                        } else {
                            let r = t - 1 - i;
                            for j in 0..i {
                                let s = t - 1 - j;
                                gaps[r * t + s] = peak - scores[if j == key { i } else { j }];
                            }
                        }
                    });
                    let mut row = [0u8; 2 * D];
                    for (c, v) in out.iter_mut().enumerate() {
                        let a = 2 * *v + den;
                        *v = a.div_euclid(2 * den);
                        let l = a - 2 * den * *v;
                        let r = 2 * den - 1 - l;
                        if l < 0 || r < 0 || den > 127 * t as i64 {
                            return Err("rounding slack bounds");
                        }
                        slack[i * D + c] = l as u16;
                        slack[n + i * D + c] = r as u16;
                        row[c] = (l >> 16) as u8;
                        row[D + c] = (r >> 16) as u8;
                    }
                    if row.iter().any(|&e| e != 0) {
                        if !d.expanded {
                            return Err("rounding slack exceeds one word");
                        }
                        carries.push((i, row));
                    }
                }
                Ok::<_, &'static str>((p, gaps, o, slack, carries))
            })
            .collect();
        let words = Arc::get_mut(&mut self.words).ok_or("qa layer already shared")?;
        self.slack = vec![0; 32 * n];
        for (h, output) in outputs.into_iter().enumerate() {
            let (p, gaps, o, slack, carries) = output?;
            for (i, row) in carries {
                Self::carry(&mut self.carries, h, i, &row);
            }
            self.peak.extend(p);
            for (i, x) in o.into_iter().enumerate() {
                Self::put(&mut words[(OUT + h) * n..], &mut self.high[OUT + h], i, x)?;
            }
            self.slack[h * n..][..n].copy_from_slice(&slack[..n]);
            self.slack[(16 + h) * n..][..n].copy_from_slice(&slack[n..]);
            for x in slack {
                hist[x as usize] += 1
            }
            for (j, gap) in gaps.into_iter().enumerate() {
                let (gap, delta) = attention::gap_words(gap, d.expanded)?;
                if delta != 0 {
                    self.shifts.push((h * t * t / 2 + j, delta));
                }
                let u = (gap >> 16) as usize;
                words[U * n + h * t * t / 2 + j] = (u as i64 - H) as i16;
                self.rem.push(gap as u16);
                hist[gap as u16 as usize] += 1;
                if !m.is_empty() {
                    m[u] += 1;
                }
            }
        }
        for &x in &self.words[..U * n] {
            hist[(i64::from(x) + H) as usize] += 1;
        }
        Ok(())
    }
    fn leaves(&self, d: &Data, start: usize, count: usize) -> Vec<u16> {
        let mut out = vec![0u16; d.t * D * count];
        self.fill_range(d, start, &mut out);
        out
    }
    fn fill_range(&self, d: &Data, start: usize, out: &mut [u16]) {
        let t = d.t;
        let n = t * D;
        out.par_chunks_exact_mut(n).enumerate().for_each(|(k, dst)| {
            let j = start + k;
            match j {
                0..96 | 176..200 => {
                    let w = self.data(t, if j < 96 { j } else { j - 80 });
                    for (r, &x) in dst.iter_mut().zip(w) {
                        *r = (i64::from(x) + H) as u16
                    }
                }
                96..120 => {
                    let a = self.full(t, Y + j - 96);
                    for (i, r) in dst.iter_mut().enumerate() {
                        let k = (i / D) * 64 + i % 64;
                        let v = i64::from(a[i]) * d.trig[k]
                            + i64::from(a[i ^ 64]) * d.trig[64 * t + k] * if i % 128 < 64 { -1 } else { 1 };
                        *r = (((v + 8) & 15) << 12) as u16;
                    }
                }
                120..144 => {
                    let h = j - 120;
                    for (i, (&x, r)) in self.data(t, h).iter().zip(dst).enumerate() {
                        *r = low_byte(
                            i32::from(x),
                            self.sigma[h * t + i / D],
                            self.gain[usize::from(h >= 16) * D + i % D],
                        ) as u16;
                    }
                }
                _ => {
                    for (r, &x) in dst.iter_mut().zip(&self.slack[(j - 144) * n..]) {
                        *r = x
                    }
                }
            }
        });
    }
}

include!("packed.inc");

// I0163. While the model is traced the existing exact attention
// pass can fill the same private planes that the raw replay constructs.
// No commitment or challenge moves into this phase.
pub(in crate::response) struct Capture {
    d: Data,
    layers: Vec<Layer>,
    hist: Vec<Vec<u32>>,
    m: Vec<u32>,
    filled: usize,
}
impl Capture {
    fn new(model: &[u8], rows: usize, t: usize, format: Format) -> Result<Self> {
        let bands = format != Format::Raw;
        let mut bytes = &model[BODY * 9216 + 4096..];
        let d = Data {
            expanded: format == Format::Reciprocals && expanded(),
            bands,
            weighted: format >= Format::Weighted,
            grouped: format >= Format::Grouped,
            norm: format >= Format::Rows,
            selected: format >= Format::Selected,
            counted: format >= Format::Counts,
            slots: format >= Format::Slots,
            format,
            t,
            rows,
            trig: take(&mut bytes, 1, t * D),
            exp: take(&mut bytes, 1, 4096),
        };
        if d.trig.iter().any(|x| x.unsigned_abs() > 16)
            || d.exp[0] != 127
            || d.exp.iter().any(|&x| !(0..=127).contains(&x))
        {
            return Err("invalid qa tables".into());
        }
        let mut layers = vec![];
        for l in 0..BODY {
            let gain = take(&mut &model[l * 9216 + 4096..], 4, 256);
            if gain.iter().any(|x| x.unsigned_abs() > 1 << 18) {
                return Err("qa gain".into());
            }
            layers.push(Layer::new(gain));
        }
        let blocks = if t == 1024 { 4 } else { 1 };
        let hist = vec![vec![0u32; B]; blocks];
        let m = if format == Format::Reciprocals
            && matches!(std::env::var("AKITA_QA").as_deref(), Ok("paired" | "chunked"))
        {
            vec![]
        } else {
            vec![0u32; B]
        };

        Ok(Self {
            d,
            layers,
            hist,
            m,
            filled: 0,
        })
    }

    #[cfg(feature = "metal")]
    pub(in crate::response) fn grouped(model: &[u8], rows: usize, t: usize, norm: bool) -> Result<Self> {
        Self::new(
            model,
            rows,
            t,
            if matches!(
                std::env::var("AKITA_QA").as_deref(),
                Ok("reciprocals"
                    | "batched"
                    | "single"
                    | "late"
                    | "lateall"
                    | "joined"
                    | "split"
                    | "wide"
                    | "wideall"
                    | "linear"
                    | "linearall"
                    | "cut"
                    | "cutall"
                    | "window"
                    | "windowall"
                    | "compact"
                    | "stage"
                    | "scores"
                    | "compactall"
                    | "stageall"
                    | "scoresall"
                    | "paired"
                    | "chunked")
            ) {
                Format::Reciprocals
            } else if std::env::var("AKITA_QA").as_deref() == Ok("packed") {
                Format::Packed
            } else if std::env::var("AKITA_QA").as_deref() == Ok("slots") {
                Format::Slots
            } else if std::env::var("AKITA_QA").as_deref() == Ok("counts") {
                Format::Counts
            } else if std::env::var("AKITA_QA").as_deref() == Ok("selected") {
                Format::Selected
            } else if norm {
                Format::Rows
            } else {
                Format::Grouped
            },
        )
    }

    #[cfg(feature = "metal")]
    pub(in crate::response) fn step(&mut self, tiles: &[Vec<i64>]) -> Result<Vec<i64>> {
        let t = self.d.t;
        let n = t * D;
        let a = &mut self.layers[self.filled];
        let group = self.filled * self.hist.len() / BODY;
        let hist = &mut self.hist[group];
        let batch = a.inputs(&self.d, tiles, hist)?;
        let (out, records) = batch.capture(false, t, self.d.expanded)?;
        a.shifts = records.shifts;
        if !self.d.expanded && !records.carries.is_empty() {
            return Err("rounding slack exceeds one word".into());
        }
        for (query, row) in records.carries {
            Layer::carry(&mut a.carries, query % 16, query / 16, &row);
        }
        // Unwritten padded positions have zero slacks and select key zero.
        let words = Arc::get_mut(&mut a.words).ok_or("qa layer already shared")?;
        a.peak = vec![0; 16 * t];
        a.slack = vec![0; 32 * n];
        for i in 0..self.d.rows {
            for h in 0..16 {
                let query = i * 16 + h;
                a.peak[h * t + i] = records.winners[query] as usize;
                for c in 0..D {
                    let k = i * D + c;
                    let j = query * D + c;
                    Layer::put(&mut words[(OUT + h) * n..], &mut a.high[OUT + h], k, out[j])?;
                    let pair = records.slacks[j];
                    a.slack[h * n + k] = pair as u16;
                    a.slack[(16 + h) * n + k] = (pair >> 16) as u16;
                }
            }
        }
        for &v in &a.slack {
            hist[v as usize] += 1
        }
        for &x in &words[..U * n] {
            hist[(i64::from(x) + H) as usize] += 1
        }
        a.rem.reserve_exact(records.gaps.len());
        for (dst, gap) in words[U * n..].iter_mut().zip(records.gaps) {
            let u = (gap >> 16) as usize;
            *dst = (u as i64 - H) as i16;
            let lo = gap as u16;
            a.rem.push(lo);
            hist[lo as usize] += 1;
            if !self.m.is_empty() {
                self.m[u] += 1;
            }
        }
        self.filled += 1;
        Ok(out)
    }
}

pub(super) struct Context {
    late: bool,
    joined: bool,
    wide: bool,
    cut: bool,
    linear: bool,
    chunked: bool,
    #[cfg(test)]
    fault: &'static str,
    pub(super) norm: Option<NormRows>,
    pub(super) addresses: Option<Arc<Vec<i16>>>,
    d: Data,
    layers: Vec<Layer>,
    hist: Vec<Vec<u32>>,
    m: Vec<u32>,
    pub(super) side: Vec<u8>,
    com: Vec<u8>,
    private: Option<Secret>,
    judge: AkitaCommitmentScheme<Coef>,
    setup: Material,
    raw: E,
    output: Vec<E>,
}
impl Context {
    pub(super) fn carries(&self) -> impl Iterator<Item = (usize, usize, &[u8])> {
        self.layers
            .iter()
            .enumerate()
            .flat_map(|(i, l)| l.carries.iter().map(move |(&id, row)| (i, id, row.as_slice())))
    }
    pub(super) fn high_words(&self) -> impl Iterator<Item = &[u32]> {
        self.layers.iter().flat_map(|l| l.high.iter().map(Vec::as_slice))
    }
    pub(super) fn count_bits(&self, state: &[u32]) -> Arc<Vec<i16>> {
        count_words(
            self.hist
                .iter()
                .map(|v| (v.as_slice(), false))
                .chain((!self.late).then_some((self.m.as_slice(), true)))
                .chain([(state, false)]),
        )
    }
    pub(super) fn weighted(&self) -> bool {
        self.d.weighted
    }
    pub(super) fn tag(&self) -> &'static [u8] {
        match (Edge::selected(), self.pooling()) {
            (Edge::Direct, false) => return b"atlas/qwen3-q10/qa-winner/direct/v1",
            (Edge::Reduced, false) => return b"atlas/qwen3-q10/qa-winner/reduced/v1",
            (Edge::Direct, true) => return b"atlas/qwen3-q10/qa-winner/direct/16/v1",
            (Edge::Reduced, true) => return b"atlas/qwen3-q10/qa-winner/reduced/16/v1",
            _ => {}
        }
        if self.pooling() {
            b"atlas/qwen3-q10/qa-winner/shared-suffix/16/v1"
        } else if self.cut {
            b"atlas/qwen3-q10/qa-winner/cut-trees/v1"
        } else if self.chunked {
            b"atlas/qwen3-q10/qa-winner/chunked-residues/v1"
        } else if self.late && self.m.is_empty() {
            b"atlas/qwen3-q10/qa-winner/paired-slacks/v1"
        } else if self.linear {
            b"atlas/qwen3-q10/qa-winner/linear-planes/v1"
        } else if self.wide {
            b"atlas/qwen3-q10/qa-winner/wide-roots/v1"
        } else if self.joined {
            b"atlas/qwen3-q10/qa-winner/joined-roots/v1"
        } else if self.late {
            b"atlas/qwen3-q10/qa-winner/late-residues/v1"
        } else if self.d.format == Format::Reciprocals {
            b"atlas/qwen3-q10/qa-winner/reciprocals/v1"
        } else if self.d.format == Format::Packed {
            b"atlas/qwen3-q10/qa-winner/packed/v1"
        } else if self.d.slots {
            b"atlas/qwen3-q10/qa-winner/slots/v1"
        } else if self.d.counted {
            b"atlas/qwen3-q10/qa-winner/counts/v1"
        } else if self.d.selected {
            b"atlas/qwen3-q10/qa-winner/selected/v1"
        } else if self.d.norm {
            b"atlas/qwen3-q10/qa-winner/rows/v1"
        } else if self.d.grouped {
            b"atlas/qwen3-q10/qa-winner/interval/grouped/v1"
        } else if self.d.weighted {
            b"atlas/qwen3-q10/qa-winner/interval/weighted/v1"
        } else if self.d.bands {
            interval::DOMAIN
        } else {
            TAG
        }
    }
    pub(super) fn begin(
        model: &[u8],
        hints: &mut Vec<u8>,
        rows: usize,
        t: usize,
        dir: &Path,
        prove: bool,
        format: Format,
        capture: Option<Capture>,
        steps: &[Step],
        batch: Option<&Batch>,
    ) -> Result<Self> {
        let bands = format != Format::Raw;
        let start = Instant::now();
        let n = (4 * t * D).ilog2() as usize;
        let poly = BODY * (U + t / 16) / 4;
        let late = batch.is_some_and(|b| b.late);
        let (judge, setup, profile) = if let Some(b) = batch {
            let p = b
                .judge
                .schedules()
                .rows()
                .next()
                .ok_or("grouped attention")?
                .profiles();
            let profile = p.precommitteds[if b.all { 2 } else { 0 }];
            if !prove {
                omitted(dir, &format!("qa-{n}.akita"))?;
            }
            (b.judge.clone(), b.setup.clone(), profile)
        } else {
            let judge = plan(n)?;
            let setup = Material::new(&judge, prove, n, poly)?;
            let profile = judge
                .schedules()
                .rows()
                .next()
                .ok_or("qa plan")?
                .profiles()
                .final_group;
            (judge, setup, profile)
        };
        let traced = capture.is_some();
        let Capture {
            d,
            mut layers,
            mut hist,
            mut m,
            filled,
        } = match capture {
            None => Capture::new(model, rows, t, format)?,
            Some(c) if prove && c.d.grouped && c.d.format == format && c.d.t == t && c.d.rows == rows => c,
            _ => return Err("unexpected attention capture".into()),
        };
        if m.is_empty() && !late {
            return Err("missing quotient count table".into());
        }
        if traced && filled != BODY {
            return Err("incomplete attention capture".into());
        }
        let blocks = hist.len();
        let mut norm = None;
        let mut side = if prove {
            vec![]
        } else {
            bounded(&dir.join("qa"), 1 << 26)?
        };
        let (com, private) = if prove {
            let mut src = &hints[2 * rows * K..];
            if !traced {
                for (l, a) in layers.iter_mut().enumerate() {
                    a.generate(&d, &mut src, &mut m, &mut hist[l * blocks / BODY])?;
                }
            }
            // Optional full-packet control for a normally empty block.
            // The verifier needs no flag or special path for this test.
            if let Some(mode) = std::env::var_os("AKITA_SLACK_EXAMPLE") {
                if !d.expanded || layers[0].carries.contains_key(&0) {
                    return Err("slack control needs an empty first tile".into());
                }
                let mut row = [0; 2 * D];
                row[0] = match mode.to_str() {
                    Some("zero") => 0,
                    Some("wrong") => 1,
                    _ => return Err("unknown slack control".into()),
                };
                Layer::carry(&mut layers[0].carries, 0, 0, &row);
            }
            shift_example(&mut layers, &d, &mut m)?;
            if d.norm {
                if steps.len() != if format == Format::Reciprocals { STAGES } else { 0 } {
                    return Err("residual certificate count".into());
                }
                norm = Some(NormRows::make(
                    t,
                    |j, i| layers[j / 24].energy[(j % 24) * t + i],
                    steps,
                    &mut hist[0],
                )?);
            } else if bands {
                interval::fill(&mut layers, &mut hist, t)?;
            }
            let rest = src.to_vec();
            hints.truncate(2 * rows * K);
            hints.extend(rest);
            if d.counted {
                if !late {
                    side.extend(occupied_bitmap(&m));
                }
            } else {
                for &count in hist.iter().flatten().chain(&m) {
                    side.extend_from_slice(&count.to_le_bytes())
                }
            }
            for a in &layers {
                a.write(&mut side, &d)
            }
            write_shifts(&layers, &d, &mut side)?;
            columns::footprint("qa_prepare", 0);
            let prepared = start.elapsed().as_nanos();
            let backend = host_for(batch, &setup)?;
            let polys = layers.iter().flat_map(|a| shared::chunks(&a.words, n)).collect();
            columns::footprint("qa_inputs", 0);
            let group = backend.commit(
                judge.schedules(),
                &backend.import_source(polys)?,
                GroupContext::explicit(&profile),
            )?;
            columns::footprint("qa_commit", 0);
            let bytes = coeff(&group.committed_group);
            side.extend_from_slice(&bytes);
            if side.len() > 1 << 26 {
                return Err("qa side file limit".into());
            }
            eprintln!(
                "qa prepare {} commit {} side {} reduced {}",
                prepared,
                start.elapsed().as_nanos() - prepared,
                side.len(),
                hints.len()
            );
            (
                bytes,
                Some(Secret {
                    backend,
                    group,
                    high: None,
                }),
            )
        } else {
            let mut src = &side[..];
            if d.counted {
                if !late {
                    let (bitmap, rest) = src.split_at_checked(B / 8).ok_or("missing quotient support")?;
                    src = rest;
                    for (i, x) in m.iter_mut().enumerate() {
                        *x = u32::from((bitmap[i / 8] >> (i % 8)) & 1);
                    }
                }
            } else {
                for x in hist.iter_mut().flatten().chain(&mut m) {
                    *x = u32::from_le_bytes(pop(&mut src)?)
                }
            }
            for a in &mut layers {
                a.read(&mut src, &d)?;
            }
            if d.expanded && late {
                let expected = 8 * profile.outer_compression_plan()?.terminal_coefficients();
                let len = src.len().checked_sub(expected).ok_or("short QA commitment")?;
                let (shifts, rest) = src.split_at(len);
                read_shifts(&mut layers, t, rows, &d.exp, shifts)?;
                src = rest;
            }
            parse(profile, src)?;
            (src.to_vec(), None)
        };
        let extra = if bands && !d.norm {
            2 * interval::span(blocks, t)
        } else {
            0
        };
        let count = |v: &[u32]| v.iter().map(|&x| x as usize).sum::<usize>();
        if (prove || !d.counted)
            && ((!m.is_empty() && count(&m) != BODY * 8 * t * t)
                || hist.iter().enumerate().any(|(j, v)| {
                    count(v)
                        != (BODY / blocks) * (200 * t * D + 8 * t * t)
                            + extra
                            + if d.norm && j == 0 { 12 * K * t } else { 0 }
                }))
        {
            return Err("bad qa multiplicities".into());
        }
        let addresses = if prove && d.selected {
            Some(reads::address_bits(t, &layers)?)
        } else {
            None
        };
        Ok(Self {
            d,
            layers,
            hist,
            m,
            norm,
            late,
            joined: late
                && matches!(
                    std::env::var("AKITA_QA").as_deref(),
                    Ok("joined"
                        | "split"
                        | "wide"
                        | "wideall"
                        | "linear"
                        | "linearall"
                        | "cut"
                        | "cutall"
                        | "window"
                        | "windowall"
                        | "compact"
                        | "stage"
                        | "scores"
                        | "compactall"
                        | "stageall"
                        | "scoresall"
                        | "paired"
                        | "chunked")
                ),
            chunked: late && t == 1024 && std::env::var("AKITA_QA").as_deref() == Ok("chunked"),
            linear: late && expanded(),
            cut: late
                && t == 1024
                && matches!(
                    std::env::var("AKITA_QA").as_deref(),
                    Ok("cut"
                        | "cutall"
                        | "window"
                        | "windowall"
                        | "compact"
                        | "stage"
                        | "scores"
                        | "compactall"
                        | "stageall"
                        | "scoresall")
                ),
            wide: late
                && matches!(
                    std::env::var("AKITA_QA").as_deref(),
                    Ok("wide"
                        | "wideall"
                        | "linear"
                        | "linearall"
                        | "cut"
                        | "cutall"
                        | "window"
                        | "windowall"
                        | "compact"
                        | "stage"
                        | "scores"
                        | "compactall"
                        | "stageall"
                        | "scoresall"
                        | "paired"
                        | "chunked")
                ),
            #[cfg(test)]
            fault: "",
            addresses,
            side,
            com,
            private,
            judge,
            setup,
            raw: E::zero(),
            output: vec![],
        })
    }
    pub(super) fn initial(
        &mut self,
        ch: &mut impl ProofChannel,
        c: &[E],
        time: &[E],
        tags: &[E],
    ) -> Result<E> {
        let t = self.d.t;
        let mut a = [E::zero()];
        if self.private.is_some() {
            a[0] = self
                .layers
                .par_iter()
                .enumerate()
                .map(|(l, s)| {
                    let mut sum = E::zero();
                    for h in 0..32 {
                        let w = &c[h % 8 * D..][..D];
                        let v = read(&s.full(t, plane(h)), time, w);
                        sum += tags[l * 12 + h / 8] * v;
                    }
                    sum
                })
                .reduce(E::zero, |x, y| x + y);
        }
        exchange_extension_group::<F, E, _>(ch, site(80, 2), &mut a)?;
        self.raw = a[0];
        Ok(a[0])
    }
    pub(super) fn projected(
        &mut self,
        l: usize,
        time: &[E],
        retained: &mut hold::Retained,
    ) -> Result<Vec<E>> {
        if self.private.is_none() {
            return Ok(vec![E::zero(); 2 * K]);
        }
        let a = &self.layers[l];
        let r = retained.project(time, self.d.rows, 2 * K, || {
            let heads: Vec<_> = (OUT..U).map(|h| a.full(self.d.t, h)).collect();
            let mut v = Vec::with_capacity(self.d.rows * 2 * K);
            for i in 0..self.d.rows {
                for h in &heads {
                    v.extend(h[i * D..][..D].iter().copied().map(i64::from));
                }
            }
            Ok(v)
        })?;
        self.output.extend_from_slice(&r);
        Ok(r)
    }
    pub(super) fn lift(
        &mut self,
        ch: &mut impl ProofChannel,
        c: &[E],
        tags: &[E],
        xp: &mut [E],
    ) -> Result<()> {
        let mut x = if self.private.is_some() {
            self.output.chunks_exact(K).map(|v| dot(c, v)).collect::<Vec<_>>()
        } else {
            vec![E::zero(); 2 * BODY]
        };
        if x.len() != 2 * BODY {
            return Err("missing attention read".into());
        }
        exchange_extension_group::<F, E, _>(ch, site(80, 3), &mut x)?;
        if self.private.is_none() {
            for l in 0..BODY {
                for h in 0..2 {
                    xp[TILES * l + 4 + h] += tags[12 * l + 4] * x[2 * l + h]
                }
            }
        }
        self.output = x;
        Ok(())
    }
}

fn read(data: &[i32], time: &[E], col: &[E]) -> E {
    data.chunks_exact(col.len())
        .zip(time)
        .fold(E::zero(), |s, (x, &a)| {
            s + a * x
                .iter()
                .zip(col)
                .fold(E::zero(), |y, (&v, &b)| y + el(i64::from(v)) * b)
        })
}
impl Context {
    // Planes 192..200 contain only the last eight output words.
    // Concatenate within a histogram and distribute the terminal read
    // over its layers. A full tree holds at most 128 planes.
    fn tails(
        &self,
        ch: &mut impl ProofChannel,
        roots: &[E],
        acc: &mut [E],
        books: &mut [Book],
        tables: &mut [Weighted],
    ) -> Result<()> {
        let t = self.d.t;
        let block = BODY / roots.len();
        let n = 8 * t * D;
        let bits = n.ilog2() as usize;
        for (h, &z) in roots.iter().enumerate() {
            let mut j = h * block;
            let end = j + block;
            while j < end {
                let extra = (end - j).min(16).ilog2() as usize;
                let count = 1usize << extra;
                let words = self.private.is_some().then(|| {
                    let mut buf = vec![0u16; count * n];
                    buf.par_chunks_exact_mut(n).enumerate().for_each(|(i, dst)| {
                        let raw = &self.layers[j + i].words[(U - 8) * t * D..][..n];
                        for (o, &v) in dst.iter_mut().zip(raw) {
                            *o = (i64::from(v) + H) as u16;
                        }
                    });
                    buf
                });
                let st = 11000 + 32 * j as u32;
                let (x, claim, root, _) = product_tree(ch, st, bits + extra, z, words.as_deref(), true)?;
                acc[h] *= root;
                let mix: E = ext_challenge(ch, site(st + 30, 0))?;
                books[j].goal += mix * (z - claim);
                for (i, b) in sc::equality(&x[bits..]).into_iter().enumerate() {
                    let k = j + i;
                    books[k].range(
                        &self.d,
                        &self.layers[k],
                        192,
                        &x[..bits],
                        E::zero(),
                        mix * b,
                        &mut tables[k],
                    );
                }
                j += count;
            }
        }
        Ok(())
    }
    fn check(
        &self,
        ch: &mut impl ShiftChannel,
        anchor: &[u8],
        s: &State,
    ) -> Result<(Vec<E>, Vec<E>, Option<RowCheck>, Option<Late>)> {
        public_bytes(ch, site(0, 0), anchor)?;
        let timer = Instant::now();
        let t = self.d.t;
        let prover = self.private.is_some();
        let blocks = self.hist.len();
        let (roots, extra) = if let Some(w) = ShiftWork::read()? {
            let slots = s.slots.as_ref().ok_or("missing bound slots")?;
            if !self.d.norm || !self.late || self.chunked || !s.reciprocals || slots.height() != t {
                return Err("guarded comparison layout".into());
            }
            w.early(ch, t, blocks, slots.extent() * slots.lanes())?
        } else {
            (ext_challenges::<E, _>(ch, site(0, 1), blocks)?, None)
        };
        let mut acc = vec![E::one(); blocks];
        let mut books = vec![];
        let mut tables = vec![];
        let chunk_count = if self.chunked { CHUNKS_QA } else { 1 };
        let mut weighted = vec![E::zero(); if prover { B * chunk_count } else { 0 }];
        let mut gap_ns = 0;
        let packed = self.d.format >= Format::Packed;
        if packed {
            let style = std::env::var("AKITA_QA_READER");
            let reader = match style.as_deref() {
                _ if prover => None,
                Ok("heads") if self.d.selected => Some(false),
                Ok("terminal") => Some(false),
                Ok("compare") => Some(true),
                Ok("fold") | Err(std::env::VarError::NotPresent) => None,
                _ => return Err("unknown QA reader".into()),
            };
            books.resize_with(BODY, || match reader {
                Some(check) => Book::terminal(t, check),
                None => Book::new(t),
            });
            if !prover && style.as_deref() == Ok("heads") {
                tables.resize_with(BODY, Weighted::shared);
            } else {
                tables.resize_with(BODY, || Weighted::new(t));
            }
            gap_ns = self.packed_ranges(ch, &roots, &mut acc, &mut books, &mut tables)?;
            for (j, l) in self.layers.iter().enumerate() {
                if prover {
                    let chunk = if self.chunked { j / 4 } else { 0 };
                    tables[j].bins(l, &mut weighted[chunk * B..][..B]);
                }
                tables[j].layout(t, &books[j])?;
                tables[j].restore(l, &mut books[j], el(self.d.exp[0]));
            }
        } else {
            for (j, l) in self.layers.iter().enumerate() {
                let group = j * blocks / BODY;
                let z = roots[group];
                let mut book = Book::new(t);
                let mut w = Weighted::new(t);
                let st = 100 + 200 * j as u32;
                let mut gap = None;
                for (k, (offset, count)) in SHAPES.into_iter().enumerate() {
                    if self.d.grouped && offset == 192 {
                        continue;
                    }
                    let start = st + k as u32 * 32;
                    let pair = self.d.grouped && offset == 128 && count * t * D == 8 * t * t;
                    let leaves = prover.then(|| {
                        let words = l.leaves(&self.d, offset, count);
                        if pair {
                            words
                                .par_iter()
                                .zip(&l.rem)
                                .map(|(&a, &b)| [a, b])
                                .collect::<Vec<_>>()
                                .into_flattened()
                        } else {
                            words
                        }
                    });
                    let (x, claim, root, children) = product_tree(
                        ch,
                        start,
                        (count * t * D).ilog2() as usize + usize::from(pair),
                        z,
                        leaves.as_deref(),
                        self.d.weighted,
                    )?;
                    acc[group] *= root;
                    let mix = ext_challenge(ch, site(start + 30, 0))?;
                    if pair {
                        // Each last child has its own read at the remaining
                        // point. Their product alone would not bind them.
                        book.range(&self.d, l, offset, &x[1..], z - children[0], mix, &mut w);
                        gap = Some((x[1..].to_vec(), z - children[1]));
                    } else {
                        book.range(&self.d, l, offset, &x, z - claim, mix, &mut w);
                    }
                }
                let (x, target) = if let Some(end) = gap {
                    end
                } else {
                    let rem = prover.then_some(l.rem.as_slice());
                    let (x, claim, root, _) =
                        product_tree(ch, st + 96, (8 * t * t).ilog2() as usize, z, rem, self.d.weighted)?;
                    acc[group] *= root;
                    (x, z - claim)
                };
                let clock = Instant::now();
                Rect::new(t, &x).gap(ch, st + 128, l, &mut book, &x, Some(target), self.d.selected)?;
                gap_ns += clock.elapsed().as_nanos();
                if prover {
                    w.bins(l, &mut weighted)
                }
                w.restore(l, &mut book, el(self.d.exp[0]));
                books.push(book);
                tables.push(w);
            }
            if self.d.grouped {
                self.tails(ch, &roots, &mut acc, &mut books, &mut tables)?;
            }
        }
        let mut pending = if self.d.norm {
            // F0852. Split the low-distance claim before mixing its
            // energy part into the previously bound Q/K reduction.
            let mut row = RowCheck::ranges(ch, t, roots[0], self.norm.as_ref(), &mut acc[0])?;
            row.high.early_shifts = extra;
            let factor = el(32) * (row.low.weights[0] - row.low.weights[1]);
            let mut energy = [E::zero()];
            if prover {
                for j in 0..24 * BODY {
                    let a = &self.layers[j / 24].energy[(j % 24) * t..][..t];
                    energy[0] += row.low.col[j]
                        * a.iter()
                            .zip(&row.low.time)
                            .fold(E::zero(), |v, (&x, &u)| v + u * el(x));
                }
                energy[0] *= factor;
            }
            exchange_extension_group::<F, E, _>(ch, site(8380, 0), &mut energy)?;
            row.low.target -= energy[0];
            let split: E = ext_challenge(ch, site(8380, 1))?;
            books[0].goal += split * energy[0];
            for j in 0..24 * BODY {
                let w = split * factor * row.low.col[j];
                for &u in &row.low.time {
                    books[j / 24].energy(j % 24, w * u, E::zero());
                }
            }
            Some(row)
        } else {
            if self.d.bands {
                interval::distances(self, ch, &roots, &mut acc, &mut books)?;
            }
            None
        };
        let total =
            |i: usize| (BODY / blocks) * (200 * t * D + 8 * t * t) + if i == 0 { 12 * K * t } else { 0 };
        if self.joined && blocks == 4 {
            let totals = (0..blocks).map(total).collect::<Vec<_>>();
            pending.as_mut().ok_or("joined range needs state")?.counts =
                CountRead::together(ch, &self.hist, &totals, &roots, &acc, prover)?;
        } else {
            for i in 0..blocks {
                if self.d.counted {
                    let n = total(i);
                    let check = CountRead::reduce(
                        ch,
                        9700 + 32 * i as u32,
                        &self.hist[i],
                        false,
                        n,
                        roots[i],
                        acc[i],
                        prover,
                    )?;
                    pending
                        .as_mut()
                        .ok_or("counted range needs state")?
                        .counts
                        .push(check);
                } else if acc[i] != eval_hist(&self.hist[i], roots[i]) {
                    return Err("qa scalar range product".into());
                }
            }
        }
        columns::footprint("qa_ranges", 0);
        let ranges = timer.elapsed().as_nanos();
        let mut deferred = None;
        // The support, the range points and the original application
        // claim are fixed. Only now draw the extra nonnegative-sum test.
        let beta = if self.layers.iter().any(|l| !l.shifts.is_empty()) {
            if !self.linear || !packed {
                return Err("gap shifts with unsupported lookup".into());
            }
            let beta: E = ext_challenge(ch, site(12601, 0))?;
            if prover {
                for (j, l) in self.layers.iter().enumerate() {
                    let base = if self.chunked { j / 4 * B } else { 0 };
                    for &(k, _) in &l.shifts {
                        let u = (i64::from(l.words[U * t * D + k]) + H) as usize;
                        weighted[base + u] += beta;
                    }
                }
            }
            beta
        } else {
            E::zero()
        };
        let (z, mut want, bins, mut late) = if self.late {
            #[cfg(test)]
            if self.fault == "residue" {
                weighted[0] += E::one();
                weighted[1] -= E::one();
            }
            let bound = self.bind_bins(ch, &weighted)?;
            let (z, shift) = (bound.z, bound.mu);
            books[0].goal -= bound.value;
            // The correction for maxima and E were fixed earlier.
            // F1054 shifts only the padded suffix of every head.
            let first = if self.m.is_empty() { self.d.rows } else { 0 };
            for table in &mut tables {
                table.add_shift(shift, first);
            }
            if self.chunked {
                deferred = Some(bound);
                (z, Frac(E::zero(), E::one()), 0, None)
            } else {
                let (w, root) = self.table_side(ch, &weighted, bound, &[])?;
                let bins = if prover {
                    self.m.iter().filter(|&&v| v > 0).count()
                } else {
                    0
                };
                (z, root, bins, Some(w))
            }
        } else {
            let occupied: Vec<usize> = (0..B).filter(|&i| self.m[i] != 0).collect();
            let mut send: Vec<_> = occupied
                .iter()
                .map(|&u| if prover { weighted[u] } else { E::zero() })
                .collect();
            exchange_extension_group::<F, E, _>(ch, site(6000, 0), &mut send)?;
            let z: E = ext_challenge(ch, site(6000, 1))?;
            let mut want = E::zero();
            for (&u, &c) in occupied.iter().zip(&send) {
                books[0].goal -= el(self.d.exp[u >> 4]) * c;
                want += c * (z - el(u as i64)).inverse().ok_or("qa lookup pole")?;
            }
            (z, Frac(want, E::one()), send.len(), None)
        };
        let mut product = Frac(E::zero(), E::one());
        let mut roots = Vec::new();
        let stride = if packed {
            4
        } else if self.d.grouped {
            2
        } else {
            1
        };
        let bits = (8 * t * t).ilog2() as usize;
        let boundary = if self.cut {
            Some(self.fraction_cut(ch, z, beta, &tables, bits + 2)?)
        } else {
            None
        };
        let mut shared = if self.pooling() {
            Some(
                self.fraction_tails(ch, boundary.as_ref().ok_or("missing fraction cut")?, z, beta, &tables)?
                    .into_iter(),
            )
        } else {
            None
        };
        for j in (0..BODY).step_by(stride) {
            let st = 6100 + 64 * j as u32;
            if self.d.grouped {
                let (x, _, root, children) = if let Some(ends) = &mut shared {
                    let (x, value, pair) = ends.next().ok_or("missing fraction result")?;
                    (x, value, boundary.as_ref().unwrap().roots[j / 4], pair)
                } else {
                    let layers = &self.layers[j..j + stride];
                    let w = &tables[j..j + stride];
                    let (pair, quad, marked);
                    let source: &dyn FractionPairs = if packed {
                        quad = reads::KeyQuad::new(t, z, layers, w);
                        if layers.iter().any(|l| !l.shifts.is_empty()) {
                            marked = Marked {
                                inner: &quad,
                                layers,
                                size: 8 * t * t,
                                beta,
                            };
                            &marked
                        } else {
                            &quad
                        }
                    } else {
                        pair = reads::KeyPair::new(t, z, layers, w);
                        &pair
                    };
                    if let Some(cut) = &boundary {
                        fraction_lower(ch, cut, j / 4, st, prover.then_some(source))?
                    } else {
                        fraction_tree(
                            ch,
                            None,
                            prover.then_some(source),
                            st,
                            bits + 1 + usize::from(packed),
                            false,
                            true,
                        )?
                    }
                };
                if self.chunked {
                    roots.push(root);
                } else {
                    product = product.merge(root);
                }
                let coins = ext_challenges::<E, _>(ch, site(st + 32, 0), 4)?;
                let blends = sc::equality(&x[bits + 1..]);
                for i in 0..stride {
                    let k = j + i;
                    let lane = i % 2;
                    if !self.layers[k].shifts.is_empty() {
                        books[k].goal -= coins[2 * lane]
                            * blends[i / 2]
                            * beta
                            * sparse_read(&self.layers[k], &x[1..bits + 1], false);
                    }
                    tables[k].authenticate(
                        &self.layers[k],
                        &mut books[k],
                        &x[1..bits + 1],
                        children[lane],
                        z,
                        [0, 1].map(|u| coins[2 * lane + u] * blends[i / 2]),
                    );
                }
            } else {
                let v = prover.then(|| tables[j].leaves(&self.layers[j], z));
                let (x, leaf, root, _) = fraction_tree(ch, v, None, st, bits, false, self.d.weighted)?;
                product = product.merge(root);
                let coins = ext_challenges::<E, _>(ch, site(st + 32, 0), 2)?;
                tables[j].authenticate(&self.layers[j], &mut books[j], &x, leaf, z, [coins[0], coins[1]]);
            }
        }
        if let Some(bound) = deferred {
            // F1068. No coefficient is available until all seven root
            // pairs are fixed. The eighth input group is empty.
            let gamma = sc::equality(&ext_challenges::<E, _>(ch, site(12523, 0), CHUNK_BITS)?);
            for (f, &g) in roots.into_iter().zip(&gamma) {
                product = product.merge(Frac(g * f.0, f.1));
            }
            let (w, root) = self.table_side(ch, &weighted, bound, &gamma)?;
            late = Some(w);
            want = root;
        }
        if !self.late {
            if self.d.counted {
                let check =
                    CountRead::reduce(ch, 9900, &self.m, true, BODY * 8 * t * t, z, product.1, prover)?;
                pending
                    .as_mut()
                    .ok_or("counted fractions need state")?
                    .counts
                    .push(check);
            } else if product.1 != eval_hist(&self.m, z) {
                return Err("qa weighted lookup".into());
            }
        }
        if product.1 == E::zero() || want.1 == E::zero() || product.0 * want.1 != product.1 * want.0 {
            return Err("qa weighted lookup".into());
        }
        columns::footprint("qa_fractions", 0);
        let lookup = timer.elapsed().as_nanos();
        if self.d.selected {
            let start = Instant::now();
            let address = reads::select(ch, self, &mut books, &tables)?;
            pending.as_mut().ok_or("selected index needs state")?.address = Some(address);
            eprintln!("qa selection {}", start.elapsed().as_nanos());
        }
        let k = ext_challenge(ch, site(8100, 0))?;
        books[0].goal += k * self.raw;
        for (j, (b, l)) in books.iter_mut().zip(&self.layers).enumerate() {
            let coins = ext_challenges::<E, _>(
                ch,
                site(8100, j + 1),
                if self.d.bands { 2 } else { 26 + t.ilog2() as usize },
            )?;
            b.model(l, j, s, self, k, &coins);
        }
        columns::footprint("qa_forms", 0);
        let (point, values) = reads::finish(ch, self, books, pending.as_mut(), s.slots.as_ref())?;
        eprintln!(
            "qa ranges {} gap {} fractions {} reads {} bins {}",
            ranges - gap_ns,
            gap_ns,
            lookup - ranges,
            timer.elapsed().as_nanos() - lookup,
            bins
        );
        Ok((point, values, pending, late))
    }
    pub(super) fn prove(
        mut self,
        dir: &Path,
        anchor: &[u8],
        s: &State,
        prefix: &mut Openings<Produced>,
    ) -> Result<(usize, [u8; 32], Option<RowCheck>)> {
        let mut ch = new_prover_channel(self.tag());
        let (u, values, pending, late) = self.check(&mut ch, anchor, s)?;
        columns::footprint("qa_reads", 0);
        self.layers.clear();
        let timer = Instant::now();
        let private = self.private.take().ok_or("missing qa witness")?;
        let red = ch.narg_string().to_vec();
        let proof = if s.batch.is_some() {
            prefix.push((private.group, (u, values)));
            if let Some(w) = late {
                prefix.push((w.source.ok_or("missing late source")?, w.read));
            }
            vec![]
        } else {
            open_group(
                &self.judge,
                &self.setup,
                private,
                None,
                u,
                values,
                &digest(&[self.tag(), anchor, &red]),
                vec![],
            )?
        };
        columns::footprint("qa_open", 0);
        fs::write(dir.join("qa"), &self.side)?;
        fs::write(dir.join("qa-products"), &red)?;
        if s.batch.is_none() {
            fs::write(dir.join("qa-opening"), &proof)?;
        }
        eprintln!(
            "qa opening {} wire {} {} {}",
            timer.elapsed().as_nanos(),
            self.side.len(),
            red.len(),
            proof.len()
        );
        Ok((
            self.side.len() + red.len() + proof.len(),
            digest(&[self.tag(), anchor, &red]),
            pending,
        ))
    }
    pub(super) fn verify(
        &self,
        dir: &Path,
        anchor: &[u8],
        s: &State,
        prefix: &mut Openings<Vec<u8>>,
    ) -> Result<([u8; 32], Option<RowCheck>)> {
        let red = bounded(&dir.join("qa-products"), 1 << 24)?;
        let mut ch = new_verifier_channel(self.tag(), &red);
        let (u, values, pending, late) = self.check(&mut ch, anchor, s)?;
        ch.check_eof()?;
        if s.batch.is_some() {
            omitted(dir, "qa-opening")?;
            prefix.push((self.com.clone(), (u, values)));
            if let Some(w) = late {
                prefix.push((w.com, w.read));
            }
        } else {
            let proof = bounded(&dir.join("qa-opening"), 1 << 22)?;
            verify_group(
                &self.judge,
                &self.setup,
                &self.com,
                None,
                u,
                values,
                &digest(&[self.tag(), anchor, &red]),
                &proof,
                vec![],
            )?;
            eprintln!("verified 448 attention heads at one Akita point");
        }
        Ok((digest(&[self.tag(), anchor, &red]), pending))
    }
}

// Exercise the equations with newly generated messages. Unlike changing a
// finished packet, these failures cannot rely on an old opening or challenge.
#[cfg(test)]
#[test]
#[ignore = "run alone in the p54 residual example with qa-15.akita"]
fn inconsistent_reads() -> Result<()> {
    columns::pick(false, "")?;
    let model = fs::read("model")?;
    let mut hints = fs::read("hints")?;
    let dir = Path::new(".");
    let mut s = State::begin(
        Mode::Six,
        &model,
        &fs::read("request")?,
        &mut hints,
        dir,
        false,
        None,
        None,
    )?
    .ok_or("need AKITA_STATE=1")?;
    assert!(s.rows == 54 && s.table.is_none());
    let format = if std::env::var_os("AKITA_TEST_GROUPED").is_some() {
        Format::Grouped
    } else if std::env::var_os("AKITA_TEST_WEIGHTED").is_some() {
        Format::Weighted
    } else {
        Format::Interval
    };
    let mut q = Context::begin(&model, &mut hints, s.rows, 64, dir, true, format, None, &[], None)?;
    let mut ch = new_prover_channel(b"p54/test/qa-reads");
    public_bytes(&mut ch, site(0, 0), &q.side)?;
    let v = ext_challenges::<E, _>(&mut ch, site(0, 1), N_OPS + 26)?;
    s.time = sc::equality(&v[..6]);
    s.time[s.rows..].fill(E::zero());
    s.column = sc::equality(&v[6..16]);
    s.channel = sc::equality(&v[16..26]);
    s.weights = v[26..].to_vec();
    q.initial(&mut ch, &s.channel, &s.time, &s.weights)?;
    let mut retained = hold::Retained::default();
    for j in 0..BODY {
        q.projected(j, &s.time, &mut retained)?;
    }
    q.lift(&mut ch, &s.column, &s.weights, &mut [])?;
    let check = |ctx: &Context, role: &[u8]| {
        let anchor = digest(&[role, &ctx.side]);
        ctx.check(&mut new_prover_channel(ctx.tag()), &anchor, &s)
    };
    check(&q, b"control")?;
    let reject = |ctx: &Context, name: &str, expected: &str| {
        let error = check(ctx, name.as_bytes())
            .err()
            .expect("accepted inconsistent reduction")
            .to_string();
        eprintln!("{name} rejected by {error}");
        assert_eq!(error, expected);
    };
    q.raw += E::one();
    reject(&q, "projection", "qa terminal equation");
    q.raw -= E::one();
    for (j, name) in [(0, "first output"), (BODY * 2 - 1, "last output")] {
        q.output[j] += E::one();
        reject(&q, name, "qa terminal equation");
        q.output[j] -= E::one();
    }
    q.layers[0].peak[1] ^= 1;
    reject(&q, "other causal key", "qa centered gap");
    q.layers[0].peak[1] ^= 1;
    let pos = q.layers[0]
        .slack
        .iter()
        .position(|&v| v != q.layers[0].slack[0])
        .unwrap();
    q.layers[0].slack.swap(0, pos);
    reject(&q, "permuted slacks", "qa terminal equation");
    q.layers[0].slack.swap(0, pos);
    q.m[0] -= 1;
    q.m[1] += 1;
    reject(&q, "quotient count", "qa weighted lookup");
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "run alone with p54 raw hints and the matching rows, selected, counts, slots, packed or reciprocals catalog"]
fn row_coupling() -> Result<()> {
    columns::pick(false, "")?;
    let batch = if std::env::var("AKITA_QA").as_deref() == Ok("late") {
        let cat =
            TrustedScheduleCatalog::<Signed<3>>::from_artifact_bytes(&fs::read("joint.akita")?, CHUNKS)?;
        let row = cat.rows().next().ok_or("missing test schedule")?;
        Batch::load(true, row.profiles())?
    } else {
        None
    };
    let mut hints = fs::read("hints")?;
    let mut s = State::begin(
        Mode::Six,
        &fs::read("model")?,
        &fs::read("request")?,
        &mut hints,
        Path::new("."),
        true,
        None,
        batch.as_ref(),
    )?
    .ok_or("need states")?;
    assert!(s.norm_rows && s.linked() && s.rows == 54);
    let mut ch = new_prover_channel(b"test/rows/joint");
    let a = ext_challenges::<E, _>(&mut ch, site(3, 0), 36 + N_OPS)?;
    let live = ext_challenges::<E, _>(&mut ch, site(3, 1), s.rows)?;
    s.input_claim(&mut ch, &sc::equality(&a[..10]), &live)?;
    s.initial(
        &mut ch,
        &sc::equality(&a[10..20]),
        &sc::equality(&a[20..26]),
        &a[36..],
    )?;
    let mut retained = hold::Retained::default();
    for j in 0..STAGES {
        s.projected(j, &mut retained)?;
    }
    for j in 0..BODY {
        s.attention(j, &mut retained)?;
    }
    s.lift(&mut ch, &a[26..36], &mut [])?;
    let mut q = s.table.take().unwrap();
    // Fresh products, reductions and challenges for each check. Fail
    // at the arithmetic relation before either PCS verifier can run.
    let check = |s: &State, q: &Context, name: &str| -> Result<()> {
        let anchor = digest(&[name.as_bytes(), &s.side, &q.side]);
        let mut a = new_prover_channel(q.tag());
        let (_, _, rows, _) = q.check(&mut a, &anchor, s)?;
        let bound = digest(&[q.tag(), &anchor, a.narg_string()]);
        s.check(&mut new_prover_channel(s.tag()), &bound, rows)?;
        Ok(())
    };
    check(&s, &q, "control")?;
    if s.late {
        // The first two bins have identical e. Recommit the incorrect
        // table, generate a fresh proof and retain the correct key side.
        q.fault = "residue";
        let wrong = check(&s, &q, "same exponential").unwrap_err().to_string();
        assert_eq!(wrong, "qa weighted lookup");
        eprintln!("wrong weights with same exponential rejected by {wrong}");
        q.fault = "";
        let first = q.m.iter().position(|&v| v > 0).unwrap();
        q.m[first] -= 1;
        q.m[(first + 1) % B] += 1;
        let wrong = check(&s, &q, "same total").unwrap_err().to_string();
        assert_eq!(wrong, "qa weighted lookup");
        eprintln!("wrong counts with same total rejected by {wrong}");
        return Ok(());
    }
    if s.reciprocals {
        // The correction histogram and all earlier range products are
        // identical after this change to the auxiliary scale alone.
        let table = s.slots.as_mut().unwrap();
        let pos = table.active * table.height();
        let w = Arc::make_mut(table.words.as_mut().unwrap());
        w[pos] = if w[pos] > 0 { w[pos] - 1 } else { w[pos] + 1 };
        let why = check(&s, &q, "wrong radix digit").unwrap_err().to_string();
        assert_eq!(why, "high terminal equation");
        eprintln!("wrong radix digit rejected by {why}");
        let w = Arc::make_mut(s.slots.as_mut().unwrap().words.as_mut().unwrap());
        w[pos] = scale_digits(s.layers[0].q[0])?[0];

        // Reorder complete certificate columns. Every lookup keeps its
        // multiplicity. The labels are now attached to the wrong state.
        let norm = q.norm.as_mut().unwrap();
        let n = K * 64;
        let w = Arc::make_mut(&mut norm.words);
        assert!((0..ROW_WORDS).any(|j| w[j * n + NORM_START] != w[j * n + NORM_START + 1]));
        for p in w.chunks_exact_mut(n) {
            p.swap(NORM_START, NORM_START + 1);
        }
        for p in norm.low.chunks_exact_mut(n) {
            p.swap(NORM_START, NORM_START + 1);
        }
        let why = check(&s, &q, "wrong residual certificate")
            .unwrap_err()
            .to_string();
        assert_eq!(why, "high terminal equation");
        eprintln!("wrong residual certificate rejected by {why}");
        return Ok(());
    }
    if s.packed {
        // Preserve the histogram and all its tree products. Only the
        // mixed read attached to the committed inputs can notice.
        // With norm rows its discrepancy enters the state via row.target.
        let a = &mut q.layers[0].rem;
        let j = a.iter().position(|&v| v != a[0]).unwrap();
        a.swap(0, j);
        let why = check(&s, &q, "reordered gap").unwrap_err().to_string();
        assert_eq!(why, "residual terminal equation");
        eprintln!("reordered gap rejected by {why}");
        q.layers[0].rem.swap(0, j);
        // Move two entire gap calls within the same histogram.
        let (a, b) = q.layers.split_at_mut(1);
        assert_ne!(a[0].rem, b[0].rem);
        std::mem::swap(&mut a[0].rem, &mut b[0].rem);
        let why = check(&s, &q, "wrong layer").unwrap_err().to_string();
        assert_eq!(why, "residual terminal equation");
        eprintln!("wrong gap layer rejected by {why}");
        return Ok(());
    }
    if let Some(table) = &s.slots {
        let state = table.planes[..BASE_QA]
            .iter()
            .position(|v| !v.is_empty())
            .unwrap();
        let qa = BASE_QA
            + table.planes[BASE_QA..]
                .iter()
                .position(|v| !v.is_empty())
                .unwrap();
        // Rebuild both reductions after changing the packed witness.
        // Swap a pair inside one slot so that its absolute histogram
        // and the public directory both stay fixed.
        for (j, case) in [(qa, "wrong attention highs"), (state, "wrong residual highs")] {
            let table = s.slots.as_mut().unwrap();
            let t = table.height();
            let i = table.planes[j][0].1 * t;
            let w = Arc::make_mut(table.words.as_mut().unwrap());
            let z = (i + 1..i + t).find(|&p| w[p] != w[i]).unwrap();
            w.swap(i, z);
            let anchor = digest(&[case.as_bytes(), &s.side, &q.side]);
            let mut a = new_prover_channel(q.tag());
            let (_, _, rows, _) = q.check(&mut a, &anchor, &s)?;
            let bound = digest(&[q.tag(), &anchor, a.narg_string()]);
            let err = s
                .check(&mut new_prover_channel(s.tag()), &bound, rows)
                .unwrap_err()
                .to_string();
            assert_eq!(err, "residual terminal equation");
            Arc::make_mut(s.slots.as_mut().unwrap().words.as_mut().unwrap()).swap(i, z);
            eprintln!("{case} rejected by {err}");
        }
        return Ok(());
    }
    if s.counted {
        // The claims from the table trees are unchanged. Mutate signed
        // coefficients to test their tie to the state reduction.
        let reject = |s: &mut State, offsets: &[(usize, i16)], what: &str| -> Result<()> {
            let w = Arc::make_mut(s.count_words.as_mut().unwrap());
            for &(i, d) in offsets {
                w[i] += d;
            }
            let anchor = digest(&[what.as_bytes(), &s.side, &q.side]);
            let mut a = new_prover_channel(q.tag());
            let (_, _, rows, _) = q.check(&mut a, &anchor, s)?;
            let bound = digest(&[q.tag(), &anchor, a.narg_string()]);
            let err = s
                .check(&mut new_prover_channel(s.tag()), &bound, rows)
                .unwrap_err()
                .to_string();
            assert_eq!(err, "residual terminal equation");
            let w = Arc::make_mut(s.count_words.as_mut().unwrap());
            for &(i, d) in offsets {
                w[i] -= d;
            }
            eprintln!("{what} rejected by {err}");
            Ok(())
        };
        // At row zero every product weight vanishes. The first case
        // needs the total, the second preserves the total and needs bitness.
        let old = s.count_words.as_ref().unwrap()[0];
        reject(&mut s, &[(0, 1 - 2 * old)], "zero row total")?;
        reject(&mut s, &[(0, 2), (B, -1)], "zero row nonbinary carry")?;
        // Change the quotient bitmap used for the off-support test
        // while leaving the original weighted claims in place.
        let anchor = digest(&[b"test/hidden-count-support", &s.side, &q.side]);
        let mut a = new_prover_channel(q.tag());
        let (_, _, mut rows, _) = q.check(&mut a, &anchor, &s)?;
        let bound = digest(&[q.tag(), &anchor, a.narg_string()]);
        let support = &mut rows.as_mut().unwrap().counts.last_mut().unwrap().support;
        let i = q.m.iter().position(|&x| x > 1).unwrap();
        let j = q.m.iter().position(|&x| x == 0).unwrap();
        for b in [i, j] {
            support[b / 8] ^= 1 << (b % 8);
        }
        let err = s
            .check(&mut new_prover_channel(s.tag()), &bound, rows)
            .unwrap_err()
            .to_string();
        assert_eq!(err, "residual terminal equation");
        eprintln!("swapped bin support rejected by {err}");
        let w = s.count_words.as_ref().unwrap();
        let base = 2 * PANEL;
        let i = 1 + w[base + 1..base + B].iter().position(|&x| x == 1).unwrap();
        let j = 1 + w[base + 1..base + B].iter().position(|&x| x == 0).unwrap();
        reject(
            &mut s,
            &[(base + i, -1), (base + j, 1)],
            "state count permutation",
        )?;
        return Ok(());
    }
    if s.selected {
        // The scatter follows the actual keys. Supply inconsistent
        // address witnesses under independent, fresh challenges.
        for (j, value, what) in [
            (0, 1, "first future key"),
            (1, 2, "nonbinary key"),
            (54 * K, 1, "nonzero padded key"),
            (16 * BODY, 1, "unused head key"),
        ] {
            let words = Arc::make_mut(q.addresses.as_mut().unwrap());
            let old = words[j];
            assert_ne!(old, value);
            words[j] = value;
            let err = check(&s, &q, what).unwrap_err().to_string();
            assert_eq!(err, "selected key terminal");
            eprintln!("{what} rejected by {err}");
            Arc::make_mut(q.addresses.as_mut().unwrap())[j] = old;
        }
        return Ok(());
    }
    let reject = |q: &Context, name: &str| {
        let why = check(&s, q, name).unwrap_err().to_string();
        assert_eq!(why, "residual terminal equation");
        eprintln!("{name} rejected by {why}");
    };
    q.raw += E::one();
    reject(&q, "misstated attention projection");
    q.raw -= E::one();
    let low = &mut q.norm.as_mut().unwrap().low;
    let i = low.iter().position(|&v| v != low[0]).unwrap();
    low.swap(0, i);
    reject(&q, "permuted low distances");
    q.norm.as_mut().unwrap().low.swap(0, i);
    let high = Arc::make_mut(&mut q.norm.as_mut().unwrap().words);
    let i = high.iter().position(|&v| v != high[0]).unwrap();
    high.swap(0, i);
    reject(&q, "permuted root limbs");
    Ok(())
}
