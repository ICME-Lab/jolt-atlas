#[path = "qa.rs"]
mod qa;
pub(super) use qa::Capture;
#[path = "qa_source.rs"]
mod shared;
use super::*;
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

const STAGES: usize = 2 * BODY + 1;
const GROUP: usize = 3 * STAGES;
const H: i64 = 32768;
const B: usize = 65536;
const TAG: &[u8] = b"atlas/qwen3-q10/57-norm-product-residual/s16/v1";
type Coef = Signed<16>;

fn catalog_pin(tag: &[u8], cat: &[u8]) -> String {
    digest(&[tag, cat]).iter().map(|b| format!("{b:02x}")).collect()
}
pub(super) fn plans(attention: bool) -> Result<()> {
    let slots = !attention
        && matches!(
            std::env::var("AKITA_QA").as_deref(),
            Ok("slots" | "packed" | "reciprocals")
        );
    for height in [64usize, 256, 1024] {
        let (n, width, label, tag) = if attention {
            (
                (height * 512).ilog2() as usize,
                BODY * (120 + height / 16) / 4,
                "qa",
                qa::TAG,
            )
        } else {
            let mode = std::env::var("AKITA_QA");
            let counted = matches!(mode.as_deref(), Ok("counts" | "slots" | "packed" | "reciprocals"));
            let selected = counted || mode.as_deref() == Ok("selected");
            let rows = selected || mode.as_deref() == Ok("rows");
            (
                (height * K).ilog2() as usize,
                GROUP
                    + if rows { ROW_WORDS } else { 0 }
                    + if selected { height.ilog2() as usize / 2 } else { 0 }
                    + if counted {
                        count_polys((height * K).ilog2() as usize)
                    } else {
                        0
                    },
                "state",
                if slots {
                    SLOTS_TAG
                } else if counted {
                    COUNTS_TAG
                } else if selected {
                    SELECTED_TAG
                } else if rows {
                    ROW_TAG
                } else {
                    TAG
                },
            )
        };
        let prev = if slots { vec![slot_profile(n)?] } else { vec![] };
        let request = GroupedGenerationRequest::new(PolynomialGroupLayout::new(n, width), prev);
        let key = request.key();
        let def = policy_of::<Coef>(CHUNKS);
        let mut policy = def;
        policy.opening_basis_range = (3, 3);
        let p = akita_planner::find_schedule(
            &key,
            Coef::committed_source_contract()?,
            &request.source_contracts(),
            &policy,
            Coef::ring_challenge_config,
        )?;
        let profile = GroupCommitPhaseParams::try_from_params(key.final_group, &p.schedule.root.params)?;
        let all = CommittedGroupBatchProfile {
            final_group: profile,
            precommitteds: key.precommitteds,
        };
        let cat = ValidatedScheduleCatalog::try_new(
            Coef::schedule_family_name(),
            [(all, p.schedule)],
            &def,
            Coef::ring_challenge_config,
        )?;
        let bytes = TrustedScheduleCatalog::<Coef>::new(cat, CHUNKS)?.to_artifact_bytes()?;
        fs::write(format!("{label}-{n}.akita"), &bytes)?;
        println!(
            "{} {} {} {:?}",
            n,
            catalog_pin(tag, &bytes),
            bytes.len(),
            profile.blocks()
        );
    }
    Ok(())
}

// Low signed columns at the same point. The high part is public only at
// exceptions, indexed in time-major order. A = (raw mod 2^24)/256 - 32768.
type Wires = [E; 3];
include!("energy.inc");

fn el(i: i64) -> E {
    ext(scalar(i))
}
fn signed(x: i32) -> i64 {
    i64::from(x as i16)
}
fn word(x: i32) -> usize {
    (signed(x) + H) as usize
}
fn hi(x: i32) -> i64 {
    (i64::from(x) - signed(x)) >> 16
}
fn low_byte(x: i32, q: i64, g: i64) -> usize {
    usize::from((x as u8).wrapping_mul(q as u8).wrapping_mul(g as u8)) << 8
}
fn val(c: u32) -> i64 {
    i64::from(c as u8) - 128
}
fn idx(c: u32) -> usize {
    (c >> 8) as usize
}
fn pop<const N: usize>(s: &mut &[u8]) -> Result<[u8; N]> {
    let (b, t) = s.split_at_checked(N).ok_or("short residual data")?;
    *s = t;
    Ok(b.try_into()?)
}
fn bounded(path: &Path, max: u64) -> Result<Vec<u8>> {
    if fs::metadata(path)?.len() > max {
        return Err("residual file too large".into());
    }
    Ok(fs::read(path)?)
}

struct Step {
    g: Vec<i64>,
    s: Vec<i64>,
    q: Vec<i64>,
    high: [Vec<u32>; 2],
    words: Arc<Vec<i16>>,
}
impl Step {
    fn corrections(&self, axis: usize, c: &[E], t: &[E]) -> E {
        self.high[axis].iter().fold(E::zero(), |a, &e| {
            let j = idx(e);
            a + el(val(e) << 16) * t[j / K] * c[j % K]
        })
    }
    fn check_change(&self, prev: Option<&Step>) -> Result<()> {
        if let Some(p) = prev {
            let mut h = p.high[0].iter().copied().peekable();
            for &j in &self.high[0] {
                while h.peek().is_some_and(|&x| idx(x) < idx(j)) {
                    h.next();
                }
                if let Some(i) = h.next_if(|&x| idx(x) == idx(j)) {
                    if (val(i) - val(j)).unsigned_abs() > 127 {
                        return Err("residual update bound".into());
                    }
                }
            }
        } else if !self.high[0].is_empty() {
            return Err("high embedding".into());
        }
        Ok(())
    }
    fn scale(s: i64) -> Result<i64> {
        if !(0..=1i64 << 56).contains(&s) {
            return Err("bad energy".into());
        }
        let h = (4 * s + 4295).isqrt();
        Ok(((1 << 31) + h) / (2 * h))
    }
    fn new(model: &[u8], j: usize) -> Result<Self> {
        let pos = (j / 2) * 2304 + (j % 2) * 1280;
        let g = take(&mut &model[pos * 4..], 4, K);
        if g.iter().any(|x| x.unsigned_abs() > 1 << 18) {
            return Err("gain interval".into());
        }
        Ok(Self {
            g,
            s: vec![],
            q: vec![],
            high: Default::default(),
            words: Arc::default(),
        })
    }
    fn generate(
        &mut self,
        x: &[i64],
        m: &mut [u32],
        wire: &mut Vec<u8>,
        slots: bool,
        reciprocals: bool,
    ) -> Result<()> {
        let n = x.len();
        let mut words = vec![0_i16; 3 * n];
        let mut pos = 0;
        for line in x.chunks_exact(K) {
            let s = line.iter().map(|v| v * v).sum();
            let q = Self::scale(s)?;
            self.s.push(s);
            self.q.push(q);
            if !reciprocals {
                wire.extend_from_slice(&s.to_le_bytes());
            }
            for (&v, &g) in line.iter().zip(&self.g) {
                let raw = v * q * g + (1 << 23);
                let y = checked(raw >> 24, 24)?;
                let a = ((raw >> 8) & 65535) - H;
                let triple = [v as i32, y as i32, a as i32];
                for (k, &val) in triple.iter().enumerate() {
                    if !(-127..=127).contains(&hi(val)) {
                        return Err("high state outside interval".into());
                    }
                    if hi(val) != 0 {
                        self.high[k].push(((pos as u32) << 8) | (hi(val) + 128) as u32)
                    }
                    words[k * n + pos] = val as i16;
                    m[word(val)] += 1;
                }
                m[((raw & 255) << 8) as usize] += 1;
                pos += 1;
            }
        }
        self.words = Arc::new(words);
        if slots {
            return Ok(());
        }
        for h in &self.high {
            wire.extend_from_slice(&(h.len() as u32).to_le_bytes());
            for p in h {
                wire.extend_from_slice(&p.to_le_bytes())
            }
        }
        Ok(())
    }
    fn read(&mut self, v: &mut &[u8], height: usize, slots: bool) -> Result<()> {
        for _ in 0..height {
            let s = i64::from_le_bytes(pop(v)?);
            self.q.push(Self::scale(s)?);
            self.s.push(s)
        }
        if slots {
            return Ok(());
        }
        for h in &mut self.high {
            let n = u32::from_le_bytes(pop(v)?) as usize;
            if n > height * K {
                return Err("bad high count".into());
            }
            for _ in 0..n {
                let z = u32::from_le_bytes(pop(v)?);
                if val(z) == 0
                    || val(z).unsigned_abs() > 127
                    || idx(z) >= height * K
                    || h.last().is_some_and(|&a| idx(a) >= idx(z))
                {
                    return Err("noncanonical high entry".into());
                }
                h.push(z)
            }
        }
        Ok(())
    }
    // I0161. Akita keeps the signed words. The first residual message
    // and fold read the two sparse correction streams in row order.
    fn plane(&self, axis: usize) -> &[i16] {
        let n = self.words.len() / 3;
        &self.words[axis * n..][..n]
    }
    fn full(&self, axis: usize) -> impl Iterator<Item = i32> + '_ {
        let mut entries = self.high[axis].iter().copied().peekable();
        self.plane(axis).iter().enumerate().map(move |(i, &v)| {
            let h = entries.next_if(|&e| idx(e) == i).map_or(0, val);
            i32::from(v) + ((h as i32) << 16)
        })
    }
    fn triples(&self) -> impl Iterator<Item = Wires> + '_ {
        self.full(0)
            .zip(self.full(1))
            .zip(self.plane(2))
            .map(|((x, y), &a)| [el(i64::from(x)), el(i64::from(y)), el(i64::from(a))])
    }
    fn projection(&self, axis: usize, b: &[E]) -> Vec<E> {
        let mut r = vec![E::zero(); K];
        for (line, &w) in self.plane(axis).chunks_exact(K).zip(b) {
            if w == E::zero() {
                continue;
            }
            for (z, &a) in r.iter_mut().zip(line) {
                *z += el(i64::from(a)) * w
            }
        }
        for &e in &self.high[axis] {
            let i = idx(e);
            r[i % K] += el(val(e) << 16) * b[i / K];
        }
        r
    }
}

include!("joint.inc");

struct Secret {
    backend: Host,
    group: akita_cpu_backend::CommitOutput<F, E>,
    high: Option<akita_cpu_backend::CommitOutput<F, E>>,
}
// I0155. Draw the input projection after both commitments, then use
// exactly the same scalar in the row-first and residual reductions.
struct InputRead {
    h: Vec<E>,
    tags: Vec<E>,
    value: E,
}
enum Embedding {
    Public(Vec<i16>),
    Pending,
    Linked(InputRead),
}
pub(super) struct State {
    batch: Option<[u8; 32]>,
    norm_rows: bool,
    selected: bool,
    counted: bool,
    slots: Option<SlotTable>,
    packed: bool,
    reciprocals: bool,
    late: bool,
    count_words: Option<Arc<Vec<i16>>>,
    bits: usize,
    rows: usize,
    start: usize,
    embed: Embedding,
    grouped: bool,
    layers: Vec<Step>,
    hist: Vec<u32>,
    side: Vec<u8>,
    head: Vec<i64>,
    cover: Option<CoverRead>,
    weights: Vec<E>,
    channel: Vec<E>,
    time: Vec<E>,
    column: Vec<E>,
    delta: Vec<E>,
    stamp: E,
    ys: Vec<E>,
    judge: AkitaCommitmentScheme<Coef>,
    setup: Material,
    com: Vec<u8>,
    private: Option<Secret>,
    table: Option<qa::Context>,
}

fn schedule(
    n: usize,
    rows: bool,
    selected: bool,
    counted: bool,
    slots: bool,
) -> Result<AkitaCommitmentScheme<Coef>> {
    let pin = if slots {
        match n {
            16 => "30e91e41bb6b45f3b77346a746721c6fc61c2108c8db47db3df36af28c247a44",
            18 => "1a9449fa46ce9b07798904f0fa4e118552fb2de7e4dc7c549a7fb3df64240222",
            20 => "4f489ac6bb7c5d94c49096568fb6b815114ab2f4ba0bf47cd2119179fd7a8912",
            _ => return Err("unsupported slot height".into()),
        }
    } else if counted {
        match n {
            16 => "775b0bf3e0730d85991e822733b79bac9955e57e0481de2d287743cf6f395ad6",
            18 => "219552151b792f61fd784a9cbb6c9fbd9a7a067da5990ed2ed8edb8865be2726",
            20 => "c865eebfd9f480cd08e1833d8edeb153b2f1157c548a048d7fa9ea9ed4730853",
            _ => return Err("unsupported counter height".into()),
        }
    } else if selected {
        match n {
            16 => "f1b95d9dde068710e906816ac3746968e21742d3ebf429e424b9db4ab376525b",
            18 => "980085af4cc8b11925b36bb81c15c6bca742017c802d54a22c447047e0faf73b",
            20 => "33cf5bbecea937cb71b822a7c8ad993674ea65adf50ab5c6ffa8c317f5e9c8cd",
            _ => return Err("unsupported key height".into()),
        }
    } else if rows {
        match n {
            16 => "937e2e496ffce4dfb3a462724a4adde6679514d17788ed6863971d6c5354acd3",
            18 => "05049c8150d6ebe90d9a392adad28f75addf679f1b09306091fdc15ced3c3f7f",
            20 => "be449e3cd939fed617a6d7e49a75df88f6bb759fada94dfd52fbee111eb375ab",
            _ => return Err("unsupported row height".into()),
        }
    } else {
        match n {
            16 => "0d8a5389b627ec057a377143e3680d641ce32b40eddbc18fc46df5dbc2329f8b",
            18 => "4d70b06d6577440309a7f0b1e60eb930822daa865f4af2280122ab2583f5d32f",
            20 => "4fa807c494577d6f92fbc1e018385271699105c9a816a970218b294e98ee7cf9",
            _ => return Err("unsupported residual height".into()),
        }
    };
    let bytes = bounded(Path::new(&format!("state-{n}.akita")), 1 << 18)?;
    if catalog_pin(
        if slots {
            SLOTS_TAG
        } else if counted {
            COUNTS_TAG
        } else if selected {
            SELECTED_TAG
        } else if rows {
            ROW_TAG
        } else {
            TAG
        },
        &bytes,
    ) != pin
    {
        return Err("residual catalog pin".into());
    }
    Ok(AkitaCommitmentScheme::<Coef>::new(
        TrustedScheduleCatalog::<Coef>::from_artifact_bytes(&bytes, CHUNKS)?,
    ))
}
pub(super) fn bind(orig: [u8; 32], s: &Option<State>) -> [u8; 32] {
    match s {
        None => orig,
        Some(p) => {
            let key = digest(&[p.tag(), &orig, &p.side]);
            let key = if cover::folded() {
                digest(&[b"atlas/q10/folded-cover/v1", &key])
            } else {
                key
            };
            // Public verifier choice. A malformed profile also fails in check.
            let key = match ShiftWork::read() {
                Ok(Some(w)) => digest(&[b"atlas/q10/shift-work/v1", &[w.joint as u8, w.bits as u8], &key]),
                _ => key,
            };
            match &p.table {
                Some(a) => digest(&[a.tag(), &key, &a.side]),
                None => key,
            }
        }
    }
}

impl State {
    fn weighted(&self) -> bool {
        self.grouped || self.linked() || self.table.as_ref().is_some_and(qa::Context::weighted)
    }

    fn tag(&self) -> &'static [u8] {
        if self.reciprocals && block_scores() {
            match Edge::selected() {
                Edge::Line => b"atlas/qwen3-q10/57-norm-product-residual/s16/block-scores/v1",
                Edge::Direct => b"atlas/qwen3-q10/57-norm-product-residual/s16/direct/v1",
                Edge::Reduced => b"atlas/qwen3-q10/57-norm-product-residual/s16/reduced/v1",
            }
        } else if self.reciprocals && one_stage_product() {
            b"atlas/qwen3-q10/57-norm-product-residual/s16/stage-product/v1"
        } else if self.reciprocals && mlp::projected() {
            b"atlas/qwen3-q10/57-norm-product-residual/s16/gate-projection/v1"
        } else if self.reciprocals {
            b"atlas/qwen3-q10/57-norm-product-residual/s16/reciprocals/v1"
        } else if self.packed {
            b"atlas/qwen3-q10/57-norm-product-residual/s16/packed/v1"
        } else if self.slots.is_some() {
            SLOTS_TAG
        } else if self.counted {
            COUNTS_TAG
        } else if self.selected {
            SELECTED_TAG
        } else if self.norm_rows {
            ROW_TAG
        } else if self.grouped {
            b"atlas/qwen3-q10/57-norm-product-residual/s16/grouped/v1"
        } else if self.linked() {
            b"atlas/qwen3-q10/57-norm-product-residual/s16/linked/v1"
        } else if self.weighted() {
            b"atlas/qwen3-q10/57-norm-product-residual/s16/weighted/v1"
        } else {
            TAG
        }
    }

    pub(super) fn linked(&self) -> bool {
        !matches!(self.embed, Embedding::Public(_))
    }

    pub(super) fn input_claim(&mut self, ch: &mut impl ProofChannel, h: &[E], live: &[E]) -> Result<E> {
        if !matches!(self.embed, Embedding::Pending) || h.len() != K || live.len() != self.rows {
            return Err("unexpected input read".into());
        }
        let mut tags = live.to_vec();
        // The model selector need only visit real IDs. The first state
        // must additionally be zero at every other row.
        let pad = (1usize << (self.bits - 10)) - live.len();
        if pad != 0 {
            tags.extend(ext_challenges::<E, _>(ch, site(4, 12), pad)?);
        }
        let mut value = [E::zero()];
        if self.private.is_some() {
            value[0] = dot(&self.layers[0].projection(0, &tags), h);
        }
        exchange_extension_group::<F, E, _>(ch, site(4, 13), &mut value)?;
        self.embed = Embedding::Linked(InputRead {
            h: h.to_vec(),
            tags,
            value: value[0],
        });
        Ok(value[0])
    }

    // The public state file ends at the outer commitment. It precedes
    // even the first embedding challenge of the weight proof.
    pub(super) fn begin(
        kind: Mode,
        model: &[u8],
        req: &[u8],
        hints: &mut Vec<u8>,
        dir: &Path,
        prove: bool,
        capture: Option<Capture>,
        batch: Option<&Batch>,
    ) -> Result<Option<Self>> {
        let late = batch.is_some_and(|b| b.late);
        let mode = if batch.is_some() {
            Ok("reciprocals".to_owned())
        } else {
            std::env::var("AKITA_QA")
        };
        let counted = matches!(mode.as_deref(), Ok("counts" | "slots" | "packed" | "reciprocals"));
        let selected = counted || mode.as_deref() == Ok("selected");
        let norm_rows = selected || matches!(mode.as_deref(), Ok("rows"));
        let reciprocals = mode.as_deref() == Ok("reciprocals");
        let packed = reciprocals || mode.as_deref() == Ok("packed");
        let slots = packed || mode.as_deref() == Ok("slots");
        let grouped = norm_rows || matches!(mode.as_deref(), Ok("grouped"));
        let mut capture = capture;
        let mut early = None;
        let folded = cover::folded();
        if std::env::var_os("AKITA_COVER").is_some()
            && !(folded && batch.is_some() && std::env::var("AKITA_QA").as_deref() == Ok("scoresall"))
        {
            return Err("folded cover requires the covered scoresall registration".into());
        }
        let linked = matches!(mode.as_deref(), Ok("linked")) || (grouped && (!columns::certified() || folded));
        if linked && columns::certified() && !folded {
            return Err("cover needs the public input rows".into());
        }
        let format = match mode.as_deref() {
            Ok("1") => Some(qa::Format::Raw),
            Ok("interval") => Some(qa::Format::Interval),
            Ok("grouped") => Some(qa::Format::Grouped),
            Ok("rows") => Some(qa::Format::Rows),
            Ok("selected") => Some(qa::Format::Selected),
            Ok("counts") => Some(qa::Format::Counts),
            Ok("slots") => Some(qa::Format::Slots),
            Ok("packed") => Some(qa::Format::Packed),
            Ok("reciprocals") => Some(qa::Format::Reciprocals),
            Ok("weighted" | "linked") => Some(qa::Format::Weighted),
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => return Err(
                "AKITA_QA expects 0, 1, interval, weighted, linked, grouped, rows, selected, counts, slots, packed, reciprocals, batched, single, late, lateall, joined, split, wide, wideall, linear, linearall, cut, cutall, window, windowall, compact, compactall, stage, stageall, scores, scoresall, paired or chunked"
                    .into(),
            ),
        };
        match std::env::var("AKITA_STATE").as_deref() {
            Ok("1") => (),
            Ok("0") | Err(std::env::VarError::NotPresent) => {
                return if format.is_some() {
                    Err("qa requires AKITA_STATE=1".into())
                } else {
                    Ok(None)
                }
            }
            _ => return Err("AKITA_STATE must be 0 or 1".into()),
        }
        if kind != Mode::Six || !columns::long() {
            return Err("use six with a panel family".into());
        }
        let height = columns::layout().positions.next_power_of_two();
        let ids = statement(model, req, height, true)?;
        let rows = ids[0] + ids[1] - 1;
        let prefix = if linked && !prove { 0 } else { 2 * rows * K };
        if rows > height || hints.len() < prefix || (linked && !prove && !folded && hints.len() != 4 * ids[1]) {
            return Err("residual size".into());
        }
        let start = ids[0] - 1;
        let bits = (height * K).ilog2() as usize;
        let timer = Instant::now();
        let (judge, setup) = if let Some(b) = batch {
            (b.judge.clone(), b.setup.clone())
        } else {
            let judge = schedule(bits, norm_rows, selected, counted, slots)?;
            let setup = Material::new(
                &judge,
                prove,
                bits,
                GROUP
                    + if norm_rows { ROW_WORDS } else { 0 }
                    + if selected { (bits - 10) / 2 } else { 0 }
                    + if counted { count_polys(bits) } else { 0 }
                    + if slots { slot_width(bits) } else { 0 },
            )?;
            (judge, setup)
        };
        let mp = judge
            .schedules()
            .rows()
            .next()
            .ok_or("state plan")?
            .profiles()
            .final_group;
        let embed = hints[..prefix]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| i16::from_le_bytes(b))
            .collect::<Vec<_>>();
        let hp = if slots {
            Some(
                judge
                    .schedules()
                    .rows()
                    .next()
                    .ok_or("high schedule")?
                    .profiles()
                    .precommitteds
                    .iter()
                    .rev()
                    .nth(usize::from(late))
                    .copied()
                    .ok_or("no high profile")?,
            )
        } else {
            None
        };
        let mut slot_table = None;
        let mut count_words = None;
        let mut side = if prove {
            vec![0u8; if counted { 0 } else { 4 * B }]
        } else {
            bounded(&dir.join("state"), 1 << 25)?
        };
        let mut layers = Vec::with_capacity(STAGES);
        let mut hist = vec![0u32; B];
        let mut head = Vec::new();
        let (com, private) = if prove {
            let mut x = embed.iter().map(|&i| i64::from(i)).collect::<Vec<_>>();
            x.resize(height * K, 0);
            let mut public = hints[..2 * rows * K].to_vec();
            let mut src = &hints[2 * rows * K..];
            for j in 0..STAGES {
                let mut s = Step::new(model, j)?;
                s.generate(&x, &mut hist, &mut side, slots, reciprocals)?;
                s.check_change(layers.last())?;
                if j + 1 < STAGES {
                    if j % 2 == 0 && capture.is_none() {
                        let before = src;
                        for _ in 0..4 {
                            bridge(&mut src, 24, rows)?;
                        }
                        public.extend_from_slice(&before[..before.len() - src.len()]);
                    }
                    let d = bridge(&mut src, 24, rows)?;
                    for (a, v) in x.iter_mut().zip(d) {
                        *a = checked(*a + v, 24)?
                    }
                } else if columns::certified() && !folded {
                    for y in s.full(1) {
                        head.push(i64::from(y));
                        side.extend_from_slice(&y.to_le_bytes())
                    }
                }
                layers.push(s);
            }
            public.extend_from_slice(src);
            *hints = public;
            if !counted {
                for (v, w) in side.as_chunks_mut::<4>().0.iter_mut().zip(&hist) {
                    *v = w.to_le_bytes()
                }
            }
            columns::footprint("state_prepare", 0);
            let elapsed = timer.elapsed().as_nanos();
            // Row data is bound before the model draws. The raw replay
            // and captured path both construct the same signed planes.
            if norm_rows {
                early = Some(qa::Context::begin(
                    model,
                    hints,
                    rows,
                    height,
                    dir,
                    true,
                    format.ok_or("missing QK format")?,
                    capture.take(),
                    if reciprocals { &layers } else { &[] },
                    batch,
                )?);
            }
            let committing = Instant::now();
            let backend = host_for(batch, &setup)?;
            let mut polys: Vec<_> = layers
                .iter()
                .flat_map(|s| shared::chunks(&s.words, bits))
                .collect();
            if let Some(q) = &early {
                let row = q.norm.as_ref().ok_or("missing QK row words")?;
                polys.extend(shared::chunks(&row.words, bits));
                if let Some(index) = &q.addresses {
                    polys.extend(shared::chunks(index, bits));
                }
                if counted {
                    count_words = Some(q.count_bits(&hist));
                }
            }
            if let Some(bits_source) = &count_words {
                polys.extend(shared::chunks(bits_source, bits));
            }
            let high = if let Some(p) = hp {
                let start = Instant::now();
                let mut table = SlotTable::make(
                    &layers,
                    early.as_ref().ok_or("missing QA high words")?,
                    bits,
                    &mut side,
                )?;
                if reciprocals {
                    table.store_scales(&layers)?;
                }
                let src = shared::chunks(table.words.as_ref().unwrap(), bits).collect();
                let g = backend.commit(
                    judge.schedules(),
                    &backend.import_source(src)?,
                    GroupContext::explicit(&p),
                )?;
                table.com = coeff(&g.committed_group);
                side.extend(&table.com);
                eprintln!(
                    "high prepare_commit {} bytes {}",
                    start.elapsed().as_nanos(),
                    table.com.len()
                );
                slot_table = Some(table);
                Some(g)
            } else {
                None
            };
            columns::footprint("state_inputs", 0);
            let group = backend.commit(
                judge.schedules(),
                &backend.import_source(polys)?,
                GroupContext::explicit(&mp),
            )?;
            columns::footprint("state_commit", 0);
            let bytes = coeff(&group.committed_group);
            side.extend_from_slice(&bytes);
            if side.len() > 1 << 25 {
                return Err("residual side too long".into());
            }
            eprintln!(
                "state prepare {} commit {} side {} reduced {}",
                elapsed,
                committing.elapsed().as_nanos(),
                side.len(),
                hints.len()
            );
            (bytes, Some(Secret { backend, group, high }))
        } else {
            let mut src = &side[..];
            if !counted {
                for z in &mut hist {
                    *z = u32::from_le_bytes(pop(&mut src)?)
                }
                if hist.iter().map(|&x| u64::from(x)).sum::<u64>() != (4 * STAGES * height * K) as u64 {
                    return Err("histogram total".into());
                }
            }
            for j in 0..STAGES {
                let mut s = Step::new(model, j)?;
                if !reciprocals {
                    s.read(&mut src, height, slots)?;
                }
                if !slots {
                    s.check_change(layers.last())?;
                }
                layers.push(s);
            }
            if columns::certified() && !folded {
                for _ in 0..height * K {
                    let val = i64::from(i32::from_le_bytes(pop(&mut src)?));
                    head.push(checked(val, 24)?);
                }
            }
            if let Some(p) = hp {
                let table = SlotTable::read(&mut src, bits, p, late && qa::expanded())?;
                if reciprocals {
                    table.reserve_scales()?;
                }
                slot_table = Some(table);
            }
            parse(mp, src)?;
            (src.to_vec(), None)
        };
        let table = if early.is_some() {
            early
        } else {
            format
                .map(|q| qa::Context::begin(model, hints, rows, height, dir, prove, q, capture, &[], batch))
                .transpose()?
        };
        let embed = if linked {
            if prove {
                *hints = hints.split_off(prefix);
            }
            Embedding::Pending
        } else {
            Embedding::Public(embed)
        };
        Ok(Some(Self {
            batch: batch.map(|v| v.stamp),
            table,
            bits,
            rows,
            start,
            embed,
            grouped,
            norm_rows,
            selected,
            counted,
            slots: slot_table,
            packed,
            reciprocals,
            late,
            count_words,
            layers,
            hist,
            side,
            head,
            cover: None,
            weights: vec![],
            channel: vec![],
            time: vec![],
            column: vec![],
            delta: vec![],
            stamp: E::zero(),
            ys: vec![],
            judge,
            setup,
            com,
            private,
        }))
    }
    pub(super) fn initial(&mut self, ch: &mut impl ProofChannel, a: &[E], b: &[E], tags: &[E]) -> Result<E> {
        self.weights = tags[..N_OPS].to_vec();
        self.channel = a.to_vec();
        self.time = b.to_vec();
        self.time[self.rows..].fill(E::zero());
        self.delta = vec![E::zero(); STAGES];
        for j in 0..STAGES - 1 {
            let w = tags[(j / 2) * 12 + if j % 2 == 0 { 4 } else { 11 }];
            self.delta[j] -= w;
            self.delta[j + 1] += w
        }
        let mut v = [E::zero()];
        if self.private.is_some() {
            v[0] = self
                .layers
                .par_iter()
                .zip(&self.delta)
                .map(|(s, w)| dot(&s.projection(0, &self.time), a) * *w)
                .reduce(E::zero, |z, t| z + t)
        }
        exchange_extension_group::<F, E, _>(ch, site(80, 0), &mut v)?;
        self.stamp = v[0];
        if let Some(qa) = &mut self.table {
            v[0] += qa.initial(ch, &self.channel, &self.time, &self.weights)?;
        }
        Ok(v[0])
    }
    pub(super) fn shared_qa(&self) -> bool {
        self.table.is_some()
    }
    pub(super) fn attention(&mut self, l: usize, retained: &mut hold::Retained) -> Result<Vec<E>> {
        self.table
            .as_mut()
            .ok_or("qa missing")?
            .projected(l, &self.time, retained)
    }
    pub(super) fn final_rows(&self) -> &[i64] {
        &self.head[(self.start * K)..(self.rows * K)]
    }
    pub(super) fn projected(&mut self, j: usize, retained: &mut hold::Retained) -> Result<Vec<E>> {
        let v = if self.private.is_none() {
            vec![E::zero(); K]
        } else if j + 1 == STAGES {
            let mut mask = self.time.clone();
            for (i, w) in mask.iter_mut().enumerate() {
                if !self.active_head(i) {
                    *w = E::zero();
                }
            }
            self.layers[j].projection(1, &mask)
        } else {
            retained.project(&self.time, self.rows, K, || {
                Ok(self.layers[j]
                    .full(1)
                    .take(self.rows * K)
                    .map(i64::from)
                    .collect())
            })?
        };
        if self.private.is_some() {
            self.ys.extend_from_slice(&v)
        }
        Ok(v)
    }
    pub(super) fn lift(&mut self, ch: &mut impl ProofChannel, u: &[E], xp: &mut [E]) -> Result<()> {
        if u.len() != 10 {
            return Err("state column".into());
        }
        self.column = sc::equality(u);
        let count = STAGES - usize::from(!self.head.is_empty());
        let mut given = if self.private.is_some() {
            self.ys.chunks_exact(K).map(|x| dot(x, &self.column)).collect()
        } else {
            vec![E::zero(); count]
        };
        if given.len() != count {
            return Err("incomplete residual projections".into());
        }
        exchange_extension_group::<F, E, _>(ch, site(80, 1), &mut given)?;
        if self.private.is_none() {
            for (j, &q) in given.iter().enumerate() {
                let (slot, from, n) = if j + 1 == STAGES {
                    (BODY * TILES, N_BODY, HEAD_TILES)
                } else if j % 2 == 0 {
                    ((j / 2) * TILES, (j / 2) * 12, 4)
                } else {
                    ((j / 2) * TILES + 6, (j / 2) * 12 + 5, 6)
                };
                for i in 0..n {
                    xp[slot + i] += self.weights[from + i] * q
                }
            }
        }
        self.ys = given;
        self.ys.resize(STAGES, E::zero());
        if let Some(qa) = &mut self.table {
            qa.lift(ch, &self.column, &self.weights, xp)?;
        }
        Ok(())
    }
}

// Work on a single 4 x height x width extent. The product tree holds
// only denominators. The verifier never allocates its rows or leaves.
fn fill_words(step: &Step, out: &mut [u16]) {
    // F0803. A high correction vanishes in all four range leaves.
    let planes: [&[i16]; 3] = std::array::from_fn(|j| step.plane(j));
    debug_assert_eq!(out.len(), 4 * planes[0].len());
    out.par_chunks_exact_mut(4 * K).enumerate().for_each(|(t, dst)| {
        for (c, a) in dst.chunks_exact_mut(4).enumerate() {
            let i = t * K + c;
            for j in 0..3 {
                a[j] = word(i32::from(planes[j][i])) as u16
            }
            a[3] = low_byte(i32::from(planes[0][i]), step.q[t], step.g[c]) as u16;
        }
    });
}
fn parent_row(a: &[E]) -> Vec<E> {
    if a.len() >= 16384 {
        a.par_chunks_exact(2)
            .with_min_len(1024)
            .map(|v| v[0] * v[1])
            .collect()
    } else {
        a.chunks_exact(2).map(|v| v[0] * v[1]).collect()
    }
}
fn tree(mut a: Vec<E>) -> (Vec<Vec<E>>, E) {
    let mut layers = vec![];
    while a.len() > 1 {
        let next = parent_row(&a);
        layers.push(a);
        a = next;
    }
    (layers, a[0])
}
fn eval_hist(hist: &[u32], z: E) -> E {
    hist.iter().enumerate().fold(E::one(), |p, (i, &m)| {
        let mut k = m;
        let mut base = z - el(i as i64);
        let mut v = p;
        while k != 0 {
            if k & 1 != 0 {
                v *= base
            }
            k >>= 1;
            base *= base
        }
        v
    })
}
fn plus<const M: usize>(a: [E; M], b: [E; M]) -> [E; M] {
    std::array::from_fn(|k| a[k] + b[k])
}
include!("endpoints.inc");
include!("leaves.inc");
include!("stage_product.inc");
include!("cover_read.inc");
include!("shift_work.inc");
include!("norm_rows.inc");
include!("key_bits.inc");
include!("counts.inc");
include!("slots.inc");
include!("reciprocals.inc");

struct End {
    claim: E,
    stages: Vec<E>,
    plane: [E; 4],
    col: Vec<E>,
    time: Vec<E>,
}
fn product_tree(
    ch: &mut impl ProofChannel,
    first: u32,
    n: usize,
    z: E,
    leaves: Option<&[u16]>,
    weighted: bool,
) -> Result<(Vec<E>, E, E, [E; 2])> {
    let (x, v, p, last) = forest(ch, first, n, &[z], leaves, weighted, false)?;
    Ok((x, v, p[0], last))
}
fn forest(
    ch: &mut impl ProofChannel,
    first: u32,
    n: usize,
    shifts: &[E],
    leaves: Option<&[u16]>,
    weighted: bool,
    counted: bool,
) -> Result<(Vec<E>, E, Vec<E>, [E; 2])> {
    let skip = weighted
        && n == 27
        && shifts.len() > 1
        && leaves.is_some()
        && std::env::var("AKITA_PAIR_LEVEL").as_deref() != Ok("retain");
    forest_mode(
        ch,
        first,
        n,
        shifts,
        leaves,
        weighted,
        counted,
        if skip { 2 } else { 1 },
    )
}
fn forest_mode(
    ch: &mut impl ProofChannel,
    first: u32,
    n: usize,
    shifts: &[E],
    leaves: Option<&[u16]>,
    weighted: bool,
    counted: bool,
    stored_level: usize,
) -> Result<(Vec<E>, E, Vec<E>, [E; 2])> {
    let skip = stored_level >= 2;
    let prover = leaves.is_some();
    if !shifts.len().is_power_of_two() || n < 2 || leaves.is_some_and(|a| a.len() != 1 << n) {
        return Err("bad product size".into());
    }
    let top = shifts.len().ilog2() as usize;
    let k = top + 5 * usize::from(counted);
    if (k > 0 && (!weighted || n < k + 3)) || counted && n != 21 + top {
        return Err("bad joined product size".into());
    }
    let z = shifts[0];
    // The shift is constant on each subtree. No dense shifted leaves.
    let (mut layers, root) = if let Some(a) = leaves {
        if skip {
            if !weighted || n < top + 3 || n < k + 2 {
                return Err("unaligned checkpoint".into());
            }
            if stored_level == 3 {
                if shifts.len() != 1 || n < 6 {
                    return Err("octet checkpoint".into());
                }
                octet_tree(a, z)
            } else {
                upper_tree(a, shifts)
            }
        } else {
            let zz = z * z;
            let pairs = a.par_chunks_exact(2).with_min_len(1024);
            tree(if top == 0 {
                pairs.map(|p| shifted_pair(p, z, zz)).collect()
            } else {
                let shifts: Vec<_> = shifts.iter().map(|&z| (z, z * z)).collect();
                pairs
                    .enumerate()
                    .map(|(i, p)| {
                        let (z, zz) = shifts[i >> (n - top - 1)];
                        shifted_pair(p, z, zz)
                    })
                    .collect()
            })
        }
    } else {
        (vec![], E::zero())
    };
    if prover && n >= 22 {
        columns::footprint("range_levels", n);
    }
    let (x, claim, result, last) = if k > 0 {
        join_roots(ch, first, &mut layers, prover, n, k, counted)?
    } else {
        let mut r = vec![root];
        exchange_extension_group::<F, E, _>(ch, site(first, 0), &mut r)?;
        (vec![], r[0], r, [E::zero(); 2])
    };
    let (x, claim, last) = descend(
        ch,
        first,
        n,
        shifts,
        leaves,
        weighted,
        skip,
        prover,
        layers,
        x,
        claim,
        last,
        |_, _| {},
    )?;
    Ok((x, claim, result, last))
}

fn scalar_edge(
    ch: &mut impl ProofChannel,
    stage: u32,
    depth: usize,
    mode: Edge,
    parent: E,
    values: Option<[E; 2]>,
) -> Result<[E; 2]> {
    let mut pair = values.unwrap_or([E::zero(); 2]);
    let short = mode == Edge::Reduced && parent != E::zero();
    let width = if short { 1 } else { 2 };
    exchange_extension_group::<F, E, _>(ch, site(stage, depth), &mut pair[..width])?;
    if short && values.is_none() {
        pair[1] = parent * jolt_field::Field::inverse(&pair[0]).ok_or("zero nonzero-product pivot")?;
    }
    Ok(pair)
}

#[test]
fn scalar_edge_decoding() -> Result<()> {
    let tag = b"interior/scalar/read";
    for [a, b] in [[2, 3], [2, 0], [0, 3], [0, 0]] {
        let pair = [el(a), el(b)];
        let p = pair[0] * pair[1];
        for mode in [Edge::Line, Edge::Direct, Edge::Reduced] {
            let mut w = new_prover_channel(tag);
            assert_eq!(scalar_edge(&mut w, 2, 1, mode, p, Some(pair))?, pair);
            let bytes = w.narg_string();
            assert_eq!(bytes.len(), if mode == Edge::Reduced && p != E::zero() { 16 } else { 32 });
            let mut r = new_verifier_channel(tag, bytes);
            assert_eq!(scalar_edge(&mut r, 2, 1, mode, p, None)?, pair);
            r.check_eof()?;
        }
    }
    let mut r = new_verifier_channel(tag, &[0; 16]);
    assert!(scalar_edge(&mut r, 2, 1, Edge::Reduced, E::one(), None).is_err());
    Ok(())
}

// Shared by the original forest, the common upper proof and the local restarts.
// A real prover may receive extension cells directly instead of short leaves.
fn descend(
    ch: &mut impl ProofChannel,
    first: u32,
    n: usize,
    shifts: &[E],
    leaves: Option<&[u16]>,
    weighted: bool,
    skip: bool,
    prover: bool,
    mut layers: Vec<Vec<E>>,
    mut x: Vec<E>,
    mut claim: E,
    mut last: [E; 2],
    mut tap: impl FnMut(usize, &[E]),
) -> Result<(Vec<E>, E, [E; 2])> {
    let z = shifts.first().copied().unwrap_or_else(E::zero);
    let edges = Edge::selected();
    for depth in x.len()..n {
        let stage = first + 1 + depth as u32;
        let mut parent = claim;
        let mut v = layers.pop().unwrap_or_default();
        let mut y = vec![];
        let mut prefix = E::one();
        if skip && prover && depth + 3 == n && v.is_empty() {
            v = quad_products(leaves.ok_or("missing checkpoint words")?, shifts);
            if n >= 22 {
                columns::footprint("restore_four", n);
            }
        }
        if skip && depth + 2 == n {
            if let Some(words) = leaves {
                let (r, folded) = resume_products(ch, stage, words, shifts, &x, last, &mut parent)?;
                v = folded;
                y.push(r);
            }
        }
        if weighted && depth + 1 == n && depth >= 2 {
            if let Some(words) = leaves {
                let begin = Instant::now();
                let grid = LeafGrid::across(words, &x[2..], shifts);
                let r = grid
                    .first(last, x[1])
                    .round(ch, stage, 0, true, x[0], Some(last), &mut parent)?;
                let t = grid
                    .second(r)
                    .round(ch, stage, 1, true, x[1], None, &mut parent)?;
                let ready = begin.elapsed().as_nanos();
                v = restore_pairs(words, r, t, shifts);
                if std::env::var_os("AKITA_PHASES").is_some() {
                    eprintln!(
                        "range leaves {} grid {} restore {}",
                        words.len(),
                        ready,
                        begin.elapsed().as_nanos() - ready
                    );
                }
                y.extend([r, t]);
            }
        }
        for k in y.len()..depth {
            let raw = (k == 0 && depth + 1 == n).then_some(leaves).flatten();
            let prior = (k == 0).then_some(last);
            let msg = if let Some(words) = raw {
                tree_message(
                    words,
                    &x,
                    prefix,
                    parent,
                    prior,
                    |_, _| unreachable!("both endpoints are known"),
                    |d| el((i64::from(d[0]) - i64::from(d[2])) * (i64::from(d[1]) - i64::from(d[3]))),
                )
            } else if prover {
                tree_message(
                    &v,
                    &x[k..],
                    prefix,
                    parent,
                    prior,
                    |a, b| *a * *b,
                    |d| (d[2] - d[0]) * (d[3] - d[1]),
                )
            } else {
                Quadratic::empty()
            };
            let p = msg.round(ch, stage, k, weighted, x[k], prior, &mut parent)?;
            if let Some(words) = raw {
                let line = |a: u16, b: u16| z - el(i64::from(a)) + p * el(i64::from(a) - i64::from(b));
                v = words
                    .par_chunks_exact(4)
                    .with_min_len(1024)
                    .map(|d| [line(d[0], d[2]), line(d[1], d[3])])
                    .collect::<Vec<_>>()
                    .into_flattened();
            } else if prover {
                fold_tree(&mut v, |a, b| a + p * (b - a))
            }
            if !weighted {
                prefix *= p * x[k] + (E::one() - p) * (E::one() - x[k]);
            }
            y.push(p);
            if prover && depth + 1 == n {
                tap(k + 1, &v);
            }
        }
        let mode = edges.interior(weighted, depth + 1 == n);
        let pair = scalar_edge(ch, stage, depth, mode, parent, prover.then(|| [v[0], v[1]]))?;
        if prefix * pair[0] * pair[1] != parent {
            return Err("incorrect product reduction".into());
        }
        let u = mode.coordinate(ch, stage, depth + 1)?;
        claim = pair[0] + u * (pair[1] - pair[0]);
        last = pair;
        y.insert(0, u);
        x = y;
    }
    Ok((x, claim, last))
}

fn product(
    ch: &mut impl ProofChannel,
    j: usize,
    n: usize,
    group: &[Step],
    z: E,
    weighted: bool,
) -> Result<(End, E)> {
    let len = group.len().next_power_of_two();
    let pad = len != group.len();
    if pad && (group.len() != STAGES || j != 0 || !weighted) {
        return Err("stage product geometry".into());
    }
    let leaves = (!group[0].words.is_empty()).then(|| {
        let mut buf = vec![0u16; len << (n + 2)];
        for (s, dst) in group.iter().zip(buf.chunks_exact_mut(1 << (n + 2))) {
            fill_words(s, dst);
        }
        buf
    });
    let (x, claim, root) = if pad {
        let keep = std::env::var("AKITA_STAGE_LEVEL").as_deref() == Ok("keep");
        stage_tree(ch, n + 8, z, leaves.as_deref(), keep)?
    } else {
        let (x, claim, root, _) = product_tree(
            ch,
            100 + (j as u32) * 32,
            n + 2 + len.ilog2() as usize,
            z,
            leaves.as_deref(),
            weighted,
        )?;
        (x, claim, root)
    };
    Ok((
        End {
            claim,
            stages: stage_weights(&x[n + 2..], group.len()),
            plane: sc::equality(&x[..2]).try_into().unwrap(),
            col: sc::equality(&x[2..12]),
            time: sc::equality(&x[12..n + 2]),
        },
        root,
    ))
}

// The three range terms share one time vector. Their plane factors
// live on the channel axis, leaving a slot for the input projection.
type Channel = [E; 7];
type Time = [E; 6];
fn line<const M: usize>(a: [E; M], b: [E; M], x: E) -> [E; M] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * x)
}
fn sample<const M: usize>(a: [E; M], b: [E; M]) -> [E; M] {
    std::array::from_fn(|i| b[i] + b[i] - a[i])
}
fn instance(x: Wires, c: &Channel, r: &Time) -> E {
    let input = if r[4] == E::zero() { E::zero() } else { c[6] * r[4] };
    x[0] * (c[0] * r[0] + c[2] * r[2] + c[5] * r[3] + input + r[5] * x[0])
        + x[1] * (c[1] * r[1] + c[3] * r[2])
        + x[2] * (c[4] * r[2])
}

struct Forms {
    c: Vec<Channel>,
    t: Vec<Time>,
    wires: Vec<Wires>,
}
impl Forms {
    fn from(s: &State, j: usize, end: &End, mix: E, weight: E, coins: &[E]) -> (Self, E) {
        let a = &s.layers[j];
        let [x, y, h, r] = end.plane;
        let [output, omega] = [coins[1], coins[2]];
        let mut public = el(H) * (x + y + h);
        if s.slots.is_none() {
            public -= x * a.corrections(0, &end.col, &end.time) + y * a.corrections(1, &end.col, &end.time);
        }
        let mut target = output * s.ys[j] - mix * public;
        let d = s.delta[j] * weight;
        // coins[3] is independent of the common stamp weight. It was
        // drawn and discarded in the public-embedding protocol.
        let input = match &s.embed {
            Embedding::Linked(v) if j == 0 => {
                target += coins[3] * v.value;
                Some(v)
            }
            _ => None,
        };
        let ry = y - el(1 << 32) * r;
        let rh = h - el(1 << 16) * r;
        let c = (0..K)
            .map(|k| {
                let b = end.col[k];
                [
                    s.channel[k],
                    s.column[k],
                    b * x,
                    b * ry,
                    b * rh,
                    b * el(a.g[k]),
                    input.map_or(E::zero(), |v| v.h[k]),
                ]
            })
            .collect();
        let mut t = Vec::with_capacity(s.time.len());
        for (i, &b) in s.time.iter().enumerate() {
            let w = mix * end.time[i];
            let proj = if j + 1 == STAGES && !s.active_head(i) {
                E::zero()
            } else {
                b
            };
            let k = if s.reciprocals {
                E::zero()
            } else {
                let k = omega * coins[4 + i];
                target += k * el(a.s[i]);
                k
            };
            // The bias 2^23 cancels 256*32768 from the signed A code.
            t.push([
                d * b,
                output * proj,
                w,
                if a.q.is_empty() {
                    E::zero()
                } else {
                    w * r * el(a.q[i] << 8)
                },
                input.map_or(E::zero(), |v| coins[3] * v.tags[i]),
                k,
            ]);
        }
        (Self { c, t, wires: vec![] }, target)
    }
    fn message(&self, a: &Step) -> [E; 3] {
        let mut out = [E::zero(); 3];
        if self.c.len() > 1 {
            let mut source = a.triples();
            for (k, t) in self.t.iter().enumerate() {
                for (i, c) in self.c.chunks_exact(2).enumerate() {
                    let third = sample(c[0], c[1]);
                    let off = k * self.c.len() + 2 * i;
                    let (p, q) = if self.wires.is_empty() {
                        (source.next().unwrap(), source.next().unwrap())
                    } else {
                        (self.wires[off], self.wires[off + 1])
                    };
                    out[0] += instance(p, &c[0], t);
                    out[1] += instance(sample(p, q), &third, t);
                }
            }
        } else {
            for (w, t) in self.wires.chunks_exact(2).zip(self.t.chunks_exact(2)) {
                let x = sample(w[0], w[1]);
                let y = sample(t[0], t[1]);
                out[0] += instance(w[0], &self.c[0], &t[0]);
                out[1] += instance(x, &self.c[0], &y);
                out[2] += instance(sample(w[1], x), &self.c[0], &sample(t[1], y));
            }
        }
        out
    }
    fn advance(&mut self, a: &Step, p: E) {
        if self.wires.is_empty() {
            if !a.words.is_empty() {
                let mut source = a.triples();
                self.wires = (0..a.plane(0).len() / 2)
                    .map(|_| line(source.next().unwrap(), source.next().unwrap(), p))
                    .collect();
            }
        } else {
            let n = self.wires.len() / 2;
            for j in 0..n {
                self.wires[j] = line(self.wires[2 * j], self.wires[2 * j + 1], p)
            }
            self.wires.truncate(n);
        }
        self.bind_coefficients(p);
    }
    fn bind_coefficients(&mut self, p: E) {
        fn contract<const M: usize>(axis: &mut Vec<[E; M]>, p: E) {
            let n = axis.len() / 2;
            for j in 0..n {
                axis[j] = line(axis[2 * j], axis[2 * j + 1], p);
            }
            axis.truncate(n);
        }
        if self.c.len() > 1 {
            contract(&mut self.c, p)
        } else {
            contract(&mut self.t, p)
        }
    }
}

fn read_at<T: Copy + Into<i64>>(table: &[T], c: &[E], t: &[E]) -> E {
    table.chunks_exact(K).zip(t).fold(E::zero(), |v, (row, &w)| {
        v + w * row
            .iter()
            .zip(c)
            .fold(E::zero(), |a, (&x, &p)| a + el(x.into()) * p)
    })
}
impl State {
    fn check(
        &self,
        ch: &mut impl ShiftChannel,
        anchor: &[u8],
        mut pending: Option<RowCheck>,
    ) -> Result<(Vec<E>, Vec<E>, Option<SlotPoint>)> {
        if self.norm_rows != pending.is_some()
            || self.selected != pending.as_ref().is_some_and(|r| r.address.is_some())
        {
            return Err("missing or unexpected row claims".into());
        }
        let start = Instant::now();
        public_bytes(ch, site(0, 0), anchor)?;
        let z = match ShiftWork::read()? {
            Some(w) if w.joint => pending.as_ref().and_then(|r| r.high.early_shifts)
                .ok_or("missing early residual shift")?[0],
            w => {
                if let Some(job) = w {
                    job.charge(ch, "residual", 4 * STAGES * (1 << self.bits))?;
                }
                ext_challenge(ch, site(0, 1))?
            }
        };
        let mut acc = E::one();
        let mut ends = vec![];
        let width = if self.packed {
            16
        } else if self.grouped {
            4
        } else {
            1
        };
        let mut routes = Vec::with_capacity(STAGES);
        while routes.len() < STAGES {
            let pos = routes.len();
            let len = if pos == 0 && self.reciprocals && one_stage_product() {
                STAGES
            } else {
                1usize << (STAGES - pos).min(width).ilog2()
            };
            let group = ends.len();
            let (e, x) = product(
                ch,
                group,
                self.bits,
                &self.layers[pos..pos + len],
                z,
                self.weighted(),
            )?;
            acc *= x;
            routes.extend((0..len).map(|i| (group, i)));
            ends.push(e);
        }
        let mut digits = if self.counted {
            let mut reads = std::mem::take(&mut pending.as_mut().ok_or("missing count claims")?.counts);
            let prover = self.private.is_some();
            if prover != self.count_words.is_some() {
                return Err("missing count witness".into());
            }
            reads.push(CountRead::reduce(
                ch,
                3100,
                &self.hist,
                false,
                4 * STAGES * (1 << self.bits),
                z,
                acc,
                prover,
            )?);
            Some(CountCheck::begin(
                ch,
                reads,
                self.count_words.as_deref().map(Vec::as_slice),
                self.bits,
                self.late,
            )?)
        } else {
            None
        };
        if !self.counted && acc != eval_hist(&self.hist, z) {
            return Err("range histogram mismatch".into());
        }
        columns::footprint("state_tree", 0);
        let tree_ns = start.elapsed().as_nanos();
        let base = 3000;
        let weight = ext_challenge(ch, site(base, 0))?;
        let mut goal = weight * self.stamp + digits.as_ref().map_or(E::zero(), CountCheck::goal);
        let mut forms = Vec::with_capacity(STAGES);
        let mut high = if self.slots.is_some() {
            std::mem::take(&mut pending.as_mut().ok_or("missing high reads")?.high)
        } else {
            SlotReads::default()
        };
        let mut terms = vec![];
        let mut common = E::zero();
        let mut copy_rows = vec![];
        let mut scale_weight = vec![];
        for j in 0..STAGES {
            let (group, i) = routes[j];
            let e = &ends[group];
            let n = if self.reciprocals { 4 } else { 4 + self.bits - 10 };
            let mut coins = ext_challenges::<E, _>(ch, site(base, j + 1), n)?;
            if self.reciprocals {
                // The former energy coin is independent of the range
                // weight. Use it as the stage side of the copy test.
                copy_rows.push(coins[2]);
            } else {
                let eq = sc::equality(&coins[4..]);
                coins.truncate(4);
                coins.extend(eq);
            }
            // One shifted read per tree. Only the stage coefficients
            // depend on the new high coordinates (F0758).
            if i == 0 {
                common = coins[0];
                goal += common * (z - e.claim);
            }
            let k = common * e.stages[i];
            if self.reciprocals {
                scale_weight.push(k * e.plane[3] * el(256));
            }
            if let Some(table) = &self.slots {
                if i == 0 {
                    terms.push(SlotTerm::new(&e.time));
                }
                for p in 0..2 {
                    terms
                        .last_mut()
                        .unwrap()
                        .add(table, 2 * j + p, 0, k * e.plane[p], &e.col);
                }
            }
            let (a, s) = Forms::from(self, j, e, k, weight, &coins);
            goal += s;
            forms.push(a)
        }
        let prover = self.private.is_some();
        let mut u = vec![];
        if let Some(table) = &self.slots {
            if self.reciprocals {
                let row = pending.as_mut().ok_or("missing reciprocal rows")?;
                goal += row.copy_scales(ch, table, copy_rows, &mut terms)?;
            }
            goal += high.early(ch, table, terms)?;
        }
        if let Some(row) = &mut pending {
            goal += row.start(ch)?;
            if self.reciprocals {
                row.squares(&mut forms);
            }
        }
        if self.cover.is_some() != cover::folded() {
            return Err("missing cover reduction".into());
        }
        let mut proof = self.cover.as_ref().map(|r| r.begin(self, ch, &mut goal)).transpose()?;
        let start_window = Instant::now();
        let mut windows: Vec<_> = if prover && self.grouped {
            forms
                .par_iter()
                .zip(&self.layers)
                .map(|(a, s)| a.window(s))
                .collect()
        } else {
            vec![]
        };
        let project_ns = start_window.elapsed().as_nanos();
        for k in 0..self.bits {
            let mut msgs = if !windows.is_empty() {
                windows
                    .iter()
                    .map(EnergyWindow::message)
                    .fold([E::zero(); 3], plus)
            } else if prover {
                forms
                    .par_iter()
                    .zip(self.layers.par_iter())
                    .map(|(a, s)| a.message(s))
                    .reduce(|| [E::zero(); 3], plus)
            } else {
                [E::zero(); 3]
            };
            if let Some(r) = &proof {
                if prover {
                    msgs = plus(msgs, r.message(&forms));
                }
            }
            let [a, b, c, d] = digits.as_mut().map_or([E::zero(); 4], CountCheck::message);
            if let Some(row) = &pending {
                row.add_message(&mut msgs, k, goal - a - b);
            }
            msgs = plus(msgs, [a, c, d]);
            let n = if k < 10 && pending.is_none() { 2 } else { 3 };
            let p = sc::round(ch, base + 1, k, &mut msgs[..n], &mut goal)?;
            if let Some(r) = &mut proof {
                r.step(p);
            }
            if let Some(cnt) = &mut digits {
                cnt.step(p);
            }
            if let Some(row) = &mut pending {
                row.step(p);
            }
            u.push(p);
            if windows.is_empty() {
                forms
                    .par_iter_mut()
                    .zip(&self.layers)
                    .for_each(|(a, s)| a.advance(s, p));
            } else {
                forms.par_iter_mut().for_each(|a| a.bind_coefficients(p));
                if k == 2 {
                    let reload = Instant::now();
                    let eq = sc::equality(&u).into_iter().map(coordinates).collect::<Vec<_>>();
                    forms
                        .par_iter_mut()
                        .zip(&self.layers)
                        .for_each(|(a, s)| a.restore(s, &eq));
                    windows.clear();
                    if std::env::var_os("AKITA_PHASES").is_some() {
                        eprintln!(
                            "state window {} reload {}",
                            project_ns,
                            reload.elapsed().as_nanos()
                        );
                        columns::footprint("state_restore", k);
                    }
                } else {
                    for a in &mut windows {
                        a.bind(p);
                    }
                }
            }
        }
        let c = sc::equality(&u[..10]);
        let time = sc::equality(&u[10..]);
        let mut value = vec![E::zero(); GROUP];
        let corrections = if let Some(table) = &self.slots {
            high.terminal(ch, table, 0..BASE_QA, &c, &time)?
                .chunks_exact(2)
                .map(|v| [v[0], v[1], E::zero()])
                .collect()
        } else {
            self.layers
                .iter()
                .map(|s| {
                    [
                        s.corrections(0, &c, &time),
                        s.corrections(1, &c, &time),
                        E::zero(),
                    ]
                })
                .collect::<Vec<_>>()
        };
        if prover {
            for ((v, f), corr) in value.chunks_exact_mut(3).zip(&forms).zip(&corrections) {
                for i in 0..3 {
                    v[i] = f.wires[0][i] - corr[i]
                }
            }
        }
        if let Some(row) = &pending {
            row.append(&mut value, &c, &time);
        }
        let end = value.len();
        if let Some(cnt) = &digits {
            cnt.append(&mut value);
        }
        exchange_extension_group::<F, E, _>(ch, site(base + 2, 0), &mut value)?;
        if let Some(cnt) = &digits {
            goal -= cnt.close(&u, &value[end..]);
        }
        if let Some(row) = &pending {
            goal -= row.close(&value[GROUP..end], &c, &time);
        }
        if let Some(r) = proof {
            goal -= r.close(
                value[0] + corrections[0][0],
                value[GROUP - 2] + corrections[STAGES - 1][1],
            );
        }
        match &self.embed {
            Embedding::Public(rows) if value[0] != read_at(rows, &c, &time) => {
                return Err("residual input not tied to embedding".into());
            }
            Embedding::Pending => return Err("missing input projection".into()),
            _ => (),
        }
        if !self.head.is_empty()
            && value[GROUP - 2] + corrections[STAGES - 1][1] != read_at(&self.head, &c, &time)
        {
            return Err("residual output not tied to cover".into());
        }
        for (j, ((v, f), corr)) in value[..GROUP]
            .chunks_exact(3)
            .zip(&forms)
            .zip(&corrections)
            .enumerate()
        {
            let x = std::array::from_fn(|i| v[i] + corr[i]);
            let mut t = f.t[0];
            if self.reciprocals {
                t[3] = E::zero();
                scale_weight[j] *= f.c[0][5] * x[0];
            }
            goal -= instance(x, &f.c[0], &t);
        }
        if self.reciprocals {
            let table = self.slots.as_ref().ok_or("missing reciprocal slots")?;
            high.residual_scales(table, goal, &time, &ends, &scale_weight);
        } else if goal != E::zero() {
            return Err("residual terminal equation".into());
        }
        eprintln!(
            "state trees {} sumcheck {}",
            tree_ns,
            start.elapsed().as_nanos() - tree_ns
        );
        let extra = self.slots.as_ref().map(|t| high.reduce(ch, t)).transpose()?;
        Ok((u, value, extra))
    }
    pub(super) fn prove(
        &mut self,
        dir: &Path,
        anchor: &[u8],
        mut prefix: Openings<Produced>,
    ) -> Result<usize> {
        let prior = if self.norm_rows {
            let q = self.table.take().ok_or("missing shared attention")?;
            Some(q.prove(dir, anchor, self, &mut prefix)?)
        } else {
            None
        };
        let (earlier, key, pending) = prior.unwrap_or((0, [0; 32], None));
        let anchor = if self.norm_rows { &key[..] } else { anchor };
        let mut ch = new_prover_channel(self.tag());
        let (u, values, extra) = self.check(&mut ch, anchor, pending)?;
        let time = Instant::now();
        columns::footprint("state_forms", 0);
        let private = self.private.take().ok_or("missing state witness")?;
        let red = ch.narg_string().to_vec();
        let proof = open_group(
            &self.judge,
            &self.setup,
            private,
            extra,
            u,
            values,
            &self.opening_domain(anchor, &red),
            prefix,
        )?;
        columns::footprint("state_open", 0);
        fs::write(dir.join("state"), &self.side)?;
        fs::write(dir.join("products"), &red)?;
        fs::write(dir.join("state-opening"), &proof)?;
        eprintln!(
            "state opening {} wire {} {} {}",
            time.elapsed().as_nanos(),
            self.side.len(),
            red.len(),
            proof.len()
        );
        let mut length = earlier + self.side.len() + red.len() + proof.len();
        if let Some(qa) = self.table.take() {
            self.layers.clear();
            length += qa.prove(dir, anchor, self, &mut vec![])?.0;
        }
        Ok(length)
    }
    pub(super) fn verify(&self, dir: &Path, anchor: &[u8], mut prefix: Openings<Vec<u8>>) -> Result<()> {
        let red = bounded(&dir.join("products"), 1 << 22)?;
        let proof = bounded(&dir.join("state-opening"), 1 << 22)?;
        let (key, pending) = if self.norm_rows {
            self.table
                .as_ref()
                .ok_or("missing shared attention")?
                .verify(dir, anchor, self, &mut prefix)?
        } else {
            ([0; 32], None)
        };
        let anchor = if self.norm_rows { &key[..] } else { anchor };
        let mut ch = new_verifier_channel(self.tag(), &red);
        let (u, values, extra) = self.check(&mut ch, anchor, pending)?;
        ch.check_eof()?;
        verify_group(
            &self.judge,
            &self.setup,
            &self.com,
            self.slots.as_ref().zip(extra).map(|(s, x)| (s.com.as_slice(), x)),
            u,
            values,
            &self.opening_domain(anchor, &red),
            &proof,
            prefix,
        )?;
        if self.batch.is_some() {
            eprintln!("verified 448 attention heads at one Akita point");
        }
        eprintln!("verified {} normalized states at one point", STAGES);
        if !self.norm_rows {
            if let Some(qa) = &self.table {
                qa.verify(dir, anchor, self, &mut vec![])?;
            }
        }
        Ok(())
    }
}

fn open_group(
    judge: &AkitaCommitmentScheme<Coef>,
    setup: &Material,
    private: Secret,
    extra: Option<SlotPoint>,
    u: Vec<E>,
    values: Vec<E>,
    domain: &[u8; 32],
    mut prefix: Openings<Produced>,
) -> Result<Vec<u8>> {
    let Secret { backend, group, high } = private;
    let mut claims = vec![];
    let mut private = vec![];
    match (high, extra) {
        (Some(g), Some(point)) => place_high(&mut prefix, (g, point)),
        (None, None) => (),
        _ => return Err("missing high opening".into()),
    }
    for (source, (x, y)) in prefix {
        claims.push(PolynomialGroupClaims::new(x, y, source.committed_group)?);
        private.push(source.private_handle);
    }
    claims.push(PolynomialGroupClaims::new(u, values, group.committed_group)?);
    private.push(group.private_handle);
    let selected = SelectedProverOpeningData::from_committed_claims::<Coef>(
        OpeningClaims::from_groups(claims)?,
        private,
        judge.schedules(),
    )?;
    let proof = judge.batched_prove(setup.prover()?, selected, &backend, domain, BasisMode::Lagrange)?;
    Ok(proof)
}
fn verify_group<'a>(
    judge: &AkitaCommitmentScheme<Coef>,
    setup: &Material,
    com: &'a [u8],
    extra: Option<(&'a [u8], SlotPoint)>,
    u: Vec<E>,
    values: Vec<E>,
    domain: &[u8; 32],
    proof: &[u8],
    mut prefix: Openings<Vec<u8>>,
) -> Result<()> {
    let row = judge.schedules().rows().next().ok_or("state plan")?;
    if let Some((g, q)) = extra {
        place_high(&mut prefix, (g.to_vec(), q));
    }
    prefix.push((com.to_vec(), (u, values)));
    let p = row.profiles();
    if prefix.len() != p.precommitteds.len() + 1 {
        return Err("incomplete grouped opening".into());
    }
    let groups = prefix
        .iter()
        .zip(p.precommitteds.iter().chain([&p.final_group]))
        .map(|((bytes, _), &profile)| parse(profile, bytes))
        .collect::<Result<Vec<_>>>()?;
    let verifier = judge.verifier(setup.verifier(judge)?)?;
    let check = |points: &[SlotPoint], groups: &[CommittedGroup<F>]| -> Result<()> {
        let mut claims = Vec::new();
        for ((x, y), g) in points.iter().zip(groups) {
            claims.push(PolynomialGroupClaims::new(x.as_slice(), y.clone(), g)?);
        }
        let statement = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(claims)?)?;
        verifier.batched_verify(
            proof,
            domain,
            statement,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        )?;
        Ok(())
    };
    let mut points: Vec<_> = prefix.into_iter().map(|(_, p)| p).collect();
    check(&points, &groups)?;
    // Hold all arithmetic transcripts fixed and perturb each local
    // claim at the PCS boundary itself.
    if points.len() >= 3 && std::env::var_os("AKITA_CHECK_ORDER").is_some() {
        for j in 0..points.len() {
            points[j].0[0] += E::one();
            if check(&points, &groups).is_ok() {
                return Err("unbound group point".into());
            }
            points[j].0[0] -= E::one();
            points[j].1[0] += E::one();
            if check(&points, &groups).is_ok() {
                return Err("unbound group evaluation".into());
            }
            points[j].1[0] -= E::one();
            let k = (j + 1) % points.len();
            points.swap(j, k);
            if check(&points, &groups).is_ok() {
                return Err("unbound group order".into());
            }
            points.swap(j, k);
        }
        check(&points, &groups)?;
        eprintln!(
            "rejected point, evaluation and order for each of {} groups",
            points.len()
        );
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn residual_views() -> Result<()> {
    // The centered low word may change sign even when the corrected
    // value does not. Include both extreme high parts and an empty row.
    let mut a = Step::new(&vec![0; K * 4], 0)?;
    a.g = (0..K)
        .map(|k| if k % 2 == 0 { 211_057 } else { -193_913 })
        .collect();
    let x = (0..3 * K)
        .map(|i| {
            if i / K == 1 {
                return 0;
            }
            [-8355840, 8355839, -32769, 32768, -32768, 32767, 1, 0, -1][i % 9]
        })
        .collect::<Vec<i64>>();
    let mut hist = vec![0; B];
    a.generate(&x, &mut hist, &mut Vec::new(), false, false)?;
    let mut leaves = vec![0; 4 * x.len()];
    fill_words(&a, &mut leaves);
    let mut expected = vec![];
    for (i, &v) in x.iter().enumerate() {
        let raw = v * a.q[i / K] * a.g[i % K] + (1 << 23);
        let row = [v, raw >> 24, ((raw >> 8) & 65535) - H];
        for j in 0..3 {
            assert_eq!(a.plane(j)[i], row[j] as i16);
            assert_eq!(leaves[4 * i + j], (row[j] + H).rem_euclid(65536) as u16);
        }
        assert_eq!(leaves[4 * i + 3], (raw.rem_euclid(256) * 256) as u16);
        expected.push(row.map(el));
    }
    assert!(a.triples().eq(expected.iter().copied()));
    assert!(a.high.iter().all(|h| !h.is_empty()));
    let r = E::new(scalar(181), scalar(-233));
    let t = [r, E::zero(), E::one() - r];
    for j in 0..2 {
        assert_eq!(
            a.projection(j, &t),
            (0..K)
                .map(|c| { (0..t.len()).fold(E::zero(), |s, i| s + t[i] * expected[i * K + c][j]) })
                .collect::<Vec<_>>()
        );
    }
    let mut direct = Forms {
        c: vec![[r; 7]; K],
        t: t.iter().map(|&w| [w; 6]).collect(),
        wires: expected,
    };
    let mut from_words = Forms {
        c: direct.c.clone(),
        t: direct.t.clone(),
        wires: vec![],
    };
    assert_eq!(direct.message(&a), from_words.message(&a));
    direct.advance(&a, r);
    from_words.advance(&a, r);
    assert_eq!(direct.wires, from_words.wires);
    let e = |i: usize| E::new(scalar(i as i64 * 19 - 37), scalar(29 - i as i64 * 47));
    let mut control = Forms {
        c: (0..K).map(|j| std::array::from_fn(|k| e(j * 7 + k))).collect(),
        t: (0..3)
            .map(|j| std::array::from_fn(|k| e(971 + j * 6 + k)))
            .collect(),
        wires: vec![],
    };
    let mut early = Forms {
        c: control.c.clone(),
        t: control.t.clone(),
        wires: vec![],
    };
    let mut window = early.window(&a);
    let pt = [E::one(), E::zero(), r];
    for (k, &p) in pt.iter().enumerate() {
        assert_eq!(window.message(), control.message(&a));
        control.advance(&a, p);
        early.bind_coefficients(p);
        if k < 2 {
            window.bind(p)
        }
    }
    let w = sc::equality(&pt).into_iter().map(coordinates).collect::<Vec<_>>();
    early.restore(&a, &w);
    assert_eq!(early.wires, control.wires);
    assert_eq!(early.message(&a), control.message(&a));
    Ok(())
}

#[cfg(test)]
#[test]
fn grouped_product_reads() -> Result<()> {
    let tag = b"grouped/products/check";
    let z = E::new(scalar(331), scalar(116));
    for n in 2..=15usize {
        let words = (0..1usize << n).map(|i| (i * 57 + 93) as u16).collect::<Vec<_>>();
        let factors = words.iter().map(|&a| z - el(i64::from(a))).collect::<Vec<_>>();
        let mut writer = new_prover_channel(tag);
        let sent = product_tree(&mut writer, 9, n, z, Some(&words), true)?;
        let bytes = writer.narg_string();
        assert_eq!(bytes.len(), 16 * (n * n + 2));
        let mut reader = new_verifier_channel(tag, bytes);
        assert_eq!(product_tree(&mut reader, 9, n, z, None, true)?, sent);
        reader.check_eof()?;
        let (x, claim, root, children) = sent;
        assert_eq!(root, factors.iter().fold(E::one(), |a, &v| a * v));
        let rest = sc::equality(&x[1..]);
        for i in 0..2 {
            let sub = factors.iter().skip(i).step_by(2).copied().collect::<Vec<_>>();
            assert_eq!(children[i], dot(&rest, &sub));
        }
        let low = sc::equality(&x[..n - 2]);
        let high = sc::equality(&x[n - 2..]);
        let expected = words
            .chunks_exact(low.len())
            .zip(high)
            .fold(E::zero(), |s, (chunk, w)| {
                s + w * chunk
                    .iter()
                    .zip(&low)
                    .fold(E::zero(), |a, (&v, &u)| a + el(i64::from(v)) * u)
            });
        assert_eq!(z - claim, expected);
    }
    Ok(())
}

// Rebuild state messages from the p54 trace. There is no old opening
// whose failure could explain rejection of the inconsistent projection.
#[cfg(test)]
#[test]
#[ignore = "run alone with the p54 raw hints and both catalogs"]
fn input_binding() -> Result<()> {
    columns::pick(false, "")?;
    let mut hints = fs::read("hints")?;
    let dense = hints[..54 * K * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b))
        .collect::<Vec<_>>();
    let mut s = State::begin(
        Mode::Six,
        &fs::read("model")?,
        &fs::read("request")?,
        &mut hints,
        Path::new("."),
        true,
        None,
        None,
    )?
    .ok_or("need AKITA_STATE=1")?;
    assert!(s.linked() && s.rows == 54 && hints.len() == 17 * 4);
    // Discard the other group in this isolated residual check.
    s.table = None;
    let mut ch = new_prover_channel(b"test/first-residual");
    let a = ext_challenges::<E, _>(&mut ch, site(2, 0), 36 + N_OPS)?;
    let h = sc::equality(&a[..10]);
    let live = ext_challenges::<E, _>(&mut ch, site(2, 1), s.rows)?;
    let expected = read_at(&dense, &h, &live);
    assert_eq!(s.input_claim(&mut ch, &h, &live)?, expected);
    assert!(s.input_claim(&mut ch, &h, &live).is_err());
    let mut retained = hold::Retained::default();
    s.initial(
        &mut ch,
        &sc::equality(&a[10..20]),
        &sc::equality(&a[20..26]),
        &a[36..],
    )?;
    for j in 0..STAGES {
        s.projected(j, &mut retained)?;
    }
    s.lift(&mut ch, &a[26..36], &mut [])?;
    let check = |ctx: &State, role: &[u8]| ctx.check(&mut new_prover_channel(ctx.tag()), role, None);
    check(&s, b"control")?;
    let Embedding::Linked(p) = &s.embed else {
        unreachable!()
    };
    assert_eq!(p.tags.len(), 64);
    for (name, delta) in [
        ("wrong value", E::one()),
        ("selected channel", p.tags[1] * p.h[2]),
        ("padded row", p.tags[63] * p.h[7]),
    ] {
        assert_ne!(delta, E::zero());
        if let Embedding::Linked(v) = &mut s.embed {
            v.value = expected + delta;
        }
        let error = check(&s, name.as_bytes()).unwrap_err().to_string();
        eprintln!("{name} rejected by {error}");
        assert_eq!(error, "residual terminal equation");
    }
    s.embed = Embedding::Pending;
    assert_eq!(
        check(&s, b"pending").unwrap_err().to_string(),
        "missing input projection"
    );
    Ok(())
}
