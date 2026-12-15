//! Generate the witness in the immutable registration's coordinates.
//! The direct path keeps at most one score tile. The optional covered
//! path stores scores while selecting representatives or checks a supplied assignment.
use super::*;
use rayon::prelude::*;
use resident::Store;

#[link(name = "MetalPerformanceShaders", kind = "framework")]
extern "C" {}
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn trace_product(
        tiles: *const *const i16,
        x: *const i64,
        y: *mut i64,
        rows: u32,
        width: u32,
        out: u32,
        check: u32,
        stats: *mut u32,
    ) -> i32;
}

const START: usize = 15 * BODY;
const STRIDE: usize = 2 * K;
const ROW: usize = K / 8;

fn tile(store: &Store, index: usize) -> &[i16] {
    let group = store.group(index / TILES).slice();
    let start = ((index % TILES) / 2) * 2 * K * K + (index % 2) * K;
    &group[start..]
}

fn embedding(store: &Store, id: usize) -> &[i16] {
    let start = id % K * STRIDE;
    &tile(store, START + id / K)[start..start + K]
}

struct Products<'a> {
    store: &'a Store,
    audit: bool,
    index: usize,
    raw: usize,
    inner: u64,
    expanded: u64,
}

impl Products<'_> {
    fn run(&mut self, x: &[i64], first: usize, blocks: usize, out: usize) -> Result<Vec<i64>> {
        let width = K * blocks;
        let rows = x.len() / width;
        let n = blocks * out.div_ceil(K);
        let mut ptr = Vec::with_capacity(n);
        for j in 0..n {
            let src = tile(self.store, first + j);
            let height = (out - j / blocks * K).min(K);
            if src.len() < (height - 1) * STRIDE + K {
                return Err("trace tile extent".into());
            }
            ptr.push(src.as_ptr());
        }
        if x.len() != rows * width || rows == 0 || rows > 1024 {
            return Err("trace input shape".into());
        }
        let mut y = vec![0i64; rows * out];
        let mut stats = [0u32; 3];
        // Each tile is an immutable compact registration with stride 2048.
        // The bridge waits for completion and never retains the pointers.
        if unsafe {
            trace_product(
                ptr.as_ptr(),
                x.as_ptr(),
                y.as_mut_ptr(),
                rows as u32,
                width as u32,
                out as u32,
                u32::from(self.audit),
                stats.as_mut_ptr(),
            )
        } != 0
        {
            return Err("trace matrix product".into());
        }
        let [bound, bits, limbs] = stats;
        let terms = (rows * out * width) as u64;
        self.raw += rows * out;
        self.inner += terms;
        self.expanded += terms * u64::from(limbs);
        if std::env::var_os("AKITA_PHASES").is_some() {
            eprintln!(
                "gemm,{},{first},{rows},{width},{out},{bound},{bits},{limbs}",
                self.index
            );
        }
        self.index += 1;
        Ok(y)
    }
}

fn slab() -> Slab {
    let mut words = Vec::<Pack>::with_capacity((1 << (VARS - 3)) + 16384);
    let start = words.as_ptr().align_offset(16384);
    // Three is invertible modulo the Metal page size.
    assert!(start < 16384);
    words.resize((1 << (VARS - 3)) + start, Pack::new(&[0; 8]));
    Slab(words, start)
}

fn rows_mut(s: &mut Slab) -> &mut [[Pack; ROW]] {
    s.0[s.1..].as_chunks_mut::<ROW>().0
}

#[inline(always)]
fn pack(v: [u8; 8]) -> Pack {
    Pack([
        v[0] | (v[1] << 3) | (v[2] << 6),
        (v[2] >> 2) | (v[3] << 1) | (v[4] << 4) | (v[5] << 7),
        (v[5] >> 1) | (v[6] << 2) | (v[7] << 5),
    ])
}

// A 10- or 16-bit rounding bias touches only the top bit. It never
// changes the three or five lower octal limbs.
struct Low<'a> {
    tables: &'a mut [Slab],
    used: usize,
}
impl Low<'_> {
    fn write<'a>(&mut self, n: usize, limbs: usize, read: impl Fn(usize) -> &'a [i64] + Sync) -> Result<()> {
        let mut plane = 0;
        while plane < n * limbs {
            let start = self.used % PLANES;
            let count = (n * limbs - plane).min(PLANES - start);
            let t = self
                .tables
                .get_mut(self.used / PLANES)
                .ok_or("low trace capacity")?;
            rows_mut(t)[start..start + count]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, dst)| {
                    let index = plane + i;
                    let data = read(index / limbs);
                    let shift = (index % limbs) * 3;
                    for (dst, src) in dst.iter_mut().zip(data.as_chunks::<8>().0) {
                        *dst = pack(src.map(|v| ((v >> shift) & 7) as u8));
                    }
                });
            self.used += count;
            plane += count;
        }
        Ok(())
    }
}

const BASE: [i64; 10] = [0, 2, 4, 7, 11, 36, 46, 59, 82, 4096];
const WIDTH: [i64; 10] = [1, 1, 2, 3, 24, 9, 12, 22, 0, 0];
const CORR: [i64; 10] = [0, 1, 2, 3, 4, 3, 2, 1, 0, 0];

#[inline(always)]
fn gate(g: i64, u: i64) -> [u8; 19] {
    let s = i64::from(g < 0);
    let m = g.abs();
    let k = match m {
        0..=1 => 0,
        2..=3 => 1,
        4..=6 => 2,
        7..=10 => 3,
        11..=35 => 4,
        36..=45 => 5,
        46..=58 => 6,
        59..=81 => 7,
        _ if m < 4096 + s => 8,
        _ => 9,
    };
    let r = m - BASE[k] - i64::from(k == 9) * s;
    let a = r & 63;
    let b = if k >= 8 { r >> 6 } else { WIDTH[k] - a };
    let v = u + 524288;
    let local = (1 - s) * (BASE[k] % 16 + a) - CORR[k];
    let biased = local * (u & 63) + 8;
    let z = biased & 15;
    let carry = (biased >> 4) + 64;
    [
        s,
        (k / 2) as i64,
        (k % 2) as i64,
        a,
        a >> 3,
        b,
        b >> 3,
        v,
        v >> 3,
        v >> 6,
        v >> 9,
        v >> 12,
        v >> 15,
        v >> 18,
        z,
        z >> 3,
        carry,
        carry >> 3,
        carry >> 6,
    ]
    .map(|x| (x & 7) as u8)
}

fn initialize(s: &mut Slab) {
    let zero = gate(0, 0);
    for (i, lane) in rows_mut(s)
        .as_chunks_mut::<256>()
        .0
        .iter_mut()
        .take(63)
        .enumerate()
    {
        // Top pairs start with the two high bits for a raw zero.
        lane.fill([pack([zero.get(i % 21).copied().unwrap_or(3); 8]); ROW]);
    }
}

fn block(row: &[i64], cols: usize, c: usize, t: usize) -> &[i64] {
    let start = (t * cols + c) * K;
    &row[start..start + K]
}

struct Layer<'a> {
    qkv: &'a [i64],
    o: &'a [i64],
    gu: &'a [i64],
    down: &'a [i64],
}

impl Layer<'_> {
    fn row(&self, c: usize, t: usize) -> &[i64] {
        match c {
            0..=3 => block(self.qkv, 4, c, t),
            4 => block(self.o, 1, 0, t),
            5..=10 => block(self.gu, 6, c - 5, t),
            _ => block(self.down, 1, 0, t),
        }
    }
    fn fill(&self, s: &mut Slab, layer: usize, panel: usize, tile: usize, n: usize) {
        let table = rows_mut(s);
        let rows = n.saturating_sub(27 * panel).min(27);
        for t in 0..rows {
            let row = 27 * panel + t;
            let addr = layer * rows + t;
            let offset = addr / 256 * 21 * 256 + addr % 256;
            let g = self.row(5 + tile, row);
            let u = self.row(8 + tile, row);
            let top: [&[i64]; 4] = std::array::from_fn(|j| self.row(4 * tile + j, row));
            for (col, group) in g.as_chunks::<8>().0.iter().enumerate() {
                let mut codes = [[0u8; 8]; 21];
                for (j, &gate_input) in group.iter().enumerate() {
                    let i = 8 * col + j;
                    let v = gate((gate_input + 32768) >> 16, (u[i] + 512) >> 10);
                    for k in 0..19 {
                        codes[k][j] = v[k];
                    }
                    let bit = |k: usize| {
                        let shift = if (5..8).contains(&(4 * tile + k)) { 15 } else { 9 };
                        1 - ((top[k][i] >> shift) & 1) as u8
                    };
                    codes[19][j] = bit(0) + 2 * bit(1);
                    codes[20][j] = bit(2) + 2 * bit(3);
                }
                for (k, word) in codes.into_iter().enumerate() {
                    table[offset + 256 * k][col] = pack(word);
                }
            }
        }
    }
}

fn bridge_bytes(bytes: &mut Vec<u8>, data: &[i64]) {
    for &x in data {
        if (-32767..32768).contains(&x) {
            bytes.extend((x as i16).to_le_bytes());
        } else {
            bytes.extend(i16::MIN.to_le_bytes());
            bytes.extend((x as i32).to_le_bytes());
        }
    }
}

fn add(hidden: &mut [i64], raw: &[i64], hints: &mut Vec<u8>) -> Result<()> {
    let mut result = Vec::with_capacity(raw.len());
    for (h, &v) in hidden.iter_mut().zip(raw) {
        let a = checked((v + 512) >> 10, 24)?;
        *h = checked(*h + a, 24)?;
        result.push(a);
    }
    bridge_bytes(hints, &result);
    Ok(())
}

type Witness = (Vec<Arc<Slab>>, Vec<u8>, hold::Retained, Option<residual::Capture>);

pub(super) fn generate(store: &Store, model: &[u8], req: &[u8]) -> Result<Witness> {
    let mut clock = columns::Clock::start();
    let mut retained = hold::Retained::new()?;
    let layout = columns::layout();
    let capacity = layout.positions.next_power_of_two();
    let info = statement(model, req, capacity, true)?;
    let (p, r) = (info[0], info[1]);
    let ids = &info[2..];
    let n = p + r - 1;
    if n > layout.positions || r > layout.replies {
        return Err("trace capacity".into());
    }
    let labels = &ids[p..];
    let audit = match std::env::var("AKITA_TRACE").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("metal") => false,
        Ok("check") => true,
        _ => return Err("invalid AKITA_TRACE".into()),
    };
    let mut ops = Products {
        store,
        audit,
        index: 0,
        raw: 0,
        inner: 0,
        expanded: 0,
    };
    let mut gains = &model[..BODY * 9216];
    let mut tables = &model[BODY * 9216..];
    let final_gain = take(&mut tables, 4, K);
    let trig = take(&mut tables, 1, 2 * capacity * 64);
    let exp = take(&mut tables, 1, 4096);
    let silu = take(&mut tables, 2, 513);
    let mut hidden = Vec::with_capacity(n * K);
    // Keep the original private bridges when dumping a standalone trace.
    let norm_rows = matches!(
        std::env::var("AKITA_QA").as_deref(),
        Ok("rows"
            | "selected"
            | "counts"
            | "slots"
            | "packed"
            | "reciprocals"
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
    );
    let capture = (norm_rows || std::env::var("AKITA_QA").as_deref() == Ok("grouped"))
        && std::env::var("AKITA_STATE").as_deref() == Ok("1")
        && std::env::var("AKITA_ATTN").as_deref() == Ok("metal")
        && std::env::var_os("AKITA_TRACE_DUMP").is_none();
    let mut hints = Vec::with_capacity((2 + (if capture { 4 } else { 12 }) * BODY) * n * K + 4 * r);
    let mut pending = capture
        .then(|| residual::Capture::grouped(model, n, capacity, norm_rows))
        .transpose()?;
    let mut recorded = 0u128;
    for &id in &ids[..n] {
        for &v in embedding(store, id) {
            hidden.push(i64::from(v));
            hints.extend(v.to_le_bytes());
        }
    }
    let input_rows = if columns::certified() {
        hidden.clone()
    } else {
        Vec::new()
    };
    let mut witness: Vec<Slab> = (0..layout.width()).into_par_iter().map(|_| slab()).collect();
    let (d, h) = witness.split_at_mut(layout.d);
    h.par_iter_mut().for_each(initialize);
    let mut low = Low { tables: d, used: 0 };
    clock.step("trace_setup", 0);
    for l in 0..BODY {
        let gi = take(&mut gains, 4, K);
        let gq = take(&mut gains, 4, 128);
        let gk = take(&mut gains, 4, 128);
        let go = take(&mut gains, 4, K);
        let x = norm(&hidden, &gi)?;
        let qkv = ops.run(&x, 15 * l, 1, 4 * K)?;
        retained.save(&x, K)?;
        drop(x);
        let mut y = Vec::with_capacity(4);
        for c in 0..4 {
            let mut z = Vec::with_capacity(n * K);
            for t in 0..n {
                for &v in block(&qkv, 4, c, t) {
                    z.push(checked((v + 512) >> 10, 24)?);
                }
            }
            if pending.is_none() {
                bridge_bytes(&mut hints, &z);
            }
            y.push(z);
        }
        let attention = if let Some(prepared) = &mut pending {
            let start = std::time::Instant::now();
            let out = prepared.step(&y)?;
            recorded += start.elapsed().as_nanos();
            out
        } else {
            attention::replay(&y, &gq, &gk, &trig, &exp)?
        };
        drop(y);
        let o = ops.run(&attention, 15 * l + 4, 2, K)?;
        retained.save(&attention, 2 * K)?;
        drop(attention);
        add(&mut hidden, &o, &mut hints)?;
        let x = norm(&hidden, &go)?;
        let gu = ops.run(&x, 15 * l + 6, 1, 6 * K)?;
        retained.save(&x, K)?;
        drop(x);
        let mut gated = Vec::with_capacity(n * 3 * K);
        for row in gu.as_chunks::<{ 6 * K }>().0 {
            for (&g, &u) in row[..3 * K].iter().zip(&row[3 * K..]) {
                let g = checked((g + 32768) >> 16, 14)?;
                let u = checked((u + 512) >> 10, 20)?;
                let act = silu[(g.clamp(-256, 256) + 256) as usize] + (g - 256).max(0);
                gated.push(checked((act * u + 8) >> 4, 30)?);
            }
        }
        let down = ops.run(&gated, 15 * l + 12, 3, K)?;
        drop(gated);
        add(&mut hidden, &down, &mut hints)?;
        clock.step("trace_layer", l);
        let layer = Layer {
            qkv: &qkv,
            o: &o,
            gu: &gu,
            down: &down,
        };
        for c in 0..12 {
            low.write(n, if (5..8).contains(&c) { 5 } else { 3 }, |i| layer.row(c, i))?;
        }
        h.par_iter_mut()
            .enumerate()
            .for_each(|(i, s)| layer.fill(s, l, i / 3, i % 3, n));
        clock.step("trace_pack", l);
    }
    let x = norm(&hidden[(p - 1) * K..], &final_gain)?;
    let (head_rows, products) = if columns::certified() {
        let known = cover::Known::new(ids, &x, &input_rows)?;
        let mut head = Produce {
            ops: &mut ops,
            low: &mut low,
            hints: &mut hints,
        };
        head.covered(&x, &known, cover::buckets(model)?, ids, &input_rows)?
    } else {
        let mut check_scores =
            (columns::next_only() && std::env::var_os("AKITA_PHASES").is_some()).then(Sha3_256::new);
        let mut wins = Vec::with_capacity(r);
        for (row, &id) in x.as_chunks::<K>().0.iter().zip(labels) {
            let w = embedding(store, id);
            let y: i64 = row.iter().zip(w).map(|(x, &y)| x * i64::from(y)).sum();
            hints.extend(i32::try_from(y)?.to_le_bytes());
            wins.push(y);
        }
        for t in (0..HEAD_TILES).step_by(4) {
            let width = (VOCAB - t * K).min(4 * K);
            let mut gaps = ops.run(&x, START + t, 1, width)?;
            if let Some(hash) = &mut check_scores {
                for &v in &gaps {
                    hash.update(i32::try_from((v + 512) >> 10)?.to_le_bytes());
                }
            }
            gaps.par_chunks_exact_mut(width)
                .enumerate()
                .try_for_each(|(i, row)| {
                    let w = labels[i];
                    let threshold = 1024 * ((wins[i] + 512) >> 10) + 511;
                    for (j, a) in row.iter_mut().enumerate() {
                        let id = t * K + j;
                        if id == w && *a != wins[i] {
                            return Err("trace head diagonal");
                        }
                        *a = threshold - 1024 * i64::from(id < w) - *a;
                        if !(0..1 << 27).contains(a) {
                            return Err("trace label or gap bound");
                        }
                    }
                    Ok(())
                })?;
            if width.is_multiple_of(K) {
                for c in 0..width / K {
                    low.write(r, 9, |i| block(&gaps, width / K, c, i))?;
                }
            } else {
                if width != 384 {
                    return Err("trace final tile".into());
                }
                let mut pad = vec![4 * ((1i64 << 27) - 1) / 7; r * K];
                for (dst, src) in pad
                    .as_chunks_mut::<K>()
                    .0
                    .iter_mut()
                    .zip(gaps.chunks_exact(width))
                {
                    dst[..width].copy_from_slice(src);
                }
                low.write(r, 9, |i| block(&pad, 1, 0, i))?;
            }
        }
        if let Some(hash) = check_scores {
            let digest: String = hash.finalize().iter().map(|x| format!("{x:02x}")).collect();
            eprintln!("next logits {digest}");
        }
        (r, r)
    };
    let extra = if cover::folded() { 9 * (r - head_rows) } else { 0 };
    if low.used != 42 * BODY * n + 9 * HEAD_TILES * head_rows + extra || ops.raw != n * BODY * 12 * K + products * VOCAB
    {
        return Err("trace count".into());
    }
    clock.step("trace_head", 0);
    eprintln!(
        "trace matrices {} raw {} terms {} sliced {} audit {}",
        ops.index, ops.raw, ops.inner, ops.expanded, audit
    );
    if let Some(path) = std::env::var_os("AKITA_TRACE_DUMP") {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(fs::File::create_new(path)?);
        for s in &witness {
            for word in s.iter() {
                f.write_all(&word.0)?;
            }
        }
        f.write_all(&hints)?;
        f.flush()?;
    }
    retained.report();
    if pending.is_some() && std::env::var_os("AKITA_PHASES").is_some() {
        eprintln!(
            "qa forward {BODY} rows {n} recorded {recorded} bridge {}",
            hints.len()
        );
    }
    Ok((
        witness.into_iter().map(Arc::new).collect(),
        hints,
        retained,
        pending,
    ))
}

// A supplied assignment is untrusted. The same integer bound and the same
// terminal projection must hold for locally chosen and supplied owners.
struct Produce<'a, 'b, 'c> {
    ops: &'a mut Products<'b>,
    low: &'a mut Low<'c>,
    hints: &'a mut Vec<u8>,
}

impl Produce<'_, '_, '_> {
    fn covered(
        &mut self,
        x: &[i64],
        known: &cover::Known,
        bins: &[u8],
        ids: &[usize],
        input_rows: &[i64],
    ) -> Result<(usize, usize)> {
        let mut clock = columns::Clock::start();
        let source = std::env::var_os("AKITA_HEAD_ASSIGNMENT");
        let maxima = std::env::var_os("AKITA_HEAD_MAXIMA");
        if maxima.is_some() && source.is_some() {
            return Err("ambiguous head source".into());
        }
        let supplied = source.is_some() || maxima.is_some();
        let mut saved = Vec::new();
        let owners = if let Some(file) = source {
            let mut data = Vec::new();
            fs::File::open(file)?
                .take((2 * cover::R + 1) as u64)
                .read_to_end(&mut data)?;
            data
        } else if let Some(path) = maxima {
            cover::selection::Peaks::from_decode(path)?.choose(x, known)?
        } else {
            let mut top = cover::selection::Peaks::new();
            for t in (0..HEAD_TILES).step_by(4) {
                let width = (VOCAB - t * K).min(4 * K);
                let raw = self.ops.run(x, START + t, 1, width)?;
                saved.push(top.update(known, bins, t * K, &raw, width)?)
            }
            clock.step("head_scores", 0);
            top.choose(x, known)?
        };
        let head = cover::Head::new(&owners, x, known)?;
        let extra = if cover::folded() {
            let begin = self.hints.len();
            cover::Evidence::write(self.hints, &owners, x, known)?;
            let h = cover::Evidence::read(&self.hints[begin..], ids)?;
            if h.head.reps != head.reps || h.head.upper != head.upper {
                return Err("different cover geometry".into());
            }
            Some(h)
        } else {
            self.hints.extend_from_slice(&owners);
            None
        };
        let labels = &ids[cover::PROMPT..];
        let n = head.reps.len();
        let mut query = Vec::new();
        if supplied {
            query.reserve(n * K);
            for &j in &head.reps {
                query.extend_from_slice(&x[j * K..][..K])
            }
        }
        clock.step("head_selection", 0);
        let mut cached = saved.into_iter();
        for t in (0..HEAD_TILES).step_by(4) {
            let width = (VOCAB - t * K).min(4 * K);
            let mut values = if supplied {
                self.ops.run(&query, START + t, 1, width)?
            } else {
                let block = cached.next().ok_or("missing head cache tile")?;
                let mut table = vec![0i64; width * n];
                table
                    .par_chunks_exact_mut(width)
                    .zip(&head.reps)
                    .for_each(|(out, &j)| {
                        for (dest, &v) in out.iter_mut().zip(&block[j * width..][..width]) {
                            *dest = i64::from(v)
                        }
                    });
                table
            };
            values
                .par_chunks_exact_mut(width)
                .zip(&head.reps)
                .try_for_each(|(row, &j)| {
                    for (k, y) in row.iter_mut().enumerate() {
                        let id = t * K + k;
                        *y = if known.known(id) {
                            if extra.is_some() {
                                known.targets[j] + 1024 * i64::from(id >= labels[j]) - *y
                            } else {
                                0
                            }
                        } else {
                            head.upper[j][bins[id] as usize] - *y
                        };
                        if !(0..1 << 27).contains(y) {
                            return Err("head cover bound or gap width");
                        }
                    }
                    Ok(())
                })?;
            if width.is_multiple_of(K) {
                for c in 0..width / K {
                    self.low.write(n, 9, |i| block(&values, width / K, c, i))?
                }
            } else {
                if width != 384 {
                    return Err("cover final tile".into());
                }
                let mut pad = vec![BIAS; n * K];
                for (dst, src) in pad
                    .as_chunks_mut::<K>()
                    .0
                    .iter_mut()
                    .zip(values.chunks_exact(width))
                {
                    dst[..width].copy_from_slice(src)
                }
                self.low.write(n, 9, |i| block(&pad, 1, 0, i))?
            }
        }
        if let Some(h) = extra {
            let gaps = h.exceptions(labels, input_rows, x)?;
            self.low.write(cover::R - n, 9, |i| block(&gaps, 1, 0, i))?;
        }
        clock.step("head_gaps", 0);
        eprintln!(
            "head cover representatives {n} targets {} head products restricted {supplied}",
            cover::R - n
        );
        Ok((n, if supplied { n } else { cover::R }))
    }
}
