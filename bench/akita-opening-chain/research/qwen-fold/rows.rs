//! The input lookup supplies the row challenges for every dense projection.
//! See Akita.SharedRows and Akita.FixedKeys. All tuning stays prover-local.
use super::*;
use std::io::{Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

const TILE: usize = K * K;
struct Source {
    dir: Option<PathBuf>,
    extra: Vec<Vec<u32>>,
    bytes: usize,
}
impl Source {
    fn new() -> Result<Self> {
        let dir = std::env::var_os("AKITA_KEYS").map(PathBuf::from);
        let mut extra = vec![vec![]; SHARDS * TILES];
        let mut bytes = 0;
        if let Some(root) = &dir {
            for l in 0..SHARDS {
                let mut f = fs::File::open(root.join(format!("w{l:02}.mask")))?;
                f.seek(SeekFrom::Start(live(l) as u64))?;
                let mut tail = vec![];
                f.read_to_end(&mut tail)?;
                bytes += tail.len();
                if !tail.len().is_multiple_of(4) {
                    return Err("mask tail".into());
                }
                let mut last = None;
                for &v in tail.as_chunks::<4>().0 {
                    let p = u32::from_le_bytes(v);
                    let i = (p & 0xffffff) as usize;
                    let h = v[3] as i8;
                    if i >= live(l) || h == 0 || !(-8..=8).contains(&h) || last.is_some_and(|k| k >= i) {
                        return Err("weight exception".into());
                    }
                    last = Some(i);
                    extra[l * TILES + i / TILE].push(p)
                }
            }
        }
        Ok(Self { dir, extra, bytes })
    }

    // Load each real tile exactly once per request. Selected tiles are
    // first read by the input proof and carried into the fixed handle.
    fn tile(&mut self, id: usize, a: &[E], lut: &[E], keep: bool) -> Result<(Vec<i16>, Vec<E>)> {
        let (l, t) = (id / TILES, id % TILES);
        let n = live(l).saturating_sub(t * TILE).min(TILE);
        if n == 0 {
            return Ok((vec![], vec![E::zero(); K]));
        }
        let mut out = vec![E::zero(); K];
        if let Some(root) = &self.dir {
            let mut f = fs::File::open(root.join(format!("w{l:02}.mask")))?;
            f.seek(SeekFrom::Start((t * TILE) as u64))?;
            let mut raw = vec![0; n];
            f.read_exact(&mut raw)?;
            self.bytes += n;
            let mut w = if keep { vec![0; n] } else { vec![] };
            let mut sum = vec![[E::zero(); 8]; K];
            for (b, chunk) in raw.as_chunks::<{ 8 * K }>().0.iter().enumerate() {
                for (c, m) in chunk.as_chunks::<8>().0.iter().enumerate() {
                    if !a.is_empty() {
                        for (v, &k) in sum[c].iter_mut().zip(m) {
                            *v += lut[256 * b + k as usize]
                        }
                    }
                    if keep {
                        // Transpose the 8 by 8 bit square back to signed bytes.
                        let mut x = u64::from_le_bytes(*m);
                        for (shift, mask) in [
                            (7, 0x00aa00aa00aa00aa),
                            (14, 0x0000cccc0000cccc),
                            (28, 0x00000000f0f0f0f0),
                        ] {
                            let y = (x ^ (x >> shift)) & mask;
                            x ^= y ^ (y << shift)
                        }
                        for (r, v) in x.to_le_bytes().into_iter().enumerate() {
                            w[(b * 8 + r) * K + c] = i16::from(v as i8)
                        }
                    }
                }
            }
            if !a.is_empty() {
                for (y, b) in out.iter_mut().zip(sum) {
                    *y = -b[7];
                    for &x in b[..7].iter().rev() {
                        *y = *y + *y + x
                    }
                }
            }
            for &v in &self.extra[id] {
                let i = (v as usize) % TILE;
                let change = 256 * i16::from((v >> 24) as i8);
                if keep {
                    w[i] += change
                }
                if !a.is_empty() {
                    out[i % K] += a[i / K] * ext(scalar(i64::from(change)))
                }
            }
            if w.iter().any(|x| !(-2048..2048).contains(x)) {
                return Err("restored weight range".into());
            }
            Ok((w, out))
        } else {
            let mut f = fs::File::open(format!("w{l:02}.i16"))?;
            f.seek(SeekFrom::Start((t * TILE * 2) as u64))?;
            let mut raw = vec![0; 2 * n];
            f.read_exact(&mut raw)?;
            self.bytes += 2 * n;
            let w: Vec<_> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes)
                .collect();
            if w.iter().any(|x| !(-2048..2048).contains(x)) {
                return Err("weight range".into());
            }
            if !a.is_empty() {
                project(&w, a, &mut out)
            }
            Ok((w, out))
        }
    }
}

fn project(w: &[i16], a: &[E], out: &mut [E]) {
    for (r, &x) in w.as_chunks::<K>().0.iter().zip(a) {
        for (z, &y) in out.iter_mut().zip(r) {
            *z += x * ext(scalar(i64::from(y)))
        }
    }
}

fn subsets(a: &[E]) -> Vec<E> {
    let mut v = vec![E::zero(); 256 * K / 8];
    for (t, group) in v.as_chunks_mut::<256>().0.iter_mut().zip(a.as_chunks::<8>().0) {
        for (j, &x) in group.iter().enumerate() {
            let h = 1 << j;
            for i in 0..h {
                t[h + i] = t[i] + x
            }
        }
    }
    v
}

pub(super) struct First {
    pub(super) r: Vec<E>,
    pub(super) claim: E,
    pub(super) h: Vec<E>,
    pub(super) ids: Vec<usize>,
    pub(super) tags: Vec<E>,
    pub(super) rows: Vec<E>,
}
impl First {
    pub(super) fn bind(&self, xp: &mut [E], a: &[E], tag: E) {
        for (&id, &s) in self.ids.iter().zip(&self.tags) {
            let start = (BODY * TILES + id / K) * K;
            let m = tag * s * a[id % K];
            for (x, &y) in xp[start..].iter_mut().zip(&self.h) {
                *x += m * y
            }
        }
    }
}

pub(super) fn load(retain: &mut dyn FnMut(usize, Vec<i16>) -> Result<()>) -> Result<()> {
    let mut src = Source::new()?;
    for l in 0..SHARDS {
        let mut w = Vec::with_capacity(live(l).next_multiple_of(TILE));
        for t in 0..TILES {
            w.extend(src.tile(l * TILES + t, &[], &[], true)?.0)
        }
        retain(l, w)?
    }
    eprintln!("resident load bytes {} input shards {SHARDS}", src.bytes);
    Ok(())
}

// Each entry is keyed by its actual prefix for this pair only. The
// per-client row tags and hidden-coordinate weights must never be shared.
type Projected = (Vec<E>, Vec<E>);
struct Running {
    prefix: Vec<E>,
    values: Arc<Vec<E>>,
}
type Joint = (Vec<E>, Mutex<Running>);
pub(super) struct Shared {
    compact: bool,
    selected: Vec<OnceLock<Projected>>,
    rows: OnceLock<std::result::Result<Joint, String>>,
}
impl Shared {
    pub(super) fn new(compact: bool) -> Self {
        Self {
            compact,
            selected: (0..HEAD_TILES).map(|_| OnceLock::new()).collect(),
            rows: OnceLock::new(),
        }
    }
    // Both clients release the old slice before exchanging their
    // next digest. The first to arrive here after that exchange
    // folds it in place. The other only takes a new shared reference.
    pub(super) fn at(&self, u: &[E]) -> Result<Arc<Vec<E>>> {
        let (_, state) = self
            .rows
            .get()
            .and_then(|x| x.as_ref().ok())
            .ok_or("missing row projection")?;
        let mut w = state.lock().unwrap();
        if w.prefix.len() + 1 == u.len() && u.starts_with(&w.prefix) {
            let p = u[u.len() - 1];
            let v = Arc::get_mut(&mut w.values).ok_or("row projection still in use")?;
            fold(v, p);
            if self.compact && u.len() == 10 {
                columns::prune(v, 1);
            }
            w.prefix.push(p);
            if u.len() == 14 {
                eprintln!(
                    "pair shared 14 in-place weight folds, {} terminal values",
                    w.values.len()
                );
            }
        }
        if w.prefix != u {
            return Err("weight prefix mismatch".into());
        }
        Ok(w.values.clone())
    }
}
fn fill(store: &resident::Store, r: &[E], m: usize, tables: &[(usize, &[E])]) -> Result<Vec<E>> {
    let mut skip = [0u16; SHARDS];
    for &(id, _) in tables {
        skip[id / TILES] |= 1 << (id % TILES);
    }
    let mut rows = store.project(&sc::equality(r), &skip)?;
    let high = sc::equality(&r[m..]);
    for &(id, tile) in tables {
        let out = &mut rows[id * K..(id + 1) * K];
        for (p, &x) in tile.as_chunks::<K>().0.iter().zip(&high) {
            for (v, &u) in out.iter_mut().zip(p) {
                *v += x * u
            }
        }
    }
    Ok(rows)
}

// Before the split only selected B-row blocks can have nonzero ID
// selectors. After the split recompute the *whole* projected tile,
// including the siblings that start mixing with these blocks.
pub(super) fn first(
    ch: &mut impl ProofChannel,
    ids: &[usize],
    hidden: &[i64],
    mut witness: Option<&mut Raw<'_>>,
    link: Option<&mut residual::State>,
) -> Result<First> {
    let h = sc::equality(&ext_challenges::<E, _>(ch, site(4, 0), 10)?);
    let tags = ext_challenges::<E, _>(ch, site(4, 1), ids.len())?;
    let mut claim = if let Some(input) = link {
        input.input_claim(ch, &h, &tags)?
    } else {
        dot(&weighted(hidden, &tags, K), &h)
    };
    let mut r = vec![];
    let mut rows = vec![];
    let mut s = vec![];
    let mut v = vec![];
    let mut partial = vec![];
    let mut cache = std::collections::BTreeMap::new();
    let mut source = None;
    let mut m = 7;
    let shared = witness.as_ref().and_then(|raw| raw.shared);
    let resident = witness
        .as_ref()
        .and_then(|w| w.cache)
        .and_then(|c| c.resident.as_ref());
    if let Some(raw) = witness.as_mut() {
        if let Ok(x) = std::env::var("AKITA_ROW_SPLIT") {
            m = x.parse::<usize>()?
        }
        if m > 10 || (shared.is_some() && m == 10) {
            return Err("row split".into());
        }
        let b = 1 << m;
        // A warm resident request never constructs a file-backed Source,
        // even for the sparse exception trailer of the bit masks.
        if resident.is_none() {
            source = Some(Source::new()?);
        } else if !raw.ready {
            load(raw.retain)?;
        } else {
            eprintln!("resident load bytes 0 new weight commitments 0");
        }
        let tiles: Vec<_> = ids
            .iter()
            .map(|i| i / K)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let blocks = ids.iter().map(|i| i / b).collect::<BTreeSet<_>>();
        s = vec![E::zero(); K * tiles.len()];
        v = s.clone();
        for (&id, &tag) in ids.iter().zip(&tags) {
            s[tiles.binary_search(&(id / K)).unwrap() * K + id % K] += tag
        }
        for (i, &t) in tiles.iter().enumerate() {
            let id = BODY * TILES + t;
            let mut w = vec![];
            if let Some(src) = &mut source {
                w = src.tile(id, &[], &[], true)?.0;
                w.resize(TILE, 0);
            }
            if m > 0 {
                for g in blocks.range(t * K / b..(t + 1) * K / b) {
                    let offset = g * b % K;
                    for j in offset..offset + b {
                        v[i * K + j] = h.iter().enumerate().fold(E::zero(), |z, (c, &p)| {
                            let x = match resident {
                                Some(store) => store.value(id, j, c),
                                None => w[j * K + c],
                            };
                            z + ext(scalar(i64::from(x))) * p
                        });
                    }
                }
            }
            cache.insert(BODY * TILES + t, w);
        }
        eprintln!(
            "row split {m} blocks {} tiles {} selected bytes {} partial bytes {}",
            blocks.len(),
            tiles.len(),
            if resident.is_some() {
                0
            } else {
                tiles.len() * TILE * 2
            },
            tiles.len() * (TILE / b) * size_of::<E>()
        );
    }
    for j in 0..=10 {
        if j == m && witness.is_some() {
            let a = sc::equality(&r);
            if let (Some(shared), Some(store)) = (shared, resident) {
                // Both clients finish these entries before the last
                // synchronized row draw. Keep just one copy of each tile.
                v.clear();
                for &id in cache.keys() {
                    let (key, tile) = shared.selected[id - BODY * TILES].get_or_init(|| {
                        let mut tile = vec![E::zero(); TILE >> m];
                        store.selected(id, &a, &mut tile);
                        (a.clone(), tile)
                    });
                    if key != &a {
                        return Err("row prefix mismatch".into());
                    }
                    v.extend(tile.as_chunks::<K>().0.iter().map(|p| dot(p, &h)));
                }
            } else {
                partial = vec![E::zero(); cache.len() * (TILE >> m)];
                for ((&id, w), p) in cache.iter().zip(partial.chunks_exact_mut(TILE >> m)) {
                    if let Some(store) = resident {
                        store.selected(id, &a, p);
                        continue;
                    }
                    for (x, y) in w.chunks_exact(K << m).zip(p.as_chunks_mut::<K>().0.iter_mut()) {
                        project(x, &a, y)
                    }
                }
                if j < 10 {
                    v = partial.as_chunks::<K>().0.iter().map(|p| dot(p, &h)).collect()
                }
            }
        }
        if j == 10 {
            break;
        }
        let mut msg = if witness.is_some() {
            [E::zero(), ext(scalar(2))].map(|t| value(&s, &v, t))
        } else {
            [E::zero(); 2]
        };
        let p = sc::round(ch, 4, 2 + j, &mut msg, &mut claim)?;
        r.push(p);
        fold(&mut s, p);
        fold(&mut v, p);
    }
    if let Some(store) = resident {
        if let Some(shared) = shared {
            let both = shared.rows.get_or_init(|| {
                let inputs: Vec<_> = shared
                    .selected
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| s.get().map(|(_, p)| (BODY * TILES + i, p.as_slice())))
                    .collect();
                eprintln!("pair shared row projection, {} selected tiles", inputs.len());
                fill(store, &r, m, &inputs)
                    .map(|rows| {
                        (
                            r.clone(),
                            Mutex::new(Running {
                                prefix: Vec::new(),
                                values: Arc::new(rows),
                            }),
                        )
                    })
                    .map_err(|e| e.to_string())
            });
            let (key, _) = both.as_ref().map_err(|s| s.to_owned())?;
            if key != &r {
                return Err("row point mismatch".into());
            }
        } else {
            let inputs: Vec<_> = cache
                .keys()
                .copied()
                .zip(partial.chunks_exact(TILE >> m))
                .collect();
            rows = fill(store, &r, m, &inputs)?;
        }
    } else if let (Some(raw), Some(mut src)) = (witness, source) {
        let a = sc::equality(&r);
        let high = sc::equality(&r[m..]);
        let lut = if src.dir.is_some() { subsets(&a) } else { vec![] };
        let keep = !raw.ready;
        let mut saved = partial.chunks_exact(TILE >> m);
        rows.reserve(SHARDS * AREA);
        for l in 0..SHARDS {
            let mut w = if keep { Vec::with_capacity(live(l)) } else { vec![] };
            for t in 0..TILES {
                let id = l * TILES + t;
                if let Some(mut full) = cache.remove(&id) {
                    let mut out = vec![E::zero(); K];
                    for (p, &x) in saved.next().unwrap().as_chunks::<K>().0.iter().zip(&high) {
                        for (v, &u) in out.iter_mut().zip(p) {
                            *v += x * u
                        }
                    }
                    rows.extend(out);
                    if keep {
                        full.truncate(live(l).saturating_sub(t * TILE));
                        w.extend(full)
                    }
                } else {
                    let (full, out) = src.tile(id, &a, &lut, keep)?;
                    rows.extend(out);
                    if keep {
                        w.extend(full)
                    }
                }
            }
            if keep {
                (raw.retain)(l, w)?
            }
        }
        eprintln!(
            "weight input bytes {} mask entries {} new weight commitments {}",
            src.bytes,
            lut.len(),
            if keep { SHARDS } else { 0 }
        );
    }
    Ok(First {
        r,
        claim,
        h,
        ids: ids.to_vec(),
        tags,
        rows,
    })
}
