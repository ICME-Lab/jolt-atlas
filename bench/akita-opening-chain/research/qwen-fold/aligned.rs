//! Share intermediate application values with Akita's root partials.
//! Keep the stock commitment, actual sparse fold, recursive proof and verifier.
use super::{CpuBackend, Slab, E, F, K, SHARDS, VARS};
use akita_cpu_backend::SourceHandle;
use akita_error::AkitaError;
use akita_params::BasisMode;
use akita_pcs::custom_source::*;
use std::borrow::Cow;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

type R<T> = Result<T, AkitaError>;
type Part = SubringCoefficientPackingPartials<F>;
const TAIL: usize = 6;

// (packing bits, position bits). The last geometry depends on the catalog.
fn split(i: usize, groups: usize) -> (usize, usize) {
    if i < SHARDS {
        (4, 7)
    } else if i + 1 == groups {
        if groups == SHARDS + 7 {
            (2, 11)
        } else {
            (4, 9)
        }
    } else {
        (4, 8)
    }
}

pub(super) fn permute(i: usize, x: &[E], groups: usize) -> Vec<E> {
    if i < SHARDS {
        // Natural axes [column 10, row 10, tile 4].
        return [&x[..1], &x[17..20], &x[1..7], &x[10..17], &x[7..10], &x[20..]].concat();
    }
    let (a, p) = split(i, groups);
    [&x[..a], &x[a + p..a + p + TAIL], &x[a..a + p], &x[a + p + TAIL..]].concat()
}

pub(super) fn weights(mut src: Vec<i16>) -> Vec<i16> {
    let n = src.len().next_multiple_of(K * K);
    src.resize(n, 0);
    let mut tile = vec![0; K * K];
    for w in src.as_chunks_mut::<{ K * K }>().0 {
        tile.copy_from_slice(w);
        for (k, pair) in w.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let x = 2 * k;
            let row = ((x >> 10) & 127) + 128 * ((x >> 1) & 7);
            let col = 2 * ((x >> 4) & 63) + 128 * (x >> 17);
            let j = row * K + col;
            pair.copy_from_slice(&tile[j..j + 2]);
        }
    }
    src
}

// Keep a single packed backing store. The decoder presents the permuted
// order to the signed Akita source and supports arbitrary slice boundaries.
pub(super) fn digit(i: usize, groups: usize, slab: Arc<Slab>) -> super::Result<SignedBlockPoly> {
    if (i - SHARDS) % 7 >= 4 && slab[57 * (1 << 15)..].iter().any(|p| p.words() != [4 * 585; 2]) {
        return Err("unused gate lanes".into());
    }
    Ok(SignedBlockPoly::decoded_i8(
        Arc::new(Digits(i, slab, groups)),
        1 << VARS,
        VARS,
    )?)
}
struct Digits(usize, Arc<Slab>, usize);
impl SignedBlockDecoder for Digits {
    fn decode_i8(&self, start: usize, out: &mut [i8]) {
        let (a, p) = split(self.0, self.2);
        let mut done = 0;
        while done < out.len() {
            let x = start + done;
            let bits = a + p + TAIL;
            let lo = x % (1 << a);
            let t = (x >> a) % 64;
            let i = (x >> (a + TAIL)) % (1 << p);
            let y = (x >> bits << bits) + (t << (a + p)) + (i << a) + lo;
            let n = (out.len() - done).min((1 << a) - lo);
            self.1.decode_i8(y, &mut out[done..done + n]);
            done += n;
        }
    }
}

// A retained weight handle is immutable. A different request must
// regenerate and consume all of its partials, even on a warm handle.
struct Saved {
    prefix: Vec<E>,
    coordinates: Vec<F>,
}
pub(super) struct Cache {
    slots: Vec<Mutex<Option<Saved>>>,
    pub(super) resident: Option<super::resident::Store>,
    check: bool,
    consumed: AtomicUsize,
}
fn bad(s: &str) -> AkitaError {
    AkitaError::InvalidInput(s.into())
}
impl Cache {
    pub(super) fn new(active: bool, groups: usize) -> super::Result<Option<Arc<Self>>> {
        if !active {
            return Ok(None);
        }
        let resident = super::resident::Store::new()?;
        let check = match std::env::var("AKITA_PARTIALS").as_deref() {
            Ok("direct") if resident.is_none() => return Ok(None),
            Ok("direct") => return Err("resident source requires reuse or check".into()),
            Ok("check") => true,
            Ok("reuse") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err("expected direct, check or reuse".into()),
        };
        Ok(Some(Arc::new(Self {
            slots: (0..groups).map(|_| Mutex::new(None)).collect(),
            resident,
            check,
            consumed: AtomicUsize::new(0),
        })))
    }
    pub(super) fn save(&self, i: usize, prefix: &[E], v: &[E]) -> R<()> {
        let (a, p) = split(i, self.slots.len());
        if prefix.len() != a + p || v.len() != 1 << (VARS - a - p) {
            return Err(bad("partial shape"));
        }
        let mut coordinates = Vec::with_capacity(2 * v.len());
        for block in v.as_chunks::<64>().0 {
            for j in 0..2 {
                coordinates.extend(block.iter().map(|x| x.coeffs[j]));
            }
        }
        let mut slot = self.slots[i].lock().unwrap();
        if slot.is_some() {
            return Err(bad("unconsumed partial"));
        }
        *slot = Some(Saved {
            prefix: prefix.to_vec(),
            coordinates,
        });
        Ok(())
    }
    pub(super) fn export(&self, dir: &std::path::Path) -> super::Result<()> {
        let mut bytes = Vec::new();
        for slot in &self.slots {
            let view = slot.lock().unwrap();
            for x in &view.as_ref().ok_or("missing snapshot")?.coordinates {
                bytes.extend(x.to_canonical_u64().to_le_bytes())
            }
        }
        std::fs::write(dir.join("partials.bin"), bytes)?;
        Ok(())
    }
    pub(super) fn finish(&self) -> R<()> {
        if self.consumed.swap(0, Ordering::Relaxed) != self.slots.len()
            || self.slots.iter().any(|s| s.lock().unwrap().is_some())
        {
            return Err(bad("missed partial"));
        }
        eprintln!(
            "consumed {} aligned partials, {} extension elements, stock comparison {}",
            self.slots.len(),
            SHARDS * 8192 + (self.slots.len() - SHARDS - 1) * 4096 + 2048,
            self.check
        );
        Ok(())
    }
}

pub(super) fn import(
    backend: &CpuBackend<F, E>,
    base: SignedBlockPoly,
    i: usize,
    cache: Option<&Arc<Cache>>,
) -> R<SourceHandle<F, E>> {
    match cache {
        None => backend.import_source(vec![base]),
        Some(c) => backend.import_source(vec![Source {
            base: Some(base),
            i,
            cache: c.clone(),
        }]),
    }
}
pub(super) fn import_weight(
    backend: &CpuBackend<F, E>,
    w: Vec<i16>,
    i: usize,
    cache: Option<&Arc<Cache>>,
) -> super::Result<SourceHandle<F, E>> {
    if let Some(c) = cache {
        if let Some(store) = &c.resident {
            store.insert(i, w)?;
            return Ok(backend.import_source(vec![Source {
                base: None,
                i,
                cache: c.clone(),
            }])?);
        }
    }
    Ok(import(backend, SignedBlockPoly::i16(w, VARS)?, i, cache)?)
}
struct Source {
    // None selects the immutable buffer already registered in the cache.
    base: Option<SignedBlockPoly>,
    i: usize,
    cache: Arc<Cache>,
}
struct Batch<'a>(&'a [&'a Source]);

impl Source {
    fn shared(&self) -> &super::resident::Group {
        self.cache
            .resident
            .as_ref()
            .expect("resident source")
            .group(self.i)
    }
    fn blocks(&self) -> SignedBlocks<'_> {
        if let Some(b) = &self.base {
            return b.blocks();
        }
        SignedBlocks::i16(self.shared().slice(), VARS).expect("validated extent")
    }
}
impl CommitmentSource<F> for Source {
    fn descriptor(&self) -> R<CommitSourceDescriptor> {
        if let Some(b) = &self.base {
            return CommitmentSource::<F>::descriptor(b);
        }
        CommitSourceDescriptor::new(
            VARS,
            1 << VARS,
            1 << VARS,
            CommitSourceClass::Dense,
            "akita_signed_blocks",
        )
    }
    fn committed_centered_reach(&self, m: u128, t: u128) -> R<(u128, u128)> {
        if let Some(b) = &self.base {
            return CommitmentSource::<F>::committed_centered_reach(b, m, t);
        }
        self.shared().reach(m, t).ok_or_else(|| bad("invalid reach"))
    }
    fn available_polynomial_types(&self, p: &CommitInnerPlan) -> R<AvailablePolynomialTypes> {
        if let Some(b) = &self.base {
            return CommitmentSource::<F>::available_polynomial_types(b, p);
        }
        Ok(AvailablePolynomialTypes::signed_blocks())
    }
    fn represent_as(
        &self,
        s: PolynomialTypeSelection,
        p: &CommitInnerPlan,
    ) -> R<PolynomialRepresentation<'_, F>> {
        if let Some(b) = &self.base {
            return b.represent_as(s, p);
        }
        Ok(PolynomialRepresentation::signed_blocks(self.blocks()))
    }
}
impl SourceCoefficients<F> for Source {
    fn source_coefficients(&self) -> R<Cow<'_, [F]>> {
        if let Some(b) = &self.base {
            return b.source_coefficients();
        }
        let mut v: Vec<_> = self
            .shared()
            .slice()
            .iter()
            .map(|&x| super::scalar(i64::from(x)))
            .collect();
        v.resize(1 << VARS, super::scalar(0));
        Ok(Cow::Owned(v))
    }
}
impl RootPolyMeta<F> for Source {
    fn num_vars(&self) -> usize {
        VARS
    }
}
impl<const D: usize> RootPolyShape<F, D> for Source {
    fn num_ring_elems(&self) -> usize {
        (1usize << VARS) / D
    }
}
impl<const D: usize> RootOpeningSource<F, D> for Source {
    type OpeningView<'a> = SignedBlocks<'a>;
    type OpeningBatchView<'a> = Batch<'a>;
    fn opening_view(&self) -> R<SignedBlocks<'_>> {
        Ok(self.blocks())
    }
    fn opening_batch<'a>(ps: &'a [&'a Self]) -> R<Batch<'a>> {
        Ok(Batch(ps))
    }
}
impl<'a> Batch<'a> {
    fn blocks(&self) -> Vec<SignedBlocks<'a>> {
        self.0.iter().map(|p| p.blocks()).collect()
    }
}
impl<const D: usize> OpeningBatchKernel<Batch<'_>, F, D> for CpuBackend<F, E> {
    fn evaluate_and_fold_batch(
        &self,
        setup: Option<&CpuPreparedSetup<F>>,
        src: Batch<'_>,
        plan: OpeningFoldPlan<'_, F>,
    ) -> R<Vec<OpeningFoldOutput<F, D>>> {
        <Self as OpeningBatchKernel<_, F, D>>::evaluate_and_fold_batch(self, setup, src.blocks(), plan)
    }
    fn decompose_fold_batch(
        &self,
        setup: Option<&CpuPreparedSetup<F>>,
        src: Batch<'_>,
        plan: DecomposeFoldBatchPlan<'_>,
    ) -> R<CpuFoldResponses> {
        <Self as OpeningBatchKernel<_, F, D>>::decompose_fold_batch(self, setup, src.blocks(), plan)
    }
}

// This is the only arithmetic kernel that differs. Akita still checks
// the scalar opening, the root relation and every downstream fold.
impl<const D: usize> SubringCoefficientPackingBatchKernel<Batch<'_>, F, E, D> for CpuBackend<F, E> {
    fn coefficient_packing_partials_batch(
        &self,
        setup: Option<&CpuPreparedSetup<F>>,
        src: Batch<'_>,
        plan: SubringCoefficientPackingPlan<'_, E>,
    ) -> R<Vec<Part>> {
        plan.validate::<D>(VARS)?;
        let pt = plan.tables.point();
        let mut out = Vec::new();
        for s in src.0 {
            let (a, p) = split(s.i, s.cache.slots.len());
            let v = s.cache.slots[s.i]
                .lock()
                .unwrap()
                .take()
                .ok_or_else(|| bad("missing partial"))?;
            if pt.basis() != BasisMode::Lagrange
                || pt.tail_point().len() != TAIL
                || pt.num_positions_per_block() != 1 << p
                || pt.packing_point() != &v.prefix[..a]
                || pt.position_point() != &v.prefix[a..]
            {
                return Err(bad("partial point"));
            }
            s.cache.consumed.fetch_add(1, Ordering::Relaxed);
            out.push(Part::new(pt.geometry(), pt.num_live_blocks(), v.coordinates)?)
        }
        if src.0.iter().any(|s| s.cache.check) {
            let reference =
                <Self as SubringCoefficientPackingBatchKernel<_, F, E, D>>::coefficient_packing_partials_batch(
                    self,
                    setup,
                    src.blocks(),
                    plan,
                )?;
            if out != reference {
                return Err(bad("stock partial mismatch"));
            }
        }
        Ok(out)
    }
}
