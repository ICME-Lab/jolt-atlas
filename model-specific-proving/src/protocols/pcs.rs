use crate::*;

pub(crate) type CommitRoots = HashMap<usize, Vec<Digest>>;
pub(crate) type CommitJob = (usize, Advice);

pub(crate) struct EarlyCommit {
    pub(crate) phase: Arc<AtomicU8>,
    pub(crate) send: Option<mpsc::Sender<CommitJob>>,
    pub(crate) worker: Option<std::thread::JoinHandle<Result<CommitRoots>>>,
}

impl EarlyCommit {
    const TRACING: u8 = 0;
    pub(crate) const FINISHING: u8 = 1;
    const CANCELLED: u8 = 2;

    pub(crate) fn new(threads: usize) -> Result<Self> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|_| "create initial commitment pool")?;
        let (send, jobs) = mpsc::channel::<CommitJob>();
        let phase = Arc::new(AtomicU8::new(Self::TRACING));
        let state = phase.clone();
        let worker = std::thread::Builder::new()
            .spawn(move || {
                let mut roots = HashMap::new();
                for (first, advice) in jobs {
                    let mut window = Vec::new();
                    for ids in bins(&advice.slots, (0..advice.slots.len()).collect()) {
                        let group = Group::new(&advice, ids)?;
                        let root = match state.load(Ordering::Relaxed) {
                            Self::TRACING => pool.install(|| group.commit(&advice))?.root,
                            Self::FINISHING => group.commit(&advice)?.root,
                            _ => return Ok(roots),
                        };
                        window.push(root);
                    }
                    roots.insert(first, window);
                }
                Ok(roots)
            })
            .map_err(|_| "start initial commitment worker")?;
        Ok(Self {
            phase,
            send: Some(send),
            worker: Some(worker),
        })
    }

    pub(crate) fn boundary(&mut self, advice: &mut Advice, end: usize, total: usize) -> Result<()> {
        if end % WINDOW != 0 && end != total {
            return Ok(());
        }
        advice.seal()?;
        let first = ((end - 1) / WINDOW) * WINDOW;
        // The first window is committed after the final normalization and Top-K.
        if first != 0 {
            let view = Advice {
                maps: advice.maps.clone(),
                slots: advice.slots[advice.layers[first]..advice.layers[end]].to_vec(),
                ..Advice::default()
            };
            self.send
                .as_ref()
                .unwrap()
                .send((first, view))
                .map_err(|_| "initial commitment worker stopped")?;
        }
        advice.pending = Some(tempfile::tempfile().map_err(|_| "create witness shard")?);
        advice.offset = 0;
        Ok(())
    }

    pub(crate) fn join(&mut self, phase: u8) -> Result<CommitRoots> {
        self.phase.store(phase, Ordering::Relaxed);
        self.send.take();
        self.worker
            .take()
            .unwrap()
            .join()
            .map_err(|_| "initial commitment worker panicked")?
    }
}

impl Drop for EarlyCommit {
    fn drop(&mut self) {
        if self.worker.is_some() {
            let _ = self.join(Self::CANCELLED);
        }
    }
}

pub(crate) struct Request {
    pub(crate) id: Slot,
    pub(crate) evaluation: Evaluation,
    pub(crate) weights: Option<Vec<F>>,
}
pub(crate) type Requests = Vec<Request>;

pub(crate) fn ask(queries: &mut Requests, id: Slot, point: &[F], value: F) {
    queries.push(Request {
        id,
        evaluation: at(point, value),
        weights: None,
    });
}

pub(crate) const ROW_BITS: usize = 9;
pub(crate) const PCS_ROWS: usize = 1 << ROW_BITS;
pub(crate) const MAX_GROUP: usize = 32 << 23;
pub(crate) const PCS_DOMAIN: &[u8] = b"atlas/model/bitz/ranges/v2";

pub(crate) struct Layout {
    pub(crate) id: Slot,
    pub(crate) vars: usize,
    pub(crate) width: Width,
    pub(crate) start: usize,
    pub(crate) cols: usize,
}
pub(crate) struct Group {
    pub(crate) columns: Vec<Layout>,
    pub(crate) params: BitZParams<Scalar>,
    pub(crate) pcs: world_pcs::Pcs,
}
pub(crate) struct Window {
    pub(crate) layers: Range<usize>,
    pub(crate) groups: Vec<Group>,
    pub(crate) roots: Range<usize>,
}
pub(crate) struct Plan {
    pub(crate) windows: Vec<Window>,
    pub(crate) owners: Vec<(usize, usize, usize)>,
    pub(crate) roots: usize,
}

pub(crate) fn bins(slots: &[Storage], mut indices: Vec<usize>) -> Vec<Vec<usize>> {
    let size = |i: usize| {
        let slot = &slots[i];
        (1usize << slot.shape.vars().max(ROW_BITS)) * slot.width.bits()
    };
    indices.sort_unstable_by_key(|&i| (std::cmp::Reverse(size(i)), i));
    let mut bins = Vec::<(usize, Vec<usize>)>::new();
    for i in indices {
        let cost = size(i);
        if let Some((total, ids)) = bins.iter_mut().find(|(n, _)| *n + cost <= MAX_GROUP) {
            *total += cost;
            ids.push(i);
        } else {
            bins.push((cost, vec![i]));
        }
    }
    bins.into_iter().map(|(_, ids)| ids).collect()
}

impl Plan {
    pub(crate) fn new(a: &Advice) -> Result<Self> {
        let mut plan = Self {
            windows: Vec::new(),
            owners: vec![(0, 0, 0); a.slots.len()],
            roots: 0,
        };
        let layers = a.layers.len() - 1;
        for first in (0..layers).step_by(WINDOW).rev() {
            let last = (first + WINDOW).min(layers);
            let lo = if first == 0 { 0 } else { a.layers[first] };
            let tail = if first == 0 {
                a.slots.len()
            } else {
                a.layers[layers]
            };
            let indices = (lo..a.layers[last]).chain(a.layers[layers]..tail).collect();
            let mut groups = Vec::new();
            for ids in bins(&a.slots, indices) {
                for (j, &id) in ids.iter().enumerate() {
                    plan.owners[id] = (plan.windows.len(), groups.len(), j);
                }
                groups.push(Group::new(a, ids)?);
            }
            let roots = plan.roots..plan.roots + groups.len();
            plan.roots = roots.end;
            plan.windows.push(Window {
                layers: first..last,
                groups,
                roots,
            });
        }
        Ok(plan)
    }
    pub(crate) fn split(&self, window: usize, requests: &mut Requests) -> Requests {
        let (here, later) = std::mem::take(requests)
            .into_iter()
            .partition(|r| self.owners[r.id.0].0 == window);
        *requests = later;
        here
    }
    pub(crate) fn group(&self, w: usize, requests: Requests) -> Result<Vec<Requests>> {
        let mut groups: Vec<Requests> = self.windows[w].groups.iter().map(|_| Vec::new()).collect();
        for mut q in requests {
            let &(window, group, local) = self.owners.get(q.id.0).ok_or("invalid witness slot")?;
            if window != w {
                return Err("wrong witness window");
            }
            q.id = Slot(local);
            groups[group].push(q);
        }
        if groups.iter().any(Vec::is_empty) {
            return Err("unconstrained commitment");
        }
        Ok(groups)
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Proof {
    pub(crate) row: Rounds,
    #[serde(with = "Binary")]
    pub(crate) binary: world_transcript::Proof,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "world_transcript::Proof")]
pub(crate) struct Binary {
    #[serde(with = "serde_bytes")]
    pub(crate) narg_string: Vec<u8>,
    #[serde(with = "serde_bytes")]
    pub(crate) hints: Vec<u8>,
}

pub(crate) struct Commit {
    pub(crate) root: Digest,
    pub(crate) data: world_pcs::ProverData,
    pub(crate) packed: Vec<F128>,
    pub(crate) t: world_transcript::ProverState,
}
pub(crate) struct Opening<'a> {
    pub(crate) group: &'a Group,
    pub(crate) commitment: Commit,
    pub(crate) row: Rounds,
    pub(crate) claim: LinearClaim<Scalar>,
}
pub(crate) struct Query<'a> {
    pub(crate) layout: &'a Layout,
    pub(crate) scale: F,
    pub(crate) row: Vec<F>,
    pub(crate) cols: Vec<F>,
    pub(crate) bits: Vec<F>,
    pub(crate) weighted: bool,
}

pub(crate) fn bitplanes(
    out: &mut [&mut [F128]],
    from: usize,
    words: usize,
    read: &(impl Fn(usize) -> u128 + Sync),
) {
    if words >= 128 {
        let half = words / 2;
        let (mut a, mut b): (Vec<_>, Vec<_>) = out.iter_mut().map(|x| x.split_at_mut(half)).unzip();
        rayon::join(
            || bitplanes(&mut a, from, half, read),
            || bitplanes(&mut b, from + half, words - half, read),
        );
        return;
    }
    for i in 0..words {
        let mut packed = [0u128; 65];
        for r in 0..128 {
            let mut bits = read((from + i) * 128 + r);
            while bits != 0 {
                packed[bits.trailing_zeros() as usize] |= 1 << r;
                bits &= bits - 1;
            }
        }
        for (plane, v) in out.iter_mut().zip(packed) {
            plane[i] = F128::from(v);
        }
    }
}

impl Group {
    pub(crate) fn new(a: &Advice, slots: Vec<usize>) -> Result<Self> {
        let mut used = 0usize;
        let mut columns = Vec::with_capacity(slots.len());
        for id in slots {
            let s = &a.slots[id];
            let vars = s.shape.vars();
            if vars > 28 || s.width.bits() > 65 {
                return Err("invalid BitZ layout");
            }
            let cols = 1 << vars.saturating_sub(ROW_BITS);
            columns.push(Layout {
                id: Slot(id),
                vars,
                width: s.width,
                start: used,
                cols,
            });
            used += cols * s.width.bits();
        }
        let bits = (used.next_power_of_two().ilog2() as usize).max(MIN_LOG_BITS - ROW_BITS);
        let shape =
            world_common::Shape::new(ROW_BITS, bits).map_err(|_| "unsupported BitZ shape")?;
        static BASE: OnceLock<F128> = OnceLock::new();
        let params = BitZParams::new(shape, *BASE.get_or_init(smallest_generator))
            .map_err(|_| "invalid BitZ params")?;
        let pcs =
            world_pcs::Pcs::new(&shape, SecurityLevel::Bits128).map_err(|_| "invalid BitZ PCS")?;
        Ok(Self {
            columns,
            params,
            pcs,
        })
    }
    pub(crate) fn commit(&self, a: &Advice) -> Result<Commit> {
        let mut packed = vec![F128::from(0u128); self.pcs.packed_len()];
        let mut rest = packed.as_mut_slice();
        let jobs: Vec<_> = self
            .columns
            .iter()
            .map(|col| {
                let words = col.cols * (PCS_ROWS / 128);
                let (dst, tail) = std::mem::take(&mut rest).split_at_mut(words * col.width.bits());
                rest = tail;
                (col, words, dst)
            })
            .collect();
        jobs.into_par_iter().for_each(|(col, words, dst)| {
            let mut planes: Vec<_> = dst.chunks_exact_mut(words).collect();
            bitplanes(&mut planes, 0, words, &|i| {
                if i < 1 << col.vars {
                    a.read(col.id, i)
                } else {
                    0
                }
            });
        });
        let mut t = world_transcript::build_prover(PCS_DOMAIN, b"");
        let (root, data) = self
            .pcs
            .commit(&packed, &mut t)
            .map_err(|_| "commit witnesses")?;
        Ok(Commit {
            root: root.0,
            data,
            packed,
            t,
        })
    }
    pub(crate) fn mix(&self, requests: &Requests, t: &mut impl Mix) -> Result<(F, Vec<Query<'_>>)> {
        if requests.is_empty() {
            return Err("empty opening");
        }
        t.append(&(requests.len() as u64));
        for q in requests {
            let col = self.columns.get(q.id.0).ok_or("invalid opening slot")?;
            if q.evaluation.point.len() != col.vars {
                return Err("invalid opening point");
            }
            if let Some(w) = &q.weights {
                if w.len() != col.width.bits() || col.width.signed() {
                    return Err("invalid opening weights");
                }
                t.append_values(w);
            }
            t.append(&(q.id.0 as u64));
            t.append_values(&q.evaluation.point);
            t.append_values(&[q.evaluation.value]);
        }
        let mut sum = F::zero();
        let mix = t.draw(requests.len(), requests.len())?;
        let queries = requests
            .iter()
            .zip(mix)
            .map(|(q, scale)| {
                let col = &self.columns[q.id.0];
                let (c, r) = q
                    .evaluation
                    .point
                    .split_at(col.vars.saturating_sub(ROW_BITS));
                let mut row = vec![F::zero(); ROW_BITS - r.len()];
                row.extend_from_slice(r);
                sum += scale * (q.evaluation.value + F::from_i128(col.width.offset()));
                let bits = q.weights.clone().unwrap_or_else(|| {
                    (0..col.width.bits())
                        .map(|i| F::from_u128(1 << i))
                        .collect()
                });
                Query {
                    layout: col,
                    scale,
                    row,
                    cols: basis(c),
                    bits,
                    weighted: q.weights.is_some(),
                }
            })
            .collect();
        Ok((sum, queries))
    }
    pub(crate) fn linear(
        &self,
        terms: &[Query<'_>],
        end: SingleReduction<F>,
    ) -> Result<LinearClaim<Scalar>> {
        let mut col = vec![F::zero(); self.params.shape().columns()];
        for q in terms {
            let scale = q.scale * same_point(&q.row, &end.challenges);
            for (bit, &w) in q.bits.iter().enumerate() {
                let start = q.layout.start + bit * q.layout.cols;
                for (v, &a) in col[start..][..q.layout.cols].iter_mut().zip(&q.cols) {
                    *v += a * (scale * w);
                }
            }
        }
        LinearClaim::new(
            &self.params,
            basis(&end.challenges).into_iter().map(F::scalar).collect(),
            col.into_iter().map(F::scalar).collect(),
            end.output_claim.scalar(),
        )
        .map_err(|_| "BitZ linear claim")
    }
    pub(crate) fn prove<'a>(
        &'a self,
        a: &Advice,
        root: Digest,
        q: Requests,
        t: &mut Writer,
    ) -> Result<Opening<'a>> {
        let commitment = self.commit(a)?;
        if root != commitment.root {
            return Err("witness commitment changed");
        }
        let (sum, terms) = self.mix(&q, t)?;
        let pairs = terms
            .par_iter()
            .map(|x| x.project(a, terms.len()))
            .collect();
        let s = statement(sum, ROW_BITS, 2);
        let (row, end) = prove_single(&mut Products(pairs, ROW_BITS), &s, t)
            .map_err(|_| "prove BitZ row Sumcheck")?;
        Ok(Opening {
            group: self,
            commitment,
            row,
            claim: self.linear(&terms, end)?,
        })
    }
    pub(crate) fn verify(
        &self,
        root: Digest,
        q: Requests,
        p: Proof,
        t: &mut Reader<'_>,
    ) -> Result<()> {
        let (sum, terms) = self.mix(&q, t)?;
        let end = verify_single(&statement(sum, ROW_BITS, 2), &p.row, t)
            .map_err(|_| "verify BitZ row Sumcheck")?;
        let linear = self.linear(&terms, end)?;
        let mut reader = world_transcript::build_verifier(PCS_DOMAIN, b"", &p.binary);
        let data = self
            .pcs
            .receive_commitment(Root(root), &mut reader)
            .map_err(|_| "read BitZ commitment")?;
        world_verifier::BitZVerifier::new(self.params, 8)
            .verify(&linear, &self.pcs, &data, reader)
            .map_err(|_| "verify BitZ opening")?;
        Ok(())
    }
}

impl Query<'_> {
    pub(crate) fn project(&self, a: &Advice, batch: usize) -> (Vec<F>, Vec<F>) {
        let mut result = vec![F::zero(); PCS_ROWS];
        let n = (1 << self.layout.vars).min(PCS_ROWS);
        if self.weighted && self.bits.iter().all(|&w| w == F::one()) {
            result[..n].fill(self.scale);
        } else {
            let compute = |start, out: &mut [F]| {
                let mut weights = [F::zero(); 65];
                for (i, &w) in self.cols.iter().enumerate() {
                    let scale = w * self.scale;
                    if self.weighted {
                        weights
                            .iter_mut()
                            .zip(&self.bits)
                            .for_each(|(c, &w)| *c = scale * w);
                    }
                    for (r, value) in out.iter_mut().enumerate() {
                        let mut x = a.read(self.layout.id, i * PCS_ROWS + start + r);
                        if self.weighted {
                            while x != 0 {
                                *value += weights[x.trailing_zeros() as usize];
                                x &= x - 1;
                            }
                        } else {
                            *value += scale.times(x as i128);
                        }
                    }
                }
            };
            if batch < rayon::current_num_threads() && self.cols.len() * n >= 32768 {
                result[..n]
                    .par_chunks_mut(128)
                    .enumerate()
                    .for_each(|(i, x)| compute(i * 128, x));
            } else {
                compute(0, &mut result[..n]);
            }
        }
        (basis(&self.row), result)
    }
}

pub(crate) type Cache = HashMap<usize, world_prover::BitZProver<Scalar>>;

impl Opening<'_> {
    pub(crate) fn finish(self, cache: &mut Cache) -> Result<Proof> {
        let g = self.group;
        let Commit {
            data,
            packed,
            mut t,
            ..
        } = self.commitment;
        let n = g.params.shape().columns();
        cache
            .entry(n)
            .or_insert_with(|| world_prover::BitZProver::new(g.params, 8))
            .prove(&self.claim, &g.pcs, &data, packed, &mut t)
            .map_err(|_| "prove BitZ opening")?;
        Ok(Proof {
            row: self.row,
            binary: t.finish(),
        })
    }
}

pub(crate) fn can_overlap() -> bool {
    rayon::current_thread_index().is_none() && rayon::current_num_threads() > 1
}

impl Window {
    pub(crate) fn prove(
        &self,
        a: &Advice,
        roots: &[Digest],
        groups: Vec<Requests>,
        t: &mut Writer,
        chain_finished: &AtomicBool,
        mut write: impl FnMut(Proof) -> Result<()>,
    ) -> Result<()> {
        let jobs = self.groups.iter().zip(roots.iter().copied()).zip(groups);
        if self.groups.len() == 1 || !can_overlap() {
            let mut cache = Cache::new();
            for ((g, r), q) in jobs {
                write(g.prove(a, r, q, t)?.finish(&mut cache)?)?;
            }
            return Ok(());
        }
        std::thread::scope(|s| {
            let worker = || {
                let (send, open) = mpsc::sync_channel::<Opening<'_>>(0);
                let (completed, read) = mpsc::sync_channel(1);
                s.spawn(move || {
                    let mut cache = Cache::new();
                    for p in open {
                        if completed.send(p.finish(&mut cache)).is_err() {
                            break;
                        }
                    }
                });
                (send, read)
            };
            let mut available = VecDeque::from([worker()]);
            let mut pending =
                VecDeque::<(mpsc::SyncSender<Opening<'_>>, mpsc::Receiver<Result<Proof>>)>::new();
            let mut parallel = false;
            let read = |channel: &mpsc::Receiver<Result<Proof>>| {
                channel.recv().map_err(|_| "BitZ worker stopped")?
            };
            for ((g, r), q) in jobs {
                let opening = g.prove(a, r, q, t)?;
                if !parallel && chain_finished.load(Ordering::Relaxed) {
                    available.push_back(worker());
                    parallel = true;
                }
                if available.is_empty() {
                    let busy = pending.pop_front().unwrap();
                    write(read(&busy.1)?)?;
                    available.push_back(busy);
                }
                let ready = available.pop_front().unwrap();
                ready.0.send(opening).map_err(|_| "BitZ worker stopped")?;
                pending.push_back(ready);
            }
            for (_, completed) in pending {
                write(read(&completed)?)?;
            }
            Ok(())
        })
    }
}
