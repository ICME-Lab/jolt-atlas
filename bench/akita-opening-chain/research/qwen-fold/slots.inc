// I0168. The directory and both commitments precede the model draws.
// A slot contains a complete signed vector or one time window.
const SLOTS_TAG: &[u8] = b"atlas/qwen3-q10/57-norm-product-residual/s16/slots/v1";

fn slot_width(bits: usize) -> usize {
    match bits {
        16 => 8,
        18 => 12,
        20 => 20,
        _ => unreachable!(),
    }
}

fn slot_profile(bits: usize) -> Result<PrecommittedProducer> {
    type High = Signed<8>;
    let request = GroupedGenerationRequest::new(PolynomialGroupLayout::new(bits, slot_width(bits)), vec![]);
    let mut policy = policy_of::<High>(CHUNKS);
    policy.opening_basis_range = (3, 3);
    let p = akita_planner::find_schedule(
        &request.key(),
        High::committed_source_contract()?,
        &request.source_contracts(),
        &policy,
        High::ring_challenge_config,
    )?;
    let profile =
        GroupCommitPhaseParams::try_from_params(request.key().final_group, &p.schedule.root.params)?;
    Ok(PrecommittedProducer::try_new(
        profile,
        High::committed_source_contract()?,
    )?)
}

const BASE_QA: usize = 2 * STAGES;
const DIR_SIZE: usize = BASE_QA * (K / 8) + BODY * 120 * 16;
const LEVELS: usize = 255;

// I0190. The same channel mask includes the reserved flags. Only
// regular channels have an extra four-bit mask of live time windows.
fn quarter_slots() -> bool {
    matches!(
        std::env::var("AKITA_QA").as_deref(),
        Ok("window" | "windowall" | "compact" | "stage" | "scores" | "compactall" | "stageall" | "scoresall")
    )
}

fn write_directory(mut layer: Vec<u8>, windows: &[u8], side: &mut Vec<u8>) {
    let mut levels = Vec::new();
    for _ in 0..3 {
        let mut flags = vec![0u8; layer.len().div_ceil(8)];
        let mut body = vec![];
        for (i, v) in layer.into_iter().enumerate() {
            if v != 0 {
                flags[i / 8] |= 1 << (i % 8);
                body.push(v);
            }
        }
        levels.push(body);
        layer = flags;
    }
    side.extend(layer);
    for v in levels.into_iter().rev() {
        side.extend(v);
    }
    for ab in windows.chunks(2) {
        side.push(ab[0] | ab.get(1).copied().unwrap_or(0) << 4);
    }
}

fn read_directory(src: &mut &[u8]) -> Result<Vec<u8>> {
    let sizes = [DIR_SIZE, DIR_SIZE.div_ceil(8), DIR_SIZE.div_ceil(64)];
    let mut flags = src
        .split_off(..DIR_SIZE.div_ceil(512))
        .ok_or("short bitmap")?
        .to_vec();
    for n in sizes.into_iter().rev() {
        let mut layer = vec![0u8; n];
        for (k, mut mask) in flags.into_iter().enumerate() {
            while mask != 0 {
                let i = k * 8 + mask.trailing_zeros() as usize;
                let v = src.split_off_first().copied().ok_or("short directory")?;
                if v == 0 {
                    return Err("empty directory byte".into());
                }
                *layer.get_mut(i).ok_or("directory padding")? = v;
                mask &= mask - 1;
            }
        }
        flags = layer;
    }
    Ok(flags)
}

struct SlotTable {
    windows: Option<Vec<u8>>,
    // Channel and slot in canonical plane-major order.
    planes: Vec<Vec<(usize, usize)>>,
    links: Vec<(usize, usize)>,
    carries: Vec<Vec<(usize, usize, usize)>>, // per layer (head, tile, first of two slots)
    active: usize,
    bits: usize,
    hist: [u32; LEVELS],
    words: Option<Arc<Vec<i16>>>,
    com: Vec<u8>,
}
impl SlotTable {
    fn height(&self) -> usize {
        1 << (self.bits - 10)
    }
    fn parts(&self) -> usize {
        if self.windows.is_some() {
            4
        } else {
            1
        }
    }
    fn lanes(&self) -> usize {
        self.height() / self.parts()
    }
    fn width(&self) -> usize {
        if self.windows.is_none() {
            return slot_width(self.bits);
        }
        match self.bits {
            16 => 4,
            18 => 6,
            20 => 12,
            _ => unreachable!(),
        }
    }
    fn extent(&self) -> usize {
        let full = if self.bits == 20 { 32768 } else { 16384 };
        if self.windows.is_none() {
            full
        } else {
            full * 2
        }
    }
    #[cfg(test)]
    fn layout(mask: &[u8], bits: usize) -> Result<Self> {
        Self::decode(mask, bits, false, None)
    }
    fn decode(mask: &[u8], bits: usize, enabled: bool, windows: Option<&[u8]>) -> Result<Self> {
        if mask.len() != DIR_SIZE {
            return Err("high directory length".into());
        }
        let mut table = Self {
            planes: vec![],
            links: vec![],
            carries: vec![vec![]; BODY],
            windows: windows.map(|_| vec![]),
            active: 0,
            bits,
            hist: [0; LEVELS],
            words: None,
            com: vec![],
        };
        let parts = table.parts();
        let full = enabled && bits == 20;
        let mut next = windows.unwrap_or_default().iter();
        let mut prev = vec![None; K * parts];
        for (j, row) in mask[..BASE_QA * (K / 8)]
            .chunks_exact(K / 8)
            .chain(mask[BASE_QA * (K / 8)..].chunks_exact(16))
            .enumerate()
        {
            let mut entries = vec![];
            let forbidden = j == 0 || (j >= BASE_QA && (48..72).contains(&((j - BASE_QA) % 120)));
            let state = j < BASE_QA && j % 2 == 0;
            if full && j >= BASE_QA && (48..64).contains(&((j - BASE_QA) % 120)) {
                table.planes.push(entries);
                continue;
            }
            for c in 0..8 * row.len() {
                let mark = if row[c / 8] & (1 << (c % 8)) == 0 {
                    0
                } else if forbidden {
                    return Err("forbidden high channel".into());
                } else if windows.is_some() {
                    let &v = next.next().ok_or("short windows")?;
                    if !(1..16).contains(&v) {
                        return Err("empty channel windows".into());
                    }
                    v
                } else {
                    1
                };
                if mark == 0 {
                    if state {
                        prev[c * parts..][..parts].fill(None);
                    }
                    continue;
                }
                for part in 0..parts {
                    let old = &mut prev[c * parts + part];
                    if mark & (1 << part) == 0 {
                        if state {
                            *old = None;
                        }
                        continue;
                    }
                    let slot = table.active;
                    table.active += 1;
                    if table.active > table.width() * K * parts {
                        return Err("high slot capacity".into());
                    }
                    if state {
                        if let Some(other) = old.replace(slot) {
                            table.links.push((other, slot));
                        }
                    }
                    entries.push((c, slot));
                    if let Some(tags) = &mut table.windows {
                        tags.push(part as u8);
                    }
                }
            }
            table.planes.push(entries);
        }
        if next.next().is_some() {
            return Err("spare windows".into());
        }
        if full {
            for i in 0..BODY {
                for id in 0..2048 {
                    if mask[Self::carry_byte(i, id)] & (1 << (id % 8)) != 0 {
                        table.carries[i].push((id / 128, id % 128, table.active));
                        table.active += 2 * parts;
                    }
                }
            }
        }
        if table.active + table.links.len() > table.extent() {
            return Err("high difference capacity".into());
        }
        if full || windows.is_some() {
            table.reserve_scales()?;
        }
        Ok(table)
    }

    // I0183. These bits address whole carry tiles, even with short lanes.
    fn carry_byte(layer: usize, id: usize) -> usize {
        BASE_QA * (K / 8) + (120 * layer + 48) * 16 + id / 8
    }
    fn expanded(mask: &[u8], bits: usize, enabled: bool) -> Result<Self> {
        Self::decode(mask, bits, enabled, None)
    }

    fn read_quarters(src: &mut &[u8], bits: usize) -> Result<Self> {
        let mask = read_directory(src)?;
        let mut n = mask.iter().map(|a| a.count_ones() as usize).sum::<usize>();
        if bits == 20 {
            for i in 0..BODY {
                let j = Self::carry_byte(i, 0);
                for a in &mask[j..j + 256] {
                    n -= a.count_ones() as usize;
                }
            }
        }
        let tail = src.split_off(..n.div_ceil(2)).ok_or("short windows")?;
        let mut windows = Vec::with_capacity(n);
        for &a in tail {
            windows.push(a & 15);
            if windows.len() < n {
                windows.push(a >> 4);
            } else if a >= 16 {
                return Err("window padding".into());
            }
        }
        Self::decode(&mask, bits, true, Some(&windows))
    }

    // The regular subslots use exactly one slice of a time vector.
    // Each carry and scale coefficient applies to four adjacent subslots.
    fn partition(&self, terms: Vec<SlotTerm>) -> Vec<SlotTerm> {
        let Some(tags) = &self.windows else {
            return terms;
        };
        let mut out = Vec::with_capacity(terms.len() * 4);
        for term in terms {
            let at = out.len();
            assert_eq!(term.time.len(), self.height());
            out.extend(term.time.chunks_exact(self.lanes()).map(SlotTerm::new));
            for (s, id, a) in term.coeff {
                if let Some(&j) = tags.get(s) {
                    out[at + j as usize].coeff.push((s, id, a));
                } else {
                    for j in 0..4 {
                        out[at + j].coeff.push((s + j, id, a));
                    }
                }
            }
        }
        out.retain(|t| !t.coeff.is_empty());
        out
    }

    // F1101. The slot has 7 channel bits and 3 time bits, followed
    // by 7 tile bits. Return the public 127 shift for occupied cells.
    fn carry_terms(&self, i: usize, point: Option<&(Vec<E>, E)>, terms: &mut Vec<SlotTerm>) -> Result<E> {
        if self.carries[i].is_empty() {
            return Ok(E::zero());
        }
        let (x, mix) = point.ok_or("missing slack projection")?;
        if x.len() != 23 || self.bits != 20 {
            return Err("slack projection width".into());
        }
        let mut term = SlotTerm::new(&sc::equality(&x[..10]));
        let blocks = sc::equality(&x[10..17]);
        let heads = sc::equality(&x[17..]);
        let mut shift = E::zero();
        for &(head, block, first) in &self.carries[i] {
            for side in 0..2 {
                let k = *mix * el(65536) * blocks[block] * heads[16 + 16 * side + head];
                term.coeff.push((first + self.parts() * side, 0, k));
                shift += k * el(127);
            }
        }
        terms.push(term);
        Ok(shift)
    }

    fn make(steps: &[Step], q: &qa::Context, bits: usize, side: &mut Vec<u8>) -> Result<Self> {
        let data = steps
            .iter()
            .flat_map(|s| s.high.iter().map(Vec::as_slice))
            .chain(q.high_words())
            .collect::<Vec<_>>();
        let mut mask = vec![0u8; DIR_SIZE];
        let short = quarter_slots();
        let mut windows = vec![];
        let mut offset = 0;
        for (j, plane) in data.iter().enumerate() {
            let width = if j < BASE_QA { K } else { 128 };
            if j >= BASE_QA && (48..72).contains(&((j - BASE_QA) % 120)) && !plane.is_empty() {
                return Err("forbidden high channel".into());
            }
            let mut flags = [0u8; K];
            for &e in *plane {
                let c = idx(e) % width;
                mask[offset + c / 8] |= 1 << (c % 8);
                if short {
                    let part = (idx(e) / width) >> (bits - 12);
                    if part >= 4 {
                        return Err("high time position".into());
                    }
                    flags[c] |= 1 << part;
                }
            }
            if short {
                windows.extend(flags[..width].iter().copied().filter(|&v| v != 0));
            }
            offset += width / 8;
        }
        if offset != DIR_SIZE {
            return Err("high plane count".into());
        }
        for (i, id, _) in q.carries() {
            mask[Self::carry_byte(i, id)] |= 1 << (id % 8);
        }
        let mut table = if short {
            Self::decode(&mask, bits, true, Some(&windows))?
        } else {
            Self::expanded(&mask, bits, qa::expanded())?
        };
        let t = table.lanes();
        let parts = table.parts();
        let mut words = vec![0i16; table.width() << bits];
        for (j, (plane, map)) in data.into_iter().zip(&table.planes).enumerate() {
            let width = if j < BASE_QA { K } else { 128 };
            if plane.is_empty() {
                continue;
            }
            let mut indices = [0; 4 * K];
            for &(c, s) in map {
                let j = table.windows.as_ref().map_or(0, |v| v[s] as usize);
                indices[c * parts + j] = s;
            }
            for &e in plane {
                let i = idx(e) / width;
                let s = indices[(idx(e) % width) * parts + i / t];
                words[s * t + i % t] = val(e) as i16;
            }
        }
        for ((i, id, row), &(h, g, first)) in q.carries().zip(table.carries.iter().flatten()) {
            if h * 128 + g != id || row.len() != 2 * t * parts || table.carries[i].is_empty() {
                return Err("slack carry layout".into());
            }
            for (v, &d) in words[first * t..][..2 * t * parts].iter_mut().zip(row) {
                *v = i16::from(d) - 127;
            }
        }
        table.words = Some(Arc::new(words));
        let mut hist = [0u32; LEVELS];
        table.each(|_, d| {
            hist[d as usize] += 1;
        })?;
        hist[127] += ((table.extent() - table.active - table.links.len()) * t) as u32;
        table.hist = hist;
        if short {
            write_directory(mask, &windows, side);
        } else {
            side.extend(mask);
        }
        for d in hist {
            side.extend(d.to_le_bytes());
        }
        Ok(table)
    }

    fn read(src: &mut &[u8], bits: usize, p: GroupCommitPhaseParams, expanded: bool) -> Result<Self> {
        let mut table = if quarter_slots() {
            Self::read_quarters(src, bits)?
        } else {
            let mask = src.split_off(..DIR_SIZE).ok_or("short high directory")?;
            Self::expanded(mask, bits, expanded)?
        };
        if table.width() != p.group.num_polynomials() {
            return Err("high width".into());
        }
        for d in &mut table.hist {
            *d = u32::from_le_bytes(pop(src)?);
        }
        if table.hist.iter().map(|&d| u64::from(d)).sum::<u64>() != (table.extent() * table.lanes()) as u64 {
            return Err("high histogram total".into());
        }
        let n = 8 * p.outer_compression_plan()?.terminal_coefficients();
        let bytes = src.split_off(..n).ok_or("short high commitment")?;
        parse(p, bytes)?;
        table.com = bytes.to_vec();
        Ok(table)
    }
    // F0906. Test physical slots, then new minus old only on overlaps.
    fn each(&self, mut visit: impl FnMut(usize, u16)) -> Result<()> {
        let t = self.lanes();
        let w = self.words.as_ref().ok_or("missing high table")?;
        let mut step = |i: usize, d: i32| -> Result<()> {
            if !(-127..=127).contains(&d) {
                return Err("signed high interval".into());
            }
            visit(i, (d + 127) as u16);
            Ok(())
        };
        for (i, &v) in w[..self.active * t].iter().enumerate() {
            step(i, i32::from(v))?;
        }
        for (k, &(a, b)) in self.links.iter().enumerate() {
            for i in 0..t {
                step(
                    (self.active + k) * t + i,
                    i32::from(w[b * t + i]) - i32::from(w[a * t + i]),
                )?;
            }
        }
        Ok(())
    }
    fn range(&self, ch: &mut impl ShiftChannel, reads: &mut SlotReads) -> Result<()> {
        let n = self.extent() * self.lanes();
        let z = match ShiftWork::read()? {
            Some(w) if w.joint => reads.early_shifts.ok_or("missing early slot shift")?[1],
            w => {
                if let Some(job) = w {
                    job.charge(ch, "slots", n)?;
                }
                ext_challenge(ch, site(12000, 0))?
            }
        };
        let mut leaves = self.words.as_ref().map(|_| vec![127u16; n]);
        if let Some(v) = &mut leaves {
            self.each(|i, d| v[i] = d)?;
        }
        let (x, h, root, _) = product_tree(ch, 12001, n.ilog2() as usize, z, leaves.as_deref(), true)?;
        if eval_hist(&self.hist, z) != root {
            return Err("high histogram product".into());
        }
        let cut = self.lanes().ilog2() as usize;
        let eq = sc::equality(&x[cut..]);
        let mut weights = eq[..self.active].to_vec();
        for (&(a, b), &v) in self.links.iter().zip(&eq[self.active..]) {
            weights[a] -= v;
            weights[b] += v;
        }
        let id = reads.claims.len();
        reads.claims.push(z - h - el(127));
        reads.terms.push(SlotTerm {
            time: sc::equality(&x[..cut]),
            coeff: weights.into_iter().enumerate().map(|(s, a)| (s, id, a)).collect(),
        });
        Ok(())
    }
}

// Each term shares its time weights. The claim number selects
// which claim to charge before independently mixing the fixed claims.
struct SlotTerm {
    time: Vec<E>,
    coeff: Vec<(usize, usize, E)>, // (slot, claim number, coefficient)
}
impl SlotTerm {
    fn new(time: &[E]) -> Self {
        Self {
            time: time.to_vec(),
            coeff: vec![],
        }
    }
    fn add(&mut self, table: &SlotTable, plane: usize, id: usize, mix: E, c: &[E]) {
        let k = mix * el(1 << 16);
        self.coeff
            .extend(table.planes[plane].iter().map(|&(j, s)| (s, id, k * c[j])));
    }
}

#[derive(Default)]
struct SlotReads {
    early_shifts: Option<[E; 2]>,
    claims: Vec<E>,
    terms: Vec<SlotTerm>,
}
impl SlotReads {
    fn send(
        &mut self,
        ch: &mut impl ProofChannel,
        which: usize,
        table: &SlotTable,
        terms: Vec<SlotTerm>,
        n: usize,
    ) -> Result<Vec<E>> {
        let mut terms = table.partition(terms);
        let mut values = vec![E::zero(); n];
        let t = table.lanes();
        for term in &mut terms {
            for (s, id, c) in &mut term.coeff {
                if let Some(w) = &table.words {
                    values[*id] += *c * slot_dot(&w[*s * t..][..t], &term.time);
                }
                *id += self.claims.len();
            }
        }
        if !values.is_empty() {
            exchange_extension_group::<F, E, _>(ch, site(12100, which), &mut values)?;
        }
        self.terms.extend(terms);
        self.claims.extend_from_slice(&values);
        Ok(values)
    }
    // Only the combined correction is used before each ordinary
    // sumcheck. The two terminal checks need separate full values.
    fn early(&mut self, ch: &mut impl ProofChannel, table: &SlotTable, terms: Vec<SlotTerm>) -> Result<E> {
        Ok(self.send(ch, 0, table, terms, 1)?[0])
    }
    fn terminal(
        &mut self,
        ch: &mut impl ProofChannel,
        table: &SlotTable,
        planes: std::ops::Range<usize>,
        col: &[E],
        time: &[E],
    ) -> Result<Vec<E>> {
        let mut term = SlotTerm::new(time);
        let mut indices = vec![];
        for j in planes.clone() {
            if !table.planes[j].is_empty() {
                term.add(table, j, indices.len(), E::one(), col);
                indices.push(j - planes.start);
            }
        }
        let values = self.send(ch, 1, table, vec![term], indices.len())?;
        let mut out = vec![E::zero(); planes.len()];
        for (i, y) in indices.into_iter().zip(values) {
            out[i] = y;
        }
        Ok(out)
    }
    fn reduce(mut self, ch: &mut impl ShiftChannel, table: &SlotTable) -> Result<SlotPoint> {
        let start = Instant::now();
        let nclaims = self.claims.len();
        table.range(ch, &mut self)?;
        let range = start.elapsed().as_nanos();
        let mix = ext_challenges::<E, _>(ch, site(12101, 0), self.claims.len())?;
        let mut goal = dot(&mix, &self.claims);
        let t = table.lanes();
        let mut x = vec![];
        for term in &mut self.terms {
            for (_, id, v) in &mut term.coeff {
                *v *= mix[*id];
            }
        }
        // F0792 with axes exchanged. The time rounds use only one
        // projected vector per query, even for the difference tree.
        let mut pairs = vec![];
        if let Some(w) = &table.words {
            pairs = vec![[E::zero(); 2]; self.terms.len() * t];
            pairs
                .par_chunks_exact_mut(t)
                .zip(&self.terms)
                .for_each(|(v, term)| {
                    for (p, &a) in v.iter_mut().zip(&term.time) {
                        p[1] = a;
                    }
                    for &(s, _, c) in &term.coeff {
                        for (&h, p) in w[s * t..][..t].iter().zip(v.iter_mut()) {
                            if h != 0 {
                                p[0] += el(i64::from(h)) * c;
                            }
                        }
                    }
                });
        }
        let projected = pairs.len();
        let low = t.ilog2() as usize;
        let slots = K * table.parts();
        slot_rounds(ch, 12102, &mut goal, &mut x, pairs, low)?;
        let time = sc::equality(&x);
        let mut c = vec![E::zero(); slots * table.width()];
        for term in &self.terms {
            let z = dot(&time, &term.time);
            for &(s, _, a) in &term.coeff {
                c[s] += a * z;
            }
        }
        // F0784 and F0794. Restore each signed word at the same
        // time point. Only now can the slot coordinates be drawn.
        let pairs = if let Some(w) = &table.words {
            w.par_chunks_exact(t)
                .zip(c.par_iter())
                .map(|(v, &a)| [slot_dot(v, &time), a])
                .collect()
        } else {
            vec![]
        };
        let folded = slot_rounds(ch, 12102, &mut goal, &mut x, pairs, table.bits - low)?;
        let mut y = vec![E::zero(); table.width()];
        if table.words.is_some() {
            for (a, v) in y.iter_mut().zip(folded) {
                *a = v[0];
            }
        }
        exchange_extension_group::<F, E, _>(ch, site(12103, 0), &mut y)?;
        let col = sc::equality(&x[low..]);
        for (a, &v) in c.chunks_exact(slots).zip(&y) {
            goal -= dot(&col, a) * v;
        }
        if goal != E::zero() {
            return Err("high terminal equation".into());
        }
        eprintln!(
            "high range {} sumcheck {} claims {} slots {} links {} projected {}",
            range,
            start.elapsed().as_nanos() - range,
            nclaims,
            table.active,
            table.links.len(),
            projected
        );
        if table.windows.is_some() {
            let count: usize = self.terms.iter().map(|t| t.coeff.len()).sum();
            eprintln!(
                "quarter lanes {t} parts {} width {} coefficients {count}",
                self.terms.len(),
                table.width()
            );
        }
        Ok((x, y))
    }
}
type SlotPoint = (Vec<E>, Vec<E>);
fn slot_dot(d: &[i16], wt: &[E]) -> E {
    d.iter().zip(wt).fold(
        E::zero(),
        |v, (&a, &w)| if a == 0 { v } else { v + el(i64::from(a)) * w },
    )
}
fn slot_rounds(
    ch: &mut impl ProofChannel,
    stage: u32,
    goal: &mut E,
    x: &mut Vec<E>,
    mut pairs: Vec<[E; 2]>,
    rounds: usize,
) -> Result<Vec<[E; 2]>> {
    for _ in 0..rounds {
        let mut m = [E::zero(); 2];
        for ab in pairs.chunks_exact(2) {
            let d = sample(ab[0], ab[1]);
            m[0] += ab[0][0] * ab[0][1];
            m[1] += d[0] * d[1];
        }
        let r = sc::round(ch, stage, x.len(), &mut m, goal)?;
        for i in 0..pairs.len() / 2 {
            pairs[i] = line(pairs[2 * i], pairs[2 * i + 1], r);
        }
        pairs.truncate(pairs.len() / 2);
        x.push(r);
    }
    Ok(pairs)
}

// Fresh transcripts at every check. Deliberately perturb the early
// sum or terminal read without changing the signed witness.
#[test]
fn high_queries() -> Result<()> {
    let mut mask = vec![0u8; DIR_SIZE];
    for j in [2, 4, 8] {
        mask[j * (K / 8) + 3] = 4;
    }
    mask[BASE_QA * (K / 8) + 15] = 128;
    let mut d = SlotTable::layout(&mask, 16)?;
    assert_eq!(d.links, vec![(0, 1)]);
    assert_eq!(d.planes[BASE_QA], vec![(127, 3)]);
    let t = d.height();
    let mut words = vec![0i16; slot_width(16) << 16];
    for i in 0..t {
        words[i] = if i % 2 == 0 { -127 } else { 127 };
        words[t + i] = words[i] / 2;
        words[2 * t + i] = i as i16 - 31;
        words[3 * t + i] = if i == 10 { -63 } else { 0 };
    }
    d.words = Some(Arc::new(words));
    let mut hist = [0u32; LEVELS];
    d.each(|_, k| hist[k as usize] += 1)?;
    hist[127] += ((d.extent() - d.active - d.links.len()) * t) as u32;
    d.hist = hist;
    let inputs = |d: &SlotTable| {
        let mut r = SlotTerm::new(&vec![el(11); t]);
        r.add(d, BASE_QA, 0, el(-3), &[el(7); 128]);
        r.add(d, 8, 0, el(6), &[el(1); K]);
        vec![r]
    };
    let time = sc::equality(&[el(2); 6]);
    let col = sc::equality(&[el(-5); 10]);
    let mut proof = vec![];
    let mut expected = None;
    for fault in [None, Some(0usize), Some(1)] {
        let mut ch = new_prover_channel(b"test/high-reads");
        let mut r = SlotReads::default();
        let mixed = r.early(&mut ch, &d, inputs(&d))?;
        assert_eq!(mixed, el(11 * 65536 * (3 * 7 * 63 + 6 * 32)));
        let a = r.terminal(&mut ch, &d, 0..BASE_QA, &col, &time)?;
        assert_eq!(
            a[2],
            el(65536) * col[26] * slot_dot(&d.words.as_ref().unwrap()[..t], &time)
        );
        if let Some(j) = fault {
            r.claims[j] += E::one();
            assert_eq!(
                r.reduce(&mut ch, &d).unwrap_err().to_string(),
                "high terminal equation"
            );
        } else {
            let out = r.reduce(&mut ch, &d)?;
            for (v, w) in out.1.iter().zip(d.words.as_ref().unwrap().chunks_exact(1 << 16)) {
                assert_eq!(*v, slot_dot(w, &sc::equality(&out.0)));
            }
            expected = Some(out);
            proof = ch.narg_string().to_vec();
        }
    }
    let mut words = d.words.take().unwrap();
    let mut ch = new_verifier_channel(b"test/high-reads", &proof);
    let mut r = SlotReads::default();
    r.early(&mut ch, &d, inputs(&d))?;
    r.terminal(&mut ch, &d, 0..BASE_QA, &col, &time)?;
    assert_eq!(expected.unwrap(), r.reduce(&mut ch, &d)?);
    ch.check_eof()?;
    Arc::make_mut(&mut words)[t] = 1; // 1-(-127) is out of bounds.
    d.words = Some(words);
    assert!(d.each(|_, _| {}).is_err());
    Ok(())
}
#[test]
fn directory_exclusions() {
    let mut mask = vec![0u8; DIR_SIZE];
    assert_eq!(SlotTable::layout(&mask, 16).unwrap().active, 0);
    for i in [
        0,
        BASE_QA * (K / 8) + 48 * 16,
        BASE_QA * (K / 8) + ((BODY - 1) * 120 + 72) * 16 - 1,
    ] {
        mask[i] = 1;
        assert!(SlotTable::layout(&mask, 16).is_err());
        mask[i] = 0;
    }
    for i in 1..=9 {
        mask[2 * i * (K / 8)..(2 * i + 1) * (K / 8)].fill(255);
    }
    assert!(SlotTable::layout(&mask, 16).is_err());
    for i in 10..=12 {
        mask[2 * i * (K / 8)..(2 * i + 1) * (K / 8)].fill(255);
    }
    assert!(SlotTable::layout(&mask, 18).is_err());
    assert_eq!(SlotTable::layout(&mask, 20).unwrap().links.len(), 11 * K);
}

#[test]
fn slack_tiles() -> Result<()> {
    let mut mask = vec![0u8; DIR_SIZE];
    let set = |m: &mut [u8], h: usize, g: usize| {
        let id = h * 128 + g;
        m[SlotTable::carry_byte(3, id)] |= 1 << (id % 8);
    };
    mask[2 * (K / 8) + 1] = 1;
    for (h, g) in [(0, 0), (5, 64), (15, 127)] {
        set(&mut mask, h, g);
    }
    assert!(SlotTable::expanded(&mask, 20, false).is_err());
    assert!(SlotTable::expanded(&mask, 18, true).is_err());
    let mut d = SlotTable::expanded(&mask, 20, true)?;
    assert_eq!(d.active, 7);
    assert_eq!(d.carries[3], [(0, 0, 1), (5, 64, 3), (15, 127, 5)]);
    assert!(d.planes[BASE_QA + 3 * 120 + 48..BASE_QA + 3 * 120 + 72]
        .iter()
        .all(Vec::is_empty));
    let pt = ((0..23).map(|j| el(2 * j - 9)).collect::<Vec<_>>(), el(-19));
    let mut terms = vec![];
    assert!(d.carry_terms(3, None, &mut terms).is_err());
    assert_eq!(d.carry_terms(0, None, &mut terms)?, E::zero());
    let shift = d.carry_terms(3, Some(&pt), &mut terms)?;
    assert_eq!(terms.len(), 1);
    // Rebuild the sum directly, using the unsplit address and
    // unsigned digits. Include a pair of identically zero carries.
    let mut words = vec![0i16; d.active * 1024];
    let mut direct = E::zero();
    let weight = |i: usize| {
        pt.0.iter().enumerate().fold(E::one(), |u, (j, &x)| {
            u * if i & (1 << j) == 0 { E::one() - x } else { x }
        })
    };
    for &(h, g, s) in &d.carries[3] {
        for side in 0..2 {
            for j in 0..1024 {
                let digit = if h == 0 {
                    0
                } else {
                    ((j * 89 + h + side) % 255) as i16
                };
                words[(s + side) * 1024 + j] = digit - 127;
                let addr = (16 + h + side * 16) * 131072 + g * 1024 + j;
                direct += weight(addr) * pt.1 * el(65536 * i64::from(digit));
            }
        }
    }
    let got = terms[0].coeff.iter().fold(shift, |v, &(s, id, k)| {
        assert_eq!(id, 0);
        v + k * slot_dot(&words[s * 1024..][..1024], &terms[0].time)
    });
    assert_eq!(got, direct);
    d.words = Some(Arc::new(words));
    d.each(|_, _| {})?;
    Arc::get_mut(d.words.as_mut().unwrap()).unwrap()[1024] = 128;
    assert!(d.each(|_, _| {}).is_err());
    mask[SlotTable::carry_byte(3, 2048)] = 1;
    assert!(SlotTable::expanded(&mask, 20, true).is_err());
    // Physical slots and the separate virtual difference extent.
    for (count, layers) in [(8, 3), (12, 3)] {
        let mut mask = vec![0u8; DIR_SIZE];
        for j in 1..=count {
            mask[2 * j * (K / 8)..(2 * j + 1) * (K / 8)].fill(255);
        }
        for i in 0..layers {
            let k = SlotTable::carry_byte(i, 0);
            mask[k..k + 256].fill(255);
        }
        assert!(SlotTable::expanded(&mask, 20, true).is_err());
    }
    Ok(())
}

// Window boundaries, forbidden carries, missing neighbors, incomplete nibbles,
// and excess sizes. Decoding must consume the directory and no histogram.
#[test]
fn short_directory() -> Result<()> {
    let mut mask = vec![0u8; DIR_SIZE];
    mask[2 * (K / 8)] = 1;
    mask[4 * (K / 8)] = 1;
    mask[8 * (K / 8)] = 1;
    mask[SlotTable::carry_byte(0, 0)] = 1;
    mask[SlotTable::carry_byte(27, 2047)] = 128;
    let mut buf = vec![];
    write_directory(mask.clone(), &[5, 12, 15], &mut buf);
    for i in 0..buf.len() {
        assert!(SlotTable::read_quarters(&mut &buf[..i], 20).is_err());
    }
    assert!(SlotTable::read_quarters(&mut &buf[..], 18).is_err());
    for (i, v) in [(133, 128), (134, 0), (buf.len() - 2, 0xc0), (buf.len() - 1, 0x2f)] {
        let mut bad = buf.clone();
        bad[i] = v;
        assert!(SlotTable::read_quarters(&mut &bad[..], 20).is_err());
    }
    buf.extend([4, 9, 1]);
    let mut src = buf.as_slice();
    let table = SlotTable::read_quarters(&mut src, 20)?;
    assert_eq!(src, [4, 9, 1]);
    assert_eq!(table.lanes(), 256);
    assert_eq!(table.windows.as_deref().unwrap(), [0, 2, 2, 3, 0, 1, 2, 3]);
    assert_eq!(table.links, [(1, 2)]);
    assert_eq!(table.carries[0], [(0, 0, 8)]);
    assert_eq!(table.carries[27], [(15, 127, 16)]);
    assert_eq!(table.active, 24);
    assert_eq!(table.width(), 12);
    let mut carry = vec![];
    let pt = ((0..23).map(|i| el(i - 13)).collect::<Vec<_>>(), el(7));
    table.carry_terms(27, Some(&pt), &mut carry)?;
    let terms = table.partition(carry);
    assert_eq!(terms.len(), 4);
    let eq = sc::equality(&pt.0[..10]);
    for (j, term) in terms.iter().enumerate() {
        assert_eq!(term.time, eq[j * 256..][..256]);
        assert_eq!(term.coeff[0].0, 16 + j);
        assert_eq!(term.coeff[1].0, 20 + j);
    }
    mask[SlotTable::carry_byte(27, 2048)] = 1;
    assert!(SlotTable::decode(&mask, 20, true, Some(&[1, 1, 1, 1])).is_err());
    for (n, count) in [(16, 4), (18, 6), (20, 12)] {
        let mut mask = vec![0u8; DIR_SIZE];
        for j in 0..count {
            let k = (2 * j + 1) * (K / 8);
            mask[k..k + K / 8].fill(255);
        }
        // A full physical table cannot also contain 171 scale slots.
        assert!(SlotTable::decode(&mask, n, true, Some(&vec![15; count * K])).is_err());
        let mut ok = vec![15; count * K];
        ok[..228].fill(1);
        SlotTable::decode(&mask, n, true, Some(&ok))?;
        ok[0] = 3;
        assert!(SlotTable::decode(&mask, n, true, Some(&ok)).is_err());
    }
    Ok(())
}

#[test]
fn short_reads() -> Result<()> {
    let mut mask = vec![0u8; DIR_SIZE];
    mask[2 * (K / 8)] = 5;
    mask[4 * (K / 8)] = 1;
    let mut table = SlotTable::decode(&mask, 16, true, Some(&[3, 12, 10]))?;
    assert_eq!(table.links, [(1, 4)]);
    let mut w = vec![0i16; table.width() << 16];
    let lanes = table.lanes();
    let high = [(0, 0), (0, 1), (2, 2), (2, 3)];
    let time = (0..64).map(|i| el(4 * i - 37)).collect::<Vec<_>>();
    let col = (0..K).map(|i| el(i as i64 + 2)).collect::<Vec<_>>();
    let mut direct = E::zero();
    for (s, &(j, v)) in high.iter().enumerate() {
        for i in 0..lanes {
            let h = (10 * s + i) as i16 - 33;
            w[s * lanes + i] = h;
            direct += el(i64::from(h) * 65536) * time[v * lanes + i] * col[j];
        }
    }
    // The scale copy begins in the middle of a former full slot.
    let mut scale = E::zero();
    for i in 0..64 {
        let value = 31004 + 712 * i as i64;
        let digits = scale_digits(value)?;
        for j in 0..3 {
            w[table.active * lanes + 64 * j + i] = digits[j];
        }
        scale += time[i] * el(value - SCALE_OFFSET);
    }
    table.words = Some(Arc::new(w));
    let mut hist = [0u32; LEVELS];
    table.each(|_, d| hist[d as usize] += 1)?;
    hist[127] += ((table.extent() - table.active - table.links.len()) * lanes) as u32;
    table.hist = hist;
    let reads = |ch: &mut _, d: &SlotTable| -> Result<SlotReads> {
        let mut reads = SlotReads::default();
        let mut term = SlotTerm::new(&time);
        term.scale(d, 0, 0, E::one());
        assert_eq!(reads.early(ch, d, vec![term])?, scale);
        assert_eq!(reads.terminal(ch, d, 0..BASE_QA, &col, &time)?[2], direct);
        Ok(reads)
    };
    let mut proof = vec![];
    let mut opened = None;
    for fault in [None, Some(0), Some(1)] {
        let mut ch = new_prover_channel(b"test/quarters");
        let mut r = reads(&mut ch, &table)?;
        if let Some(j) = fault {
            r.claims[j] += E::one();
            assert_eq!(
                r.reduce(&mut ch, &table).unwrap_err().to_string(),
                "high terminal equation"
            );
        } else {
            let out = r.reduce(&mut ch, &table)?;
            let u = sc::equality(&out.0);
            assert_eq!(out.0.len(), 16);
            for (v, w) in out
                .1
                .iter()
                .zip(table.words.as_ref().unwrap().chunks_exact(1 << 16))
            {
                assert_eq!(*v, slot_dot(w, &u));
            }
            opened = Some(out);
            proof = ch.narg_string().to_vec();
        }
    }
    let mut ch = new_verifier_channel(b"test/quarters", &proof);
    let mut r = SlotReads::default();
    table.words = None;
    let mut term = SlotTerm::new(&time);
    term.scale(&table, 0, 0, E::one());
    assert_eq!(r.early(&mut ch, &table, vec![term])?, scale);
    assert_eq!(r.terminal(&mut ch, &table, 0..BASE_QA, &col, &time)?[2], direct);
    assert_eq!(r.reduce(&mut ch, &table)?, opened.unwrap());
    ch.check_eof()?;
    Ok(())
}
