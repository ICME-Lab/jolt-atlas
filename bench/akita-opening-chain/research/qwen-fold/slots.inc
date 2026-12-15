// I0168. The directory and both commitments precede the model draws.
// A slot contains one full signed time vector. Empty slots are allowed.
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
    let profile = GroupCommitPhaseParams::try_from_params(request.key().final_group, &p.schedule.root.params)?;
    Ok(PrecommittedProducer::try_new(
        profile,
        High::committed_source_contract()?,
    )?)
}

const BASE_QA: usize = 2 * STAGES;
const DIR_SIZE: usize = BASE_QA * (K / 8) + BODY * 120 * 16;
const LEVELS: usize = 255;

struct SlotTable {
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
    fn extent(&self) -> usize {
        if self.bits == 20 {
            32768
        } else {
            16384
        }
    }
    fn layout(mask: &[u8], bits: usize) -> Result<Self> {
        if mask.len() != DIR_SIZE {
            return Err("high directory length".into());
        }
        let mut table = Self {
            planes: vec![],
            links: vec![],
            carries: vec![vec![]; BODY],
            active: 0,
            bits,
            hist: [0; LEVELS],
            words: None,
            com: vec![],
        };
        let mut prev = [None; K];
        for (j, row) in mask[..BASE_QA * (K / 8)]
            .chunks_exact(K / 8)
            .chain(mask[BASE_QA * (K / 8)..].chunks_exact(16))
            .enumerate()
        {
            let mut entries = vec![];
            let forbidden = j == 0 || (j >= BASE_QA && (48..72).contains(&((j - BASE_QA) % 120)));
            let state = j < BASE_QA && j % 2 == 0;
            for c in 0..8 * row.len() {
                if row[c / 8] & (1 << (c % 8)) == 0 {
                    if state {
                        prev[c] = None;
                    }
                    continue;
                }
                if forbidden {
                    return Err("forbidden high channel".into());
                }
                let slot = table.active;
                table.active += 1;
                if table.active > slot_width(bits) * K {
                    return Err("high slot capacity".into());
                }
                if state {
                    if let Some(old) = prev[c].replace(slot) {
                        table.links.push((old, slot));
                    }
                }
                entries.push((c, slot));
            }
            table.planes.push(entries);
        }
        if table.active + table.links.len() > table.extent() {
            return Err("high difference capacity".into());
        }
        Ok(table)
    }

    // I0183. Offsets 48..63 in each QA mask were forbidden. Decode
    // them separately, without ever creating Q/K remainder corrections.
    fn carry_byte(layer: usize, id: usize) -> usize {
        BASE_QA * (K / 8) + (120 * layer + 48) * 16 + id / 8
    }
    fn expanded(mask: &[u8], bits: usize, enabled: bool) -> Result<Self> {
        if !enabled || bits != 20 || mask.len() != DIR_SIZE {
            return Self::layout(mask, bits);
        }
        let mut clean = mask.to_vec();
        for i in 0..BODY {
            let j = Self::carry_byte(i, 0);
            clean[j..j + 256].fill(0);
        }
        let mut table = Self::layout(&clean, bits)?;
        for i in 0..BODY {
            for id in 0..2048 {
                if mask[Self::carry_byte(i, id)] & (1 << (id % 8)) != 0 {
                    table.carries[i].push((id / 128, id % 128, table.active));
                    table.active += 2;
                }
            }
        }
        if table.active + table.links.len() > table.extent() {
            return Err("carry difference capacity".into());
        }
        table.reserve_scales()?;
        Ok(table)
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
                term.coeff.push((first + side, 0, k));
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
        let mut offset = 0;
        for (j, plane) in data.iter().enumerate() {
            let width = if j < BASE_QA { K } else { 128 };
            if j >= BASE_QA && (48..72).contains(&((j - BASE_QA) % 120)) && !plane.is_empty() {
                return Err("forbidden high channel".into());
            }
            for &e in *plane {
                let c = idx(e) % width;
                mask[offset + c / 8] |= 1 << (c % 8);
            }
            offset += width / 8;
        }
        if offset != DIR_SIZE {
            return Err("high plane count".into());
        }
        for (i, id, _) in q.carries() {
            mask[Self::carry_byte(i, id)] |= 1 << (id % 8);
        }
        let mut table = Self::expanded(&mask, bits, qa::expanded())?;
        let t = table.height();
        let mut words = vec![0i16; slot_width(bits) << bits];
        for (j, (plane, map)) in data.into_iter().zip(&table.planes).enumerate() {
            let width = if j < BASE_QA { K } else { 128 };
            let mut indices = [0; K];
            for &(c, s) in map {
                indices[c] = s;
            }
            for &e in plane {
                words[indices[idx(e) % width] * t + idx(e) / width] = val(e) as i16;
            }
        }
        for ((i, id, row), &(h, g, first)) in q.carries().zip(table.carries.iter().flatten()) {
            if h * 128 + g != id || row.len() != 2 * t || table.carries[i].is_empty() {
                return Err("slack carry layout".into());
            }
            for (v, &d) in words[first * t..][..2 * t].iter_mut().zip(row) {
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
        side.extend(mask);
        for d in hist {
            side.extend(d.to_le_bytes());
        }
        Ok(table)
    }

    fn read(src: &mut &[u8], bits: usize, p: GroupCommitPhaseParams, expanded: bool) -> Result<Self> {
        let mask = src.split_off(..DIR_SIZE).ok_or("short high directory")?;
        let mut table = Self::expanded(mask, bits, expanded)?;
        for d in &mut table.hist {
            *d = u32::from_le_bytes(pop(src)?);
        }
        if table.hist.iter().map(|&d| u64::from(d)).sum::<u64>() != (table.extent() * table.height()) as u64 {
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
        let t = self.height();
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
    fn range(&self, ch: &mut impl ProofChannel, reads: &mut SlotReads) -> Result<()> {
        let z = ext_challenge(ch, site(12000, 0))?;
        let n = self.extent() * self.height();
        let mut leaves = self.words.as_ref().map(|_| vec![127u16; n]);
        if let Some(v) = &mut leaves {
            self.each(|i, d| v[i] = d)?;
        }
        let (x, h, root, _) = product_tree(ch, 12001, n.ilog2() as usize, z, leaves.as_deref(), true)?;
        if eval_hist(&self.hist, z) != root {
            return Err("high histogram product".into());
        }
        let cut = self.bits - 10;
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
    claims: Vec<E>,
    terms: Vec<SlotTerm>,
}
impl SlotReads {
    fn send(
        &mut self,
        ch: &mut impl ProofChannel,
        which: usize,
        table: &SlotTable,
        mut terms: Vec<SlotTerm>,
        n: usize,
    ) -> Result<Vec<E>> {
        let mut values = vec![E::zero(); n];
        let t = table.height();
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
    fn reduce(mut self, ch: &mut impl ProofChannel, table: &SlotTable) -> Result<SlotPoint> {
        let start = Instant::now();
        let nclaims = self.claims.len();
        table.range(ch, &mut self)?;
        let range = start.elapsed().as_nanos();
        let mix = ext_challenges::<E, _>(ch, site(12101, 0), self.claims.len())?;
        let mut goal = dot(&mix, &self.claims);
        let t = table.height();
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
            pairs.par_chunks_exact_mut(t).zip(&self.terms).for_each(|(v, term)| {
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
        slot_rounds(ch, 12102, &mut goal, &mut x, pairs, table.bits - 10)?;
        let time = sc::equality(&x);
        let mut c = vec![E::zero(); K * slot_width(table.bits)];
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
        let folded = slot_rounds(ch, 12102, &mut goal, &mut x, pairs, 10)?;
        let mut y = vec![E::zero(); slot_width(table.bits)];
        if table.words.is_some() {
            for (a, v) in y.iter_mut().zip(folded) {
                *a = v[0];
            }
        }
        exchange_extension_group::<F, E, _>(ch, site(12103, 0), &mut y)?;
        let col = sc::equality(&x[table.bits - 10..]);
        for (a, &v) in c.chunks_exact(K).zip(&y) {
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
            assert_eq!(r.reduce(&mut ch, &d).unwrap_err().to_string(), "high terminal equation");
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
                let digit = if h == 0 { 0 } else { ((j * 89 + h + side) % 255) as i16 };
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
