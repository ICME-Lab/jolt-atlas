// I0165. A Q/K row occupies one of 1024 state columns at each time.
// The eight committed words are signed encodings of unsigned R16 values.
// Four more leaves are read as virtual distances at the range terminal.
const ROW_TAG: &[u8] = b"atlas/qwen3-q10/57-norm-product-residual/s16/rows/v1";
const ROW_WORDS: usize = 8;

struct NormRows {
    words: Arc<Vec<i16>>,
    low: Vec<u16>,
}

impl NormRows {
    fn digits(s: i64) -> Result<[u16; 12]> {
        Self::encode(s, false)
    }
    fn encode(s: i64, residual: bool) -> Result<[u16; 12]> {
        let (factor, bits) = if residual { (4, 56) } else { (32, 53) };
        if !(0..=1 << bits).contains(&s) {
            return Err("norm row energy".into());
        }
        let h = (factor * s + 4295).isqrt();
        let q = ((1 << 31) + h) / (2 * h);
        let a = factor * s + 4295 - h * h;
        let c = (1 << 31) + h - 2 * q * h;
        let mut w = [0u16; 12];
        w[..4].copy_from_slice(&[
            (h % 16384) as u16,
            u16::try_from(h / 16384)?,
            (q % 256) as u16,
            u16::try_from(q / 256)?,
        ]);
        for (i, d) in [a, 2 * h - a, c, 2 * h - 1 - c].into_iter().enumerate() {
            let d = u32::try_from(d)?;
            w[4 + i] = (d >> 16) as u16;
            w[8 + i] = d as u16;
        }
        Ok(w)
    }

    fn make(t: usize, energy: impl Fn(usize, usize) -> i64, steps: &[Step], hist: &mut [u32]) -> Result<Self> {
        let n = t * K;
        let mut words = vec![0_i16; ROW_WORDS * n];
        let mut low = vec![0u16; 4 * n];
        let dummy = Self::digits(0)?;
        for i in 0..t {
            for j in 0..K {
                let w = if j < 24 * BODY {
                    Self::digits(energy(j, i))?
                } else if let Some(step) = steps.get(j - NORM_START) {
                    Self::encode(step.s[i], true)?
                } else {
                    dummy
                };
                for (p, v) in w.into_iter().enumerate() {
                    hist[usize::from(v)] += 1;
                    if p < ROW_WORDS {
                        words[p * n + i * K + j] = (i64::from(v) - H) as i16;
                    } else {
                        low[(p - ROW_WORDS) * n + i * K + j] = v;
                    }
                }
            }
        }
        Ok(Self {
            words: Arc::new(words),
            low,
        })
    }
}

struct RowRead<const N: usize> {
    target: E,
    time: Vec<E>,
    col: Vec<E>,
    weights: [E; N],
}

impl<const N: usize> RowRead<N> {
    fn get(
        ch: &mut impl ProofChannel,
        stage: u32,
        t: usize,
        z: E,
        src: Option<&[u16]>,
        product: &mut E,
    ) -> Result<Self> {
        let b = (K * t).ilog2() as usize;
        let (point, claim, root, _) = product_tree(ch, stage, b + N.ilog2() as usize, z, src, true)?;
        *product *= root;
        Ok(Self {
            target: z - claim,
            col: sc::equality(&point[..10]),
            time: sc::equality(&point[10..b]),
            weights: sc::equality(&point[b..]).try_into().map_err(|_| "row shape")?,
        })
    }
    fn at(&self, c: &[E], time: &[E]) -> E {
        dot(c, &self.col) * dot(time, &self.time)
    }
}

// Range leaves 120..144 cross the tree boundary at 128. Keep the
// distinct time vectors on both sides through the state terminal.
struct ScaleRead {
    col: [E; 24],
    time: [Vec<E>; 2],
}

impl ScaleRead {
    fn at(&self, j: usize, i: usize) -> E {
        self.col[j] * self.time[usize::from(j >= 8)][i]
    }
    fn project(&self, c: &[E], time: &[E]) -> E {
        dot(&self.col[..8], &c[..8]) * dot(&self.time[0], time)
            + dot(&self.col[8..], &c[8..]) * dot(&self.time[1], time)
    }
}

type RowWire = [E; 7];
struct RowCheck {
    words: Option<Arc<Vec<i16>>>,
    short: RowRead<8>,
    low: RowRead<4>,
    scales: Vec<ScaleRead>,
    address: Option<AddressClaim>,
    counts: Vec<CountRead>,
    high: SlotReads,
    copy: Option<ScaleCopy>,
    target: E,
    mix: [E; 3],
    wires: Vec<RowWire>,
}

impl RowCheck {
    fn ranges(ch: &mut impl ProofChannel, t: usize, z: E, rows: Option<&NormRows>, prod: &mut E) -> Result<Self> {
        let raw = rows.map(|rows| {
            rows.words
                .par_iter()
                .map(|&v| (i64::from(v) + H) as u16)
                .collect::<Vec<_>>()
        });
        let short = RowRead::get(ch, 8300, t, z, raw.as_deref(), prod)?;
        let low = RowRead::get(ch, 8340, t, z, rows.map(|r| r.low.as_slice()), prod)?;
        Ok(Self {
            words: rows.map(|r| Arc::clone(&r.words)),
            short,
            low,
            scales: Vec::with_capacity(BODY),
            address: None,
            counts: vec![],
            high: SlotReads::default(),
            copy: None,
            target: E::zero(),
            mix: [E::zero(); 3],
            wires: vec![],
        })
    }

    // F0852. The energy contribution has already been proved against
    // the raw QK planes. All remaining expressions have degree at most
    // two in the limbs, times one public multilinear weight.
    fn linear(&self, x: [E; 8]) -> [E; 4] {
        [
            dot(&self.short.weights, &x),
            dot(&self.low.weights, &x[4..]) * el(65536),
            x[0] + el(16384) * x[1],
            x[2] + el(256) * x[3],
        ]
    }

    fn eval(&self, w: RowWire) -> E {
        let [r, m, h, q, u, v, p] = w;
        let [a, b, c, d] = self.low.weights;
        let f = (a - b) * (el(4295) - h * h)
            + twice_row(b * h)
            + (c - d) * (el(1 << 31) + h - twice_row(q * h))
            + d * (twice_row(h) - E::one());
        u * r + v * (f - m) + p * q
    }

    fn start(&mut self, ch: &mut impl ProofChannel) -> Result<E> {
        // The state anchor includes the complete attention reduction.
        if self.scales.len() != BODY {
            return Err("missing QK scale projections".into());
        }
        self.mix = ext_challenges::<E, _>(ch, site(3000, STAGES + 1), 3)?
            .try_into()
            .map_err(|_| "row coins")?;
        let [u, v, p] = self.mix;
        let n = self.short.time.len() * K;
        if let Some(words) = self.words.as_ref() {
            self.wires = (0..n)
                .into_par_iter()
                .with_min_len(1024)
                .map(|i| {
                    let (r, j) = (i / K, i % K);
                    let [l, m, h, q] = self.linear(std::array::from_fn(|k| el(i64::from(words[k * n + i]) + H)));
                    let s = if j < 24 * BODY {
                        let a = &self.scales[j / 24];
                        p * a.at(j % 24, r)
                    } else if let Some(copy) = self.copy.as_ref().filter(|_| j < NORM_START + STAGES) {
                        copy.rows[j - NORM_START] * copy.time[r]
                    } else {
                        E::zero()
                    };
                    [
                        l,
                        m,
                        h,
                        q,
                        u * self.short.col[j] * self.short.time[r],
                        v * self.low.col[j] * self.low.time[r],
                        s,
                    ]
                })
                .collect();
        }
        let keys = match &mut self.address {
            Some(a) => a.start(ch)?,
            None => E::zero(),
        };
        Ok(u * self.short.target + v * self.low.target + p * self.target + keys)
    }

    fn add_message(&self, msg: &mut [E; 3], k: usize, goal: E) {
        if self.wires.is_empty() {
            return;
        }
        if let Some(a) = &self.address {
            a.add(msg, k);
        }
        // The ordinary state message has no cubic term on columns.
        // The caller has already removed any histogram endpoint sum.
        let [a, b, c, d] = self
            .wires
            .par_chunks_exact(2)
            .with_min_len(512)
            .map(|w| {
                let t = sample(w[0], w[1]);
                [
                    self.eval(w[0]),
                    self.eval(w[1]),
                    self.eval(t),
                    self.eval(sample(w[1], t)),
                ]
            })
            .reduce(|| [E::zero(); 4], plus);
        if k < 10 {
            msg[2] = msg[0] + el(3) * (msg[1] - (goal - (a + b) - msg[0]));
        }
        msg[0] += a;
        msg[1] += c;
        msg[2] += d;
    }

    fn step(&mut self, p: E) {
        if let Some(a) = &mut self.address {
            a.step(p);
        }
        if self.wires.len() >= 16384 {
            self.wires = self
                .wires
                .par_chunks_exact(2)
                .with_min_len(512)
                .map(|w| line(w[0], w[1], p))
                .collect();
        } else {
            let n = self.wires.len() / 2;
            for i in 0..n {
                self.wires[i] = line(self.wires[2 * i], self.wires[2 * i + 1], p);
            }
            self.wires.truncate(n);
        }
    }
    fn append(&self, values: &mut Vec<E>, c: &[E], time: &[E]) {
        if let Some(words) = self.words.as_ref() {
            values.extend(
                words
                    .par_chunks_exact(c.len() * time.len())
                    .map(|x| read_at(x, c, time))
                    .collect::<Vec<_>>(),
            );
        } else {
            values.resize(values.len() + ROW_WORDS, E::zero());
        }
        if let Some(a) = &self.address {
            a.append(values, c, time);
        }
    }
    fn close(&self, value: &[E], c: &[E], time: &[E]) -> E {
        let [u, v, p] = self.mix;
        let [l, m, h, q] = self.linear(std::array::from_fn(|j| value[j] + el(H)));
        let scale = self
            .scales
            .iter()
            .enumerate()
            .fold(E::zero(), |s, (i, a)| s + a.project(&c[24 * i..][..24], time));
        let keys = self
            .address
            .as_ref()
            .map_or(E::zero(), |a| a.close(&value[ROW_WORDS..], c, time));
        let residual = self.copy.as_ref().map_or(E::zero(), |copy| {
            dot(&copy.rows, &c[NORM_START..][..STAGES]) * dot(&copy.time, time)
        });
        keys + self.eval([
            l,
            m,
            h,
            q,
            u * self.short.at(c, time),
            v * self.low.at(c, time),
            p * scale + residual,
        ])
    }
}
fn twice_row(a: E) -> E {
    a + a
}

#[cfg(test)]
#[test]
fn row_extremes() -> Result<()> {
    for s in [
        0,
        1,
        2,
        35,
        65535,
        65536,
        1000000000,
        1000065536,
        (1_i64 << 53) - 1,
        1 << 53,
    ] {
        let a = NormRows::digits(s)?.map(i128::from);
        let h = a[0] + 16384 * a[1];
        let q = a[2] + 256 * a[3];
        let z = 32 * i128::from(s) + 4295;
        assert_eq!(h, z.isqrt());
        assert_eq!(q, ((1_i128 << 31) + h) / (2 * h));
        let u = z - h * h;
        let v = (1_i128 << 31) + h - 2 * q * h;
        for (j, d) in [u, 2 * h - u, v, 2 * h - 1 - v].into_iter().enumerate() {
            assert_eq!(d, 65536 * a[4 + j] + a[8 + j]);
        }
    }
    assert!(NormRows::digits(-1).is_err());
    assert!(NormRows::digits((1 << 53) + 1).is_err());
    Ok(())
}

#[cfg(test)]
#[test]
fn scale_tree_boundary() {
    let a = ScaleRead {
        col: std::array::from_fn(|j| el(j as i64 + 3)),
        time: [vec![el(2), el(13)], vec![el(11), el(-7)]],
    };
    let c = sc::equality(&[el(2), el(3), el(-5), el(11), el(17)]);
    let t = [el(8), el(-7)];
    let mut direct = E::zero();
    for j in 0..24 {
        for i in 0..2 {
            direct += a.at(j, i) * c[j] * t[i];
        }
    }
    assert_eq!(a.at(7, 0), el(20));
    assert_eq!(a.at(8, 0), el(121));
    assert_eq!(a.project(&c[..24], &t), direct);
    assert_ne!(dot(&a.col, &c[..24]) * dot(&a.time[0], &t), direct);
}
