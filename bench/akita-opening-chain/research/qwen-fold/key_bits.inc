// I0166. Two adjacent bit planes share 512 head slots. Commit the
// original bit values. A fresh parity challenge lets the state reader
// use one multilinear table, independent of the number of bit planes.
const SELECTED_TAG: &[u8] = b"atlas/qwen3-q10/57-norm-product-residual/s16/selected/v1";
const HEADS: usize = 512;

struct AddressClaim {
    words: Option<Arc<Vec<i16>>>,
    values: Vec<E>,
    heads: Vec<E>,
    times: Vec<E>,
    mix: Vec<E>,
    wires: Vec<[E; 2]>,
}

impl AddressClaim {
    fn start(&mut self, ch: &mut impl ProofChannel) -> Result<E> {
        let n = self.values.len() / 2;
        self.mix = ext_challenges::<E, _>(ch, site(3020, 0), n + 1)?;
        let odd = self.mix[n];
        if let Some(words) = &self.words {
            let size = K * self.times.len();
            if words.len() != n * size || self.heads.len() != HEADS {
                return Err("bad address layout".into());
            }
            self.wires = (0..size)
                .into_par_iter()
                .with_min_len(2048)
                .map(|i| {
                    let w = self.times[i / K] * self.heads[i % HEADS];
                    let v = (0..n).fold(E::zero(), |s, j| {
                        s + if words[j * size + i] == 0 {
                            E::zero()
                        } else {
                            self.mix[j] * el(i64::from(words[j * size + i]))
                        }
                    });
                    [v, if i % K >= HEADS { odd * w } else { w }]
                })
                .collect();
        }
        Ok(self
            .values
            .chunks_exact(2)
            .zip(&self.mix)
            .fold(E::zero(), |a, (v, &r)| a + r * (v[0] + odd * v[1])))
    }
    fn add(&self, msg: &mut [E; 3], k: usize) {
        if self.wires.is_empty() {
            return;
        }
        let m = self
            .wires
            .par_chunks_exact(2)
            .with_min_len(512)
            .map(|p| {
                let [a, b] = p[0];
                let [c, d] = sample(p[0], p[1]);
                let third = if k < 10 {
                    E::zero()
                } else {
                    let [x, y] = sample(p[1], [c, d]);
                    x * y
                };
                [a * b, c * d, third]
            })
            .reduce(|| [E::zero(); 3], plus);
        *msg = plus(*msg, m);
    }
    fn step(&mut self, r: E) {
        if self.wires.is_empty() {
            return;
        }
        if self.wires.len() >= 16384 {
            self.wires = self
                .wires
                .par_chunks_exact(2)
                .with_min_len(512)
                .map(|p| line(p[0], p[1], r))
                .collect();
        } else {
            let n = self.wires.len() / 2;
            for i in 0..n {
                self.wires[i] = line(self.wires[2 * i], self.wires[2 * i + 1], r);
            }
            self.wires.truncate(n);
        }
    }
    fn append(&self, out: &mut Vec<E>, c: &[E], time: &[E]) {
        if let Some(words) = &self.words {
            out.extend(
                words
                    .par_chunks_exact(K * time.len())
                    .map(|x| read_at(x, c, time))
                    .collect::<Vec<_>>(),
            );
        } else {
            out.resize(out.len() + self.values.len() / 2, E::zero());
        }
    }
    fn close(&self, values: &[E], c: &[E], time: &[E]) -> E {
        let (coins, &[odd]) = self.mix.split_at(values.len()) else {
            unreachable!()
        };
        dot(values, coins)
            * dot(time, &self.times)
            * (dot(&c[..HEADS], &self.heads) + odd * dot(&c[HEADS..], &self.heads))
    }
}
