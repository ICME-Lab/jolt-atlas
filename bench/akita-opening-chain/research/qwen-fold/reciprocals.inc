// I0170. The state opening checks the scale's R16 decomposition.
// A second encoding in the high group permits a later, adaptive read.
// Only its decoded field value is used. Its digits never enter the
// signed correction histogram.
const NORM_START: usize = 24 * BODY;
const SCALE_RADIX: i64 = 255;
const SCALE_OFFSET: i64 = 127 * (1 + SCALE_RADIX + SCALE_RADIX * SCALE_RADIX);

struct ScaleCopy {
    rows: Vec<E>,
    time: Vec<E>,
}

fn scale_digits(mut q: i64) -> Result<[i16; 3]> {
    if !(0..SCALE_RADIX.pow(3)).contains(&q) {
        return Err("reciprocal encoding".into());
    }
    Ok(std::array::from_fn(|_| {
        let word = q % SCALE_RADIX - 127;
        q /= SCALE_RADIX;
        word as i16
    }))
}

impl SlotTable {
    fn reserve_scales(&self) -> Result<()> {
        if self.active + 3 * STAGES * self.parts() > self.width() * K * self.parts() {
            return Err("reciprocal slot capacity".into());
        }
        Ok(())
    }
    fn store_scales(&mut self, steps: &[Step]) -> Result<()> {
        self.reserve_scales()?;
        let t = self.height();
        let start = self.active * self.lanes();
        let words = self.words.as_mut().and_then(Arc::get_mut).ok_or("private slots")?;
        for (j, step) in steps.iter().enumerate() {
            for (i, &q) in step.q.iter().enumerate() {
                for (d, value) in scale_digits(q)?.into_iter().enumerate() {
                    words[start + (3 * j + d) * t + i] = value;
                }
            }
        }
        Ok(())
    }
}

impl SlotTerm {
    fn scale(&mut self, table: &SlotTable, j: usize, id: usize, k: E) {
        for (d, base) in [1, SCALE_RADIX, SCALE_RADIX * SCALE_RADIX].into_iter().enumerate() {
            self.coeff
                .push((table.active + (3 * j + d) * table.parts(), id, k * el(base)));
        }
    }
}

fn mass(v: &[E]) -> E {
    v.iter().copied().fold(E::zero(), |s, x| s + x)
}

impl RowCheck {
    fn copy_scales(
        &mut self,
        ch: &mut impl ProofChannel,
        table: &SlotTable,
        rows: Vec<E>,
        terms: &mut Vec<SlotTerm>,
    ) -> Result<E> {
        let time = ext_challenges::<E, _>(ch, site(3020, 0), table.height())?;
        let mut term = SlotTerm::new(&time);
        for (j, &u) in rows.iter().enumerate() {
            term.scale(table, j, 0, u);
        }
        terms.push(term);
        let shift = el(SCALE_OFFSET) * mass(&time) * mass(&rows);
        self.copy = Some(ScaleCopy { rows, time });
        Ok(shift)
    }
    fn squares(&self, forms: &mut [Forms]) {
        let k = self.mix[1] * el(4) * (self.low.weights[0] - self.low.weights[1]);
        for (j, f) in forms.iter_mut().enumerate() {
            let a = k * self.low.col[NORM_START + j];
            for (w, &b) in f.t.iter_mut().zip(&self.low.time) {
                w[5] = a * b;
            }
        }
    }
}

impl SlotReads {
    // After the state terminal the missing sum is completely specified.
    // The time coefficient is an entrywise product on Boolean cells.
    fn residual_scales(&mut self, table: &SlotTable, mut target: E, time: &[E], ends: &[End], coeff: &[E]) {
        let id = self.claims.len();
        let mut at = 0;
        for e in ends {
            let mut term = SlotTerm {
                time: time.iter().zip(&e.time).map(|(&a, &b)| a * b).collect(),
                coeff: vec![],
            };
            let n = e.stages.len();
            for j in at..at + n {
                term.scale(table, j, id, coeff[j]);
            }
            target -= el(SCALE_OFFSET) * mass(&term.time) * mass(&coeff[at..at + n]);
            self.terms.extend(table.partition(vec![term]));
            at += n;
        }
        debug_assert_eq!(at, STAGES);
        self.claims.push(target);
    }
}

#[test]
fn reciprocal_limits() -> Result<()> {
    for s in [
        0,
        1,
        15,
        16,
        48,
        49,
        50,
        65535,
        (1i64 << 53) + 3,
        (1i64 << 56) - 1,
        1i64 << 56,
    ] {
        let a = NormRows::encode(s, true)?.map(i128::from);
        let h = a[0] + 16384 * a[1];
        let q = a[2] + 256 * a[3];
        let arg = 4 * i128::from(s) + 4295;
        assert_eq!(h, arg.isqrt());
        assert_eq!(q, i128::from(Step::scale(s)?));
        let u = arg - h * h;
        let v = (1i128 << 31) + h - 2 * q * h;
        for (j, d) in [u, 2 * h - u, v, 2 * h - 1 - v].into_iter().enumerate() {
            assert_eq!(d, 65536 * a[4 + j] + a[8 + j]);
        }
        let [x, y, z] = scale_digits(q as i64)?.map(i64::from);
        assert!([x, y, z].iter().all(|a| (-127..=127).contains(a)));
        assert_eq!(SCALE_OFFSET + x + 255 * y + 65025 * z, q as i64);
    }
    assert!(NormRows::encode(-1, true).is_err());
    assert!(NormRows::encode((1i64 << 56) + 1, true).is_err());
    assert!(scale_digits(-1).is_err());
    assert!(scale_digits(255_i64.pow(3)).is_err());
    for bits in [16, 18, 20] {
        let mut table = SlotTable::layout(&vec![0; DIR_SIZE], bits)?;
        table.active = slot_width(bits) * K - 3 * STAGES;
        table.reserve_scales()?;
        table.active += 1;
        assert!(table.reserve_scales().is_err());
    }
    Ok(())
}
