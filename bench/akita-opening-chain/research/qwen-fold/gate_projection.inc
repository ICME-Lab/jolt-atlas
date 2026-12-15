// I0191. A separate sumcheck over the panel, tile and three-block
// index leaves one vector. The last six model rounds project that
// vector onto the actual 64 planes, including the unused last address.
pub(super) fn projected() -> bool {
    matches!(
        std::env::var("AKITA_QA").as_deref(),
        Ok("compact" | "stage" | "scores" | "compactall" | "stageall" | "scoresall")
    )
}

#[derive(Clone, Copy)]
struct Panel<const L: usize, const C: usize> {
    cells: [E; L],
    weights: [E; C],
    tags: [E; 23],
}

impl<const L: usize, const C: usize> Panel<L, C> {
    fn at(a: &Self, b: &Self, t: E) -> Self {
        let lerp = |x: E, y: E| x + t * (y - x);
        Self {
            cells: std::array::from_fn(|i| lerp(a.cells[i], b.cells[i])),
            weights: std::array::from_fn(|i| lerp(a.weights[i], b.weights[i])),
            tags: std::array::from_fn(|i| lerp(a.tags[i], b.tags[i])),
        }
    }
    fn eval(&self, inv: &[E; 3]) -> E {
        evaluate(&self.cells, self.weights, &self.tags, inv, &ALL[..L])
    }
}

pub(super) struct Transfer {
    digits: Vec<E>,
    weights: Vec<E>,
}

impl Transfer {
    pub(super) fn start<const L: usize, const C: usize>(
        gates: &mut [Gate<L, C>],
        prove: bool,
        ch: &mut impl ProofChannel,
        goal: &mut E,
    ) -> Result<Self> {
        if L != 21 || C != 8 || gates.is_empty() {
            return Err("gate projection layout".into());
        }
        let inv = gates[0].inv;
        let pieces = gates.len() * 9;
        let size = pieces.next_power_of_two();
        let mut rows = Vec::with_capacity(size);
        let mut digits = Vec::with_capacity(if prove { pieces / 3 * 64 } else { 0 });
        for g in gates {
            if g.pieces.len() != 9 {
                return Err("gate projection pieces".into());
            }
            for (i, p) in g.pieces.drain(..).enumerate() {
                if p.block != i % 3
                    || p.tile != i / 3
                    || p.coeff.len() != 1
                    || p.data.len() != usize::from(prove)
                {
                    return Err("gate projection shape".into());
                }
                let mut weights = p.coeff[0];
                let tags = std::array::from_fn(|j| p.tag[j] * weights[3]);
                weights[3] = E::one();
                let cells = p.data.first().copied().unwrap_or([E::zero(); L]);
                rows.push(Panel { cells, weights, tags });
                if prove {
                    digits.extend(cells.map(|x| x - e(4)));
                    if p.block == 2 {
                        digits.push(E::zero());
                    }
                }
            }
        }
        let mut total = [E::zero()];
        if prove {
            for row in &rows {
                total[0] += row.eval(&inv);
            }
        }
        exchange_extension_group::<F, E, _>(ch, site(3, 3), &mut total)?;
        *goal -= total[0];
        let mut target = total[0];
        let mut pad = Panel {
            cells: [E::zero(); L],
            weights: [E::zero(); C],
            tags: [E::zero(); 23],
        };
        pad.weights[3] = E::one();
        rows.resize(size, pad);
        let mut point = vec![];
        while rows.len() > 1 {
            let mut msg = [E::zero(); 9];
            if prove {
                for pair in rows.chunks_exact(2) {
                    for (z, t) in msg.iter_mut().zip(samples()) {
                        *z += Panel::at(&pair[0], &pair[1], t).eval(&inv);
                    }
                }
            }
            let r = high_round(ch, VARS + point.len(), &mut msg, &mut target)?;
            point.push(r);
            for i in 0..rows.len() / 2 {
                rows[i] = Panel::at(&rows[2 * i], &rows[2 * i + 1], r);
            }
            rows.truncate(rows.len() / 2);
        }
        exchange_extension_group::<F, E, _>(ch, site(3, 4), &mut rows[0].cells)?;
        if rows[0].eval(&inv) != target {
            return Err("gate projection endpoint".into());
        }
        let rho = ext_challenges::<E, _>(ch, site(3, 5), L)?;
        let eq = sc::equality(&point);
        let mut weights = Vec::with_capacity(pieces / 3 * 64);
        let mut mass = E::zero();
        for (i, &lambda) in eq[..pieces].iter().enumerate() {
            mass += lambda;
            weights.extend(rho.iter().map(|&r| r * lambda));
            if i % 3 == 2 {
                weights.push(E::zero());
            }
        }
        for (&x, &r) in rows[0].cells.iter().zip(&rho) {
            *goal += (x - e(4) * mass) * r;
        }
        eprintln!(
            "gate projection pieces {pieces} rounds {} lanes {L} tiles {}",
            point.len(),
            pieces / 3
        );
        Ok(Self { digits, weights })
    }

    pub(super) fn add(&self, msg: &mut [E; 9]) {
        if !self.digits.is_empty() {
            for (a, t) in msg.iter_mut().zip(samples()) {
                *a += value(&self.digits, &self.weights, t);
            }
        }
    }
    pub(super) fn advance(&mut self, p: E) {
        fold(&mut self.digits, p);
        fold(&mut self.weights, p);
    }
    pub(super) fn finish(
        mut self,
        ch: &mut impl ProofChannel,
        u: &[E],
        goal: &mut E,
        ends: &mut Evaluations,
    ) -> Result<()> {
        if self.digits.is_empty() {
            self.digits.resize(self.weights.len(), E::zero());
        }
        exchange_extension_group::<F, E, _>(ch, site(3, 6), &mut self.digits)?;
        *goal -= dot(&self.digits, &self.weights);
        ends.extend(self.digits.into_iter().map(|v| (u.to_vec(), v)));
        Ok(())
    }
}

#[test]
fn projected_gate_claims() -> Result<()> {
    // Independent reference uses the 63 unprojected values, including
    // arbitrary off-grid lanes and per-piece different range factors.
    for panels in [2, 8, 38] {
        let mut real = vec![];
        let mut total = E::zero();
        let setup = |prove: bool| -> Vec<Gate<21, 8>> {
            (0..panels)
                .map(|i| {
                    let mut g = Gate::new(1, &[], &[e(1)], &[e(5); 24], &[e(3); 12 * BODY], &[e(1); 9 * 23]);
                    for (k, p) in g.pieces.iter_mut().enumerate() {
                        let z = (i * 9 + k) as i64;
                        p.coeff = vec![std::array::from_fn(|j| e(z * 7 + 3 * j as i64 - 32))];
                        p.tag = (0..23).map(|j| e(1 + j * 31 + z)).collect();
                        if prove {
                            p.data = vec![std::array::from_fn(|j| {
                                e(z - 2 * j as i64) + E::new(scalar(1), scalar(5 - z))
                            })];
                        }
                    }
                    g
                })
                .collect()
        };
        for g in setup(true) {
            for p in g.pieces {
                total += evaluate(&p.data[0], p.coeff[0], &p.tag, &g.inv, &ALL);
                real.extend(p.data[0].map(|x| x - e(4)));
                if p.block == 2 {
                    real.push(E::zero());
                }
            }
        }
        let mut proof = vec![];
        let mut expected = vec![];
        for fault in 0..=2 {
            let mut ch = new_prover_channel(b"test/gate-transfer");
            let mut z = total;
            let mut tr = Transfer::start(&mut setup(true), true, &mut ch, &mut z)?;
            assert_eq!(tr.digits, real);
            assert_eq!(z, dot(&real, &tr.weights));
            if fault == 1 {
                tr.digits[62] += E::one();
            } else if fault == 2 {
                tr.weights[63] = E::one();
                tr.digits[63] = E::one();
            }
            let mut point = vec![];
            for j in 18..24 {
                let mut m = [E::zero(); 9];
                tr.add(&mut m);
                let r = high_round(&mut ch, j, &mut m, &mut z)?;
                tr.advance(r);
                point.push(r);
            }
            let mut ends = vec![];
            tr.finish(&mut ch, &point, &mut z, &mut ends)?;
            assert_eq!(z == E::zero(), fault == 0);
            if fault == 0 {
                assert_eq!(ends.len(), 3 * panels);
                let eq = sc::equality(&point);
                for (v, (p, h)) in real.chunks_exact(64).zip(&ends) {
                    assert_eq!(p, &point);
                    assert_eq!(*h, dot(&eq, v));
                }
                proof = ch.narg_string().to_vec();
                let rounds = (9 * panels).next_power_of_two().ilog2() as usize;
                assert_eq!(proof.len(), 16 * (1 + 9 * rounds + 21 + 6 * 9 + 3 * panels));
                expected = ends;
            }
        }
        let mut ch = new_verifier_channel(b"test/gate-transfer", &proof);
        let mut z = total;
        let mut tr = Transfer::start(&mut setup(false), false, &mut ch, &mut z)?;
        let mut point = vec![];
        for j in 18..24 {
            let r = high_round(&mut ch, j, &mut [E::zero(); 9], &mut z)?;
            tr.advance(r);
            point.push(r);
        }
        let mut ends = vec![];
        tr.finish(&mut ch, &point, &mut z, &mut ends)?;
        assert_eq!(ends, expected);
        assert_eq!(z, E::zero());
        ch.check_eof()?;
    }
    Ok(())
}
