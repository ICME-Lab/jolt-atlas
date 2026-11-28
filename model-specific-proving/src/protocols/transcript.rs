use crate::*;

pub(crate) fn challenge(bytes: [u8; 16]) -> Option<F> {
    F::from_u128_checked(u128::from_le_bytes(bytes) & MASK)
}

macro_rules! field_channel {
    ($stream:ty) => {
        impl FieldTranscript<F> for $stream {
            const CHALLENGE_SET: ChallengeSetSize =
                ChallengeSetSize::from_limbs(F::CHALLENGE_SET_LIMBS);
            fn challenge_vector(&mut self, n: usize) -> Result<Vec<F>, VerificationError> {
                if n == 0 {
                    return Ok(Vec::new());
                }
                let bytes = n
                    .checked_add(1)
                    .and_then(|i| i.checked_mul(16))
                    .filter(|&i| i <= MAX_CHALLENGE_BYTES)
                    .ok_or(VerificationError)?;
                self.verifier_message_as(bytes, |raw| {
                    let out: Vec<_> = raw
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .copied()
                        .filter_map(challenge)
                        .take(n)
                        .collect();
                    (out.len() == n).then_some(out).ok_or(VerificationError)
                })
            }
        }
    };
}
field_channel!(Writer);
field_channel!(Reader<'_>);

pub(crate) trait Mix: FieldTranscript<F> + Sized {
    fn work(&mut self, bits: u32) -> Result<(), VerificationError>;
    fn draw(&mut self, count: usize, loss: usize) -> Result<Vec<F>> {
        let bits = jolt_sumcheck::round_pow_bits::<F, Self>(loss)
            .map_err(|_| "invalid challenge count")?;
        self.work(bits).map_err(|_| "invalid proof of work")?;
        self.challenge_vector(count)
            .map_err(|_| "invalid field challenges")
    }
}

impl Mix for Reader<'_> {
    fn work(&mut self, bits: u32) -> Result<(), VerificationError> {
        self.check_grind(bits)
    }
}

impl Mix for Writer {
    fn work(&mut self, bits: u32) -> Result<(), VerificationError> {
        let threads = rayon::current_num_threads();
        if bits < 15 || bits > MAX_POW_BITS || threads == 1 {
            return self.grind(bits);
        }
        let oracle = self.verifier_message_oracle();
        let mask = (1u64 << bits) - 1;
        let passes = |x: &[u8]| u64::from_le_bytes(x.try_into().unwrap()) & mask == 0;
        let chunks = threads.next_power_of_two() as u64;
        let end = u64::MAX >> (MAX_POW_BITS - bits);
        let find = |first: u64| {
            let mut hash = [0; 8];
            (first..=first.saturating_add(2047).min(end)).find(|n| {
                oracle(&n.to_le_bytes(), &mut hash);
                passes(&hash)
            })
        };
        let nonce = (0..=end)
            .step_by(2048 * chunks as usize)
            .find_map(|i| {
                (0..chunks.min(1 + (end - i) / 2048))
                    .into_par_iter()
                    .find_map_first(|j| find(i + j * 2048))
            })
            .ok_or(VerificationError)?;
        self.prover_message_with(
            &nonce,
            |n| n.to_le_bytes(),
            |&n, out| {
                let mut n = n;
                while n >= 128 {
                    out.push(n as u8 | 128);
                    n >>= 7;
                }
                out.push(n as u8);
            },
        );
        self.verifier_message_as(8, |x| passes(x).then_some(()).ok_or(VerificationError))
    }
}

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct Tape(pub(crate) Vec<F>, pub(crate) Vec<Rounds>);
#[derive(Serialize, Deserialize)]
pub(crate) struct Fork(pub(crate) Tape, pub(crate) Vec<u8>);
#[derive(Default, Serialize, Deserialize)]
pub(crate) struct Messages(
    pub(crate) Tape,
    pub(crate) Vec<Fork>,
    pub(crate) Vec<WindowProof>,
);
#[derive(Serialize, Deserialize)]
pub(crate) struct WindowProof(
    pub(crate) Tape,
    pub(crate) Vec<Fork>,
    pub(crate) Vec<u8>,
    pub(crate) Vec<u8>,
);

pub(crate) type Cursor<'a> = (&'a [F], &'a [Rounds], &'a [Fork], &'a [WindowProof]);

pub(crate) fn take<'a, T>(stream: &mut &'a [T], n: usize) -> Result<&'a [T]> {
    let (head, tail) = stream.split_at_checked(n).ok_or("missing proof values")?;
    *stream = tail;
    Ok(head)
}
pub(crate) fn digest(bytes: &[u8]) -> Digest {
    bytes.try_into().unwrap()
}

pub(crate) enum Channel<'a, 'p> {
    Send(&'a mut Writer, &'a mut Messages, &'a Advice),
    Check(&'a mut Reader<'p>, Cursor<'p>),
}

impl Tape {
    pub(crate) fn cursor<'a>(
        &'a self,
        forks: &'a [Fork],
        windows: &'a [WindowProof],
    ) -> Cursor<'a> {
        (&self.0, &self.1, forks, windows)
    }
}

impl<'a, 'p> Channel<'a, 'p> {
    pub(crate) fn append(&mut self, v: &impl Encoding) {
        match self {
            Self::Send(t, ..) => t.append(v),
            Self::Check(t, ..) => t.append(v),
        }
    }
    pub(crate) fn append_fields(&mut self, v: &[F]) {
        match self {
            Self::Send(t, ..) => t.append_values(v),
            Self::Check(t, ..) => t.append_values(v),
        }
    }
    pub(crate) fn key(&mut self) -> Digest {
        match self {
            Self::Send(t, ..) => t.verifier_message_as(32, digest),
            Self::Check(t, ..) => t.verifier_message_as(32, digest),
        }
    }
    pub(crate) fn draw(&mut self, n: usize) -> Result<Vec<F>> {
        match self {
            Self::Send(t, ..) => t.draw(n, n),
            Self::Check(t, ..) => t.draw(n, n),
        }
    }
    pub(crate) fn advice(&self) -> Option<&'a Advice> {
        match self {
            Self::Send(_, _, advice) => Some(*advice),
            Self::Check(..) => None,
        }
    }
    pub(crate) fn fields(&mut self, n: usize, builder: impl FnOnce() -> Vec<F>) -> Result<Vec<F>> {
        match self {
            Self::Send(t, m, _) => {
                let values = builder();
                t.append_values(&values);
                m.0 .0.extend_from_slice(&values);
                Ok(values)
            }
            Self::Check(t, (f, ..)) => {
                let values = take(f, n)?;
                t.append_values(values);
                Ok(values.to_vec())
            }
        }
    }
    pub(crate) fn values<const N: usize>(
        &mut self,
        builder: impl FnOnce() -> [F; N],
    ) -> Result<[F; N]> {
        Ok(self.fields(N, || builder().into())?.try_into().unwrap())
    }
    pub(crate) fn sumcheck<W: ProveRounds<F>>(
        &mut self,
        s: SingleInstance<F>,
        n: usize,
        build: impl FnOnce() -> W,
        values: impl FnOnce(&W) -> Vec<F>,
    ) -> Result<(SingleReduction<F>, Vec<F>)> {
        let (result, aux) = match self {
            Self::Send(t, m, _) => {
                let mut w = build();
                let (rounds, result) =
                    prove_single(&mut w, &s, *t).map_err(|_| "prove Sumcheck")?;
                m.0 .1.push(rounds);
                (result, Some(values(&w)))
            }
            Self::Check(t, (_, rounds, ..)) => {
                let result =
                    verify_single(&s, &take(rounds, 1)?[0], *t).map_err(|_| "verify Sumcheck")?;
                (result, None)
            }
        };
        Ok((result, self.fields(n, || aux.unwrap())?))
    }
    pub(crate) fn fold<'b>(
        &mut self,
        s: SingleInstance<F>,
        wanted: &[usize],
        build: impl FnOnce() -> Vec<Column<'b>>,
        g: impl Fn(&[F]) -> F + Sync,
    ) -> Result<(SingleReduction<F>, Vec<F>)> {
        let degree = s.degree;
        self.sumcheck(
            s,
            wanted.len(),
            || Terms {
                columns: build(),
                degree,
                expression: g,
            },
            |w| wanted.iter().map(|&i| w.columns[i].get(0)).collect(),
        )
    }
    pub(crate) fn dot(
        &mut self,
        sum: F,
        weights: Vec<F>,
        build: impl FnOnce() -> Vec<F>,
    ) -> Result<Evaluation> {
        let n = weights.len();
        let (end, value) = self.fold(
            statement(sum, n.ilog2() as usize, 2),
            &[0],
            || {
                vec![
                    Column::repeat(n, 1, build()),
                    Column::repeat(n, 1, weights.clone()),
                ]
            },
            |v| v[0] * v[1],
        )?;
        if end.output_claim != value[0] * inner(&basis(&end.challenges), &weights) {
            return Err("invalid terminal dot product");
        }
        Ok(Evaluation {
            point: end.challenges,
            value: value[0],
        })
    }
    pub(crate) fn used(&self) -> Result<()> {
        match self {
            Self::Send(..) | Self::Check(_, ([], [], [], [])) => Ok(()),
            _ => Err("unexpected proof values"),
        }
    }
    pub(crate) fn fork<T: Send>(
        &mut self,
        label: &[u8],
        n: usize,
        work: impl Fn(usize, &mut Channel<'_, '_>) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        if n == 1 {
            return Ok(vec![work(0, self)?]);
        }
        let seed = self.key();
        let tag = protocol_tag(label);
        match self {
            Self::Send(t, stream, advice) => {
                let a = *advice;
                let parts = (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let mut local = prover_transcript::<Keccak>(&tag, &seed);
                        local.append(&[n as u64, i as u64]);
                        let mut m = Messages::default();
                        let value = work(i, &mut Channel::Send(&mut local, &mut m, a))?;
                        if !m.1.is_empty() || !m.2.is_empty() {
                            return Err("nested transcript branch");
                        }
                        Ok((
                            value,
                            local.verifier_message_as(32, digest),
                            Fork(m.0, local.narg_string().to_vec()),
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(parts
                    .into_iter()
                    .map(|(v, root, f)| {
                        t.append(&root);
                        stream.1.push(f);
                        v
                    })
                    .collect())
            }
            Self::Check(t, (_, _, parts, _)) => take(parts, n)?
                .iter()
                .enumerate()
                .map(|(i, Fork(tape, bytes))| {
                    let mut local = verifier_transcript::<Keccak>(&tag, &seed, bytes);
                    local.append(&[n as u64, i as u64]);
                    let mut io = Channel::Check(&mut local, tape.cursor(&[], &[]));
                    let v = work(i, &mut io)?;
                    io.used()?;
                    t.append(&local.verifier_message_as(32, digest));
                    local.check_eof().map_err(|_| "extra branch transcript")?;
                    Ok(v)
                })
                .collect(),
        }
    }
}
