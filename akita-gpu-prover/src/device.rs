use jolt_akita::{
    AkitaNativeBatching, AkitaProverHint, AkitaProverSetup, AkitaProverTranscript, AkitaScheme,
    TraceOneHotRows,
};
use jolt_field::One;
use jolt_metal::runtime::{Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary};
use jolt_metal::shaders::FIELD_HEADERS;
use jolt_openings::BatchOpeningScheme;
use jolt_poly::{MultilinearPoly, OneHotPolynomial, Polynomial};
use jolt_transcript::ProverInit;
use std::{mem::MaybeUninit, sync::Arc};

use super::{
    claims, AkitaCommitment, Field, Proof, Result, Round, Statement, Term, ABSENT, ADDRESS_BITS,
};

const LANES: usize = 64;
const TAIL_ROWS: usize = 64;
const TAIL_COLUMNS: usize = 16;

const K: usize = 1 << ADDRESS_BITS;

struct Selectors {
    rows: usize,
    addresses: Vec<u8>,
}

impl TraceOneHotRows for Selectors {
    fn num_rows(&self) -> usize {
        self.rows
    }

    fn num_columns(&self) -> usize {
        self.addresses.len() / self.rows
    }

    fn fill_row(&self, row: usize, values: &mut [u8]) {
        for (column, dst) in self.addresses.chunks_exact(self.rows).zip(values) {
            let index = column[row];
            *dst = if usize::from(index) < K { index } else { 0 };
        }
    }

    fn committed_digit_zero_mask(&self, row: usize) -> u64 {
        self.addresses
            .chunks_exact(self.rows)
            .enumerate()
            .fold(0, |mask, (i, column)| {
                mask | (u64::from(column[row] == 0) << i)
            })
    }
}

enum Source<'a> {
    Dense(&'a [Polynomial<Field>]),
    Sparse(&'a Selectors),
}

pub struct Prover {
    device: Device,
    library: ShaderLibrary,
}

impl Prover {
    pub fn new() -> Result<Self> {
        let device = Device::system_default()?;
        let spec = FIELD_HEADERS
            .iter()
            .fold(LibrarySpec::new(), |spec, (name, source)| {
                spec.source(name, source)
            })
            .source("segment.metal", include_str!("segment.metal"))
            .kernel("partials")
            .kernel("challenge")
            .kernel("tail")
            .kernel("evaluate");
        let library = ShaderLibrary::compile(&device, &spec)?;
        Ok(Self { device, library })
    }

    /// Commit the columns once, reduce all terms at a common point, and open the group.
    pub fn prove(
        &self,
        setup: &AkitaProverSetup,
        statement: &Statement<'_>,
        columns: &[Polynomial<Field>],
    ) -> Result<(AkitaCommitment, Proof)> {
        statement.validate(columns.len())?;
        if columns
            .iter()
            .any(|p| p.num_vars() != statement.variables as usize)
        {
            return Err("witness columns do not match the relation domain".into());
        }
        let (commitment, hint) = AkitaScheme::commit_group(setup, statement.layout(), columns)?;
        self.finish(
            setup,
            statement,
            commitment,
            hint,
            Source::Dense(columns),
            columns
                .iter()
                .map(|column| column as &dyn MultilinearPoly<Field>)
                .collect(),
        )
    }

    /// Authenticate one segment's K16 columns in one native Akita batch.
    /// Columns are contiguous. Bytes 0 through 15 select an address and 16 is padding.
    pub fn prove_one_hot(
        &self,
        setup: &AkitaProverSetup,
        statement: &Statement<'_>,
        addresses: Vec<u8>,
    ) -> Result<(AkitaCommitment, Proof)> {
        if !(ADDRESS_BITS as u32 + 1..=30).contains(&statement.variables) || setup.one_hot_k() != K
        {
            return Err("expected a K16 Akita setup and a row axis".into());
        }
        let rows = 1usize << (statement.variables as usize - ADDRESS_BITS);
        let width = addresses.len() / rows;
        if !addresses.len().is_multiple_of(rows)
            || width > 64
            || addresses.iter().any(|&index| usize::from(index) > K)
        {
            return Err("invalid K16 segment columns".into());
        }
        statement.validate(width)?;
        let selectors = Arc::new(Selectors { rows, addresses });
        let (commitment, hint) =
            AkitaScheme::commit_trace_one_hot(setup, statement.layout(), selectors.clone(), &[])?;
        let columns: Vec<_> = selectors
            .addresses
            .chunks_exact(rows)
            .map(|indices| {
                OneHotPolynomial::new(
                    K,
                    indices
                        .iter()
                        .map(|&index| (usize::from(index) < K).then_some(index))
                        .collect(),
                )
            })
            .collect();
        self.finish(
            setup,
            statement,
            commitment,
            hint,
            Source::Sparse(&selectors),
            columns
                .iter()
                .map(|column| column as &dyn MultilinearPoly<Field>)
                .collect(),
        )
    }

    fn finish(
        &self,
        setup: &AkitaProverSetup,
        statement: &Statement<'_>,
        commitment: AkitaCommitment,
        hint: AkitaProverHint,
        source: Source<'_>,
        columns: Vec<&dyn MultilinearPoly<Field>>,
    ) -> Result<(AkitaCommitment, Proof)> {
        let seed = statement.seed(&commitment);
        let (sum, terms) = statement.combine(&seed)?;
        let (rounds, evaluations) = self.reduce(
            statement.variables as usize,
            &terms,
            seed,
            source,
            columns.len(),
        )?;
        let (state, point) =
            statement.replay(&commitment, seed, (sum, &terms), &rounds, &evaluations)?;
        let mut channel = AkitaProverTranscript::init(&state, b"");
        let opening = AkitaNativeBatching::prove_batch(
            setup,
            claims(&commitment, &point, &evaluations),
            columns,
            hint,
            &mut channel,
        )?;
        Ok((
            commitment,
            Proof {
                rounds,
                evaluations,
                opening,
            },
        ))
    }

    fn reduce(
        &self,
        rounds: usize,
        relation: &[Term],
        seed: [u8; 32],
        witness: Source<'_>,
        width: usize,
    ) -> Result<(Vec<Round>, Vec<Field>)> {
        let rows = 1usize << rounds;
        let terms = relation.len();
        let sparse = matches!(witness, Source::Sparse(_));
        let pairs = if sparse {
            rows >> ADDRESS_BITS
        } else {
            rows / 2
        };
        let tiles = pairs.div_ceil(LANES);
        let partial_count = tiles
            .checked_mul(terms)
            .and_then(|n| n.checked_mul(4))
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or("relation partials exceed Metal indices")?;
        let (stride, compact) = match &witness {
            Source::Dense(_) => (rows, &[0][..]),
            Source::Sparse(selectors) => (selectors.rows, selectors.addresses.as_slice()),
        };
        let entries = stride
            .checked_mul(width)
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or("relation columns exceed Metal indices")?;
        let mut source = DeviceBuffer::uninit(&self.device, entries)?;
        if let Source::Dense(columns) = witness {
            for (dst, column) in source.write_uninit()?.chunks_exact_mut(rows).zip(columns) {
                dst.write_copy_of_slice(column.evals());
            }
        }
        let compact = DeviceBuffer::from_slice(&self.device, compact)?;
        let address_weights = DeviceBuffer::from_slice(&self.device, &[Field::one(); K])?;
        // Layout packs each term as three factor indices and one write mask.
        // The first occurrence of a column owns its writes to the other buffer.
        let mut seen = vec![false; width];
        let factors: Vec<u32> = relation
            .iter()
            .flat_map(|term| {
                let mut mask = 0;
                let indices = term.columns.map(|i| i.unwrap_or(ABSENT));
                for (factor, &column) in indices.iter().enumerate() {
                    if column != ABSENT && !std::mem::replace(&mut seen[column as usize], true) {
                        mask |= 1 << factor;
                    }
                }
                [indices[0], indices[1], indices[2], mask]
            })
            .collect();
        let factors = DeviceBuffer::from_slice(&self.device, &factors)?;
        let scales = DeviceBuffer::from_slice(
            &self.device,
            &relation
                .iter()
                .map(|term| term.coefficient)
                .collect::<Vec<_>>(),
        )?;
        let scratch = DeviceBuffer::<MaybeUninit<Field>>::uninit(&self.device, entries)?;
        let partial = DeviceBuffer::<MaybeUninit<Field>>::uninit(&self.device, partial_count)?;
        let words: Vec<_> = seed
            .chunks_exact(8)
            .map(|bytes| u64::from_le_bytes(bytes.try_into().expect("8-byte digest word")))
            .collect();
        let state = DeviceBuffer::from_slice(&self.device, &words)?;
        let points = DeviceBuffer::<Field>::zeroed(&self.device, rounds)?;
        let mut messages = DeviceBuffer::<Field>::zeroed(&self.device, 4 * rounds)?;
        let mut nonces = DeviceBuffer::<u64>::zeroed(&self.device, rounds)?;
        let mut values = DeviceBuffer::<Field>::zeroed(&self.device, width)?;

        let configs: Vec<[u32; 6]> = (0..rounds)
            .map(|round| {
                [
                    stride as u32,
                    (rows >> round) as u32,
                    width as u32,
                    terms as u32,
                    round as u32,
                    u32::from(sparse),
                ]
            })
            .collect();
        let evaluation = [stride as u32, width as u32, rounds as u32];
        let mut batch = Batch::new(&self.device)?;
        let mut input = &source;
        let mut output = &scratch;
        let mut finished = false;
        for (round, config) in configs.iter().enumerate() {
            let live = config[1] as usize;
            let address_round = sparse && round < ADDRESS_BITS;
            let materialize = sparse && round == ADDRESS_BITS;
            if !address_round && !materialize && live <= TAIL_ROWS && width <= TAIL_COLUMNS {
                // The tail fits in one group; it initializes every remaining
                // record and terminal evaluation before any host reads.
                unsafe {
                    batch.dispatch_unchecked(
                        self.library.pipeline("tail")?,
                        &[
                            Binding::buffer(input),
                            Binding::buffer(&factors),
                            Binding::buffer(&scales),
                            Binding::buffer(&state),
                            Binding::buffer(&points),
                            Binding::buffer(&messages),
                            Binding::buffer(&nonces),
                            Binding::buffer(&values),
                            Binding::value(config),
                        ],
                        Grid::linear(LANES, LANES),
                    )?;
                }
                finished = true;
                break;
            }
            let pairs = if address_round { stride } else { live / 2 };
            let tiles = pairs.div_ceil(LANES);
            // The pending fold reads only input and writes to a different
            // allocation. Each column has a unique writing term/factor.
            unsafe {
                batch.dispatch_unchecked(
                    self.library.pipeline("partials")?,
                    &[
                        Binding::buffer(input),
                        Binding::buffer(output),
                        Binding::buffer(&factors),
                        Binding::buffer(&scales),
                        Binding::buffer(&points),
                        Binding::buffer(&partial),
                        Binding::buffer(&compact),
                        Binding::buffer(&address_weights),
                        Binding::value(config),
                    ],
                    Grid::linear(tiles * terms * LANES, LANES),
                )?;
                batch.dispatch_unchecked(
                    self.library.pipeline("challenge")?,
                    &[
                        Binding::buffer(&partial),
                        Binding::buffer(&state),
                        Binding::buffer(&points),
                        Binding::buffer(&messages),
                        Binding::buffer(&nonces),
                        Binding::buffer(&address_weights),
                        Binding::value(config),
                    ],
                    Grid::linear(LANES, LANES),
                )?;
            }
            if round != 0 && !address_round {
                std::mem::swap(&mut input, &mut output);
            }
        }
        if !finished {
            unsafe {
                batch.dispatch_unchecked(
                    self.library.pipeline("evaluate")?,
                    &[
                        Binding::buffer(input),
                        Binding::buffer(&points),
                        Binding::buffer(&values),
                        Binding::value(&evaluation),
                    ],
                    Grid::linear(width, LANES),
                )?;
            }
        }
        batch.commit_and_wait()?;
        let rounds = messages
            .read()?
            .chunks_exact(4)
            .zip(nonces.read()?)
            .map(|(coefficients, &nonce)| Round {
                coefficients: coefficients.try_into().expect("four coefficients"),
                nonce,
            })
            .collect();
        Ok((rounds, values.read()?.to_vec()))
    }
}
