use super::{challenge_commitment, equality, openings, session, ProjectionProof, Query, Result, F};
use crate::Segment;
use jolt_akita::{AkitaNativeBatching, AkitaProverSetup, AkitaProverTranscript, AkitaScheme};
use jolt_field::One;
use jolt_metal::{
    runtime::{Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary},
    shaders::FIELD_HEADERS,
};
use jolt_openings::BatchOpeningScheme;
use jolt_poly::{MultilinearPoly, Polynomial};
use jolt_transcript::{FieldTranscript, ProverInit};

const LANES: usize = 64;

pub struct QueryProver {
    shaders: ShaderLibrary,
}

impl QueryProver {
    pub fn new(device: &Device) -> Result<Self> {
        let spec = FIELD_HEADERS
            .iter()
            .fold(LibrarySpec::new(), |spec, (name, source)| {
                spec.source(name, source)
            })
            .source("query.metal", include_str!("query.metal"))
            .kernel("query_columns")
            .kernel("query_evaluate");
        Ok(Self {
            shaders: ShaderLibrary::compile(device, &spec)?,
        })
    }

    /// Binds the actual first-layer query and its signed remainders.
    pub fn prove(
        &self,
        setup: &AkitaProverSetup,
        query: &Query<'_>,
        segment: &Segment<'_>,
    ) -> Result<ProjectionProof> {
        let device = segment.device;
        let tokens = query.tokens.len();
        let features = query.width();
        let entries = tokens * features;
        if segment.layer != 0
            || segment.tokens != tokens
            || segment.query.len() != entries
            || segment.rounding.query.len() != entries
        {
            return Err("device trace does not match the first query".into());
        }

        let (t, f, n) = query.dimensions();
        let cells = 1usize << n;
        let mut quotient = DeviceBuffer::<F>::zeroed(device, cells)?;
        let mut remainder = DeviceBuffer::<F>::zeroed(device, cells)?;
        let shape = [
            tokens as u32,
            features as u32,
            (1usize << t) as u32,
            cells as u32,
        ];
        let mut command = Batch::new(device)?;
        // The shader writes every padded element and only reads live rows
        // from the immutable projection and remainder buffers.
        unsafe {
            command.dispatch_unchecked(
                self.shaders.pipeline("query_columns")?,
                &[
                    Binding::buffer(segment.query),
                    Binding::buffer(segment.rounding.query),
                    Binding::buffer(&quotient),
                    Binding::buffer(&remainder),
                    Binding::value(&shape),
                ],
                Grid::linear(cells, LANES),
            )?;
        }
        command.commit_and_wait()?;
        let polynomials = [
            Polynomial::new(quotient.read()?.to_vec()),
            Polynomial::new(remainder.read()?.to_vec()),
        ];
        let digest = query.statement();
        let (commitment, hint) = AkitaScheme::commit_group(setup, digest, &polynomials)?;
        let mut channel = AkitaProverTranscript::init(&session(), &digest);
        challenge_commitment(&mut channel, &commitment);
        let point: Vec<F> = channel.challenge_vector(n)?;

        let prefix = point[..n - t - f]
            .iter()
            .fold(F::one(), |acc, &r| acc * (F::one() - r));
        let tokens_at_point = equality(&point[n - t..]);
        let features_at_point = equality(&point[n - t - f..n - t]);
        let token_weights = DeviceBuffer::from_slice(device, &tokens_at_point[..tokens])?;
        let feature_weights = DeviceBuffer::from_slice(device, &features_at_point[..features])?;
        let groups = entries.div_ceil(LANES);
        let mut partial = DeviceBuffer::<F>::zeroed(device, 2 * groups)?;
        let dims = [tokens as u32, entries as u32];
        let mut command = Batch::new(device)?;
        // Padding lanes contribute zero. Each complete threadgroup writes one
        // pair into its own output slots.
        unsafe {
            command.dispatch_unchecked(
                self.shaders.pipeline("query_evaluate")?,
                &[
                    Binding::buffer(segment.query),
                    Binding::buffer(segment.rounding.query),
                    Binding::buffer(&token_weights),
                    Binding::buffer(&feature_weights),
                    Binding::buffer(&partial),
                    Binding::value(&dims),
                ],
                Grid::linear(groups * LANES, LANES),
            )?;
        }
        command.commit_and_wait()?;
        let data = partial.read()?;
        let q = prefix * data.iter().step_by(2).copied().sum::<F>();
        let r = prefix * data.iter().skip(1).step_by(2).copied().sum::<F>();

        let opening = AkitaNativeBatching::prove_batch(
            setup,
            openings(&commitment, &point, [q, r]),
            polynomials
                .iter()
                .map(|poly| poly as &dyn MultilinearPoly<F>)
                .collect(),
            hint,
            &mut channel,
        )?;
        Ok(ProjectionProof {
            commitment,
            quotient: q,
            remainder: r,
            opening,
        })
    }
}
