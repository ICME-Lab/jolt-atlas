// CPU protocol orchestration is retained solely as a test oracle. The
// production crate has no CPU transcript progression or native callback driver.
use crate::*;
use akita_types::GrindingReplay;
use jolt_field::{One, Ring, Zero};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::ProveRounds;
const COLUMNS: usize = 12;
fn native_error(e: Error) -> akita_error::AkitaError {
    akita_error::AkitaError::InvalidInput(e.to_string())
}
pub struct PhysicalNorm<'a> {
    pub plan: &'a akita_types::PhysicalResponsePlan,
    pub response: &'a Column,
    pub claim: u128,
    pub cap: u128,
}
pub struct Stage1Reduction {
    pub point: Vec<F>,
    pub range_image: F,
    pub virtual_response: Option<F>,
}
pub struct Stage2Statement<'a> {
    pub range_batching: F,
    /// Sum of the independent relation, opening and physical-L2 claims.
    pub linear_claim: F,
    pub binary: Option<(&'a akita_params::WitnessLayout, F)>,
}
pub struct Stage2Reduction {
    pub point: Vec<F>,
    pub witness_evaluation: F,
}
struct NativeRounds<'a, 'b> {
    kernel: &'a mut Sumcheck<'b>,
    claim: F,
}
impl akita_sumcheck::SumcheckKernel<F> for NativeRounds<'_, '_> {
    fn num_rounds(&self) -> usize {
        self.kernel.num_rounds()
    }
    fn degree_bound(&self) -> usize {
        self.kernel.degree()
    }
    fn input_claim(&self) -> F {
        self.claim
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: F,
    ) -> std::result::Result<UnivariatePoly<F>, akita_error::AkitaError> {
        self.kernel
            .prove_round(None, round, claim)
            .map_err(native_error)
    }
    fn bind_challenge(
        &mut self,
        round: usize,
        challenge: F,
    ) -> std::result::Result<(), akita_error::AkitaError> {
        if round != self.kernel.point().len() {
            return Err(akita_error::AkitaError::InvalidProof);
        }
        self.kernel.bind_challenge(challenge).map_err(native_error)
    }
    fn finish(&mut self) -> std::result::Result<(), akita_error::AkitaError> {
        if self.kernel.point().len() == self.kernel.num_rounds() {
            Ok(())
        } else {
            Err(akita_error::AkitaError::InvalidProof)
        }
    }
}
struct NativeEqRounds<'a, 'b> {
    kernel: &'a mut EqSumcheck<'b>,
    claim: F,
}
impl akita_sumcheck::EqFactoredSumcheckKernel<F> for NativeEqRounds<'_, '_> {
    fn num_rounds(&self) -> usize {
        self.kernel.num_rounds()
    }
    fn degree_bound(&self) -> usize {
        self.kernel.degree()
    }
    fn input_claim(&self) -> F {
        self.claim
    }
    fn current_tau(&self) -> F {
        self.kernel.current_tau()
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: F,
    ) -> std::result::Result<jolt_poly::OmittedConstantPoly<F>, akita_error::AkitaError> {
        self.kernel
            .round_polynomial(round, claim)
            .map_err(native_error)
    }
    fn bind_challenge(
        &mut self,
        round: usize,
        challenge: F,
    ) -> std::result::Result<(), akita_error::AkitaError> {
        self.kernel
            .bind_challenge(round, challenge)
            .map_err(native_error)
    }
    fn finish(&mut self) -> std::result::Result<(), akita_error::AkitaError> {
        self.kernel.finish().map_err(native_error)
    }
}

pub trait GpuReference {
    fn prove_stage1(
        &self,
        digits: &Column,
        plan: akita_params::DigitRangePlan,
        tau: &[F],
        physical: Option<PhysicalNorm<'_>>,
        grinding: &mut akita_types::ProverGrinding<'_>,
        level: u32,
    ) -> Result<Stage1Reduction>;
    fn prove_stage2(
        &self,
        digits: &Column,
        linear_weights: &[Column],
        stage1: &Stage1Reduction,
        statement: Stage2Statement<'_>,
        grinding: &mut akita_types::ProverGrinding<'_>,
        level: u32,
    ) -> Result<Stage2Reduction>;
}
impl GpuReference for Gpu {
    fn prove_stage1(
        &self,
        digits: &Column,
        plan: akita_params::DigitRangePlan,
        tau: &[F],
        physical: Option<PhysicalNorm<'_>>,
        grinding: &mut akita_types::ProverGrinding<'_>,
        level: u32,
    ) -> Result<Stage1Reduction> {
        let mut equality = tau.to_vec();
        let mut weights = vec![F::one()];
        let mut claim = F::zero();
        for (stage, &arity) in plan.product_stage_arities().iter().enumerate() {
            let mut kernel = self.digit_range_stage(digits, plan, stage, &equality, &weights)?;
            let (point, output) = kernel.prove_native(claim, grinding, level, stage as u32)?;
            let mut children = kernel.terminal_values()?;
            let expected = children
                .chunks(arity)
                .zip(&weights)
                .map(|(c, &w)| w * c.iter().copied().product::<F>())
                .sum::<F>();
            if output != expected {
                return Err(Error::Arithmetic("native range product terminal differs"));
            }
            akita_types::stage1_child_claims::<F, F, _>(
                grinding,
                level,
                stage as u32,
                &mut children,
            )?;
            let gamma = grinding.grinded_ext_challenge::<F>(
                akita_params::GrindingSite::Stage1InterstageBatch {
                    level,
                    stage: stage as u32,
                },
            )?;
            weights = plan.interstage_batch_weights(gamma, children.len());
            claim = plan.batch_claims(&weights, &children)?;
            equality = point;
        }
        let stage = plan.product_stage_arities().len() as u32;
        let coefficients = plan.batch_leaf_polynomials(&weights, &plan.leaf_coeffs::<F>())?;
        let (point, range_image, virtual_response) = if let Some(norm) = physical {
            if !matches!(
                norm.plan.shape(),
                akita_params::PhysicalL2NormProofShape::Direct { .. }
            ) || norm.plan.domain().num_vars() != tau.len()
                || norm.claim > norm.cap
                || norm.claim > (-F::one()).to_canonical_u128()
            {
                return Err(Error::Shape(
                    "physical L2 input differs from native direct plan",
                ));
            }
            norm.plan.shape().validate_integer_soundness(
                akita_params::SisModulusProfileId::Q128OffsetA7F7,
                norm.plan.fold_basis(),
                norm.plan.fold_digit_count(),
            )?;
            akita_types::l2_prefix::<F, F, _>(grinding, level, norm.claim, &mut [])?;
            let gamma = grinding
                .grinded_ext_challenge::<F>(akita_params::GrindingSite::L2NormMerge { level })?;
            let mut kernel =
                self.digit_range_norm(digits, norm.response, plan, &equality, &weights, gamma)?;
            let (point, output) = kernel.prove_native(
                claim + gamma * F::from_u128(norm.claim),
                grinding,
                akita_params::SumcheckProtocol::PhysicalL2,
                level,
                0,
            )?;
            let values = kernel.terminal_values()?;
            let range_image = values[0];
            let mut virtuals = [values[2]];
            let equality_value = equality
                .iter()
                .zip(&point)
                .map(|(&a, &b)| (F::one() - a) * (F::one() - b) + a * b)
                .product::<F>();
            if output
                != equality_value * plan.evaluate_leaf_polynomial(&coefficients, range_image)
                    + gamma * virtuals[0] * virtuals[0]
            {
                return Err(Error::Arithmetic(
                    "native fused range/norm terminal differs",
                ));
            }
            akita_types::l2_virtual_evaluations::<F, F, _>(grinding, level, &mut virtuals)?;
            (point, range_image, Some(virtuals[0]))
        } else {
            let mut kernel =
                self.digit_range_stage(digits, plan, stage as usize, &equality, &weights)?;
            let (point, output) = kernel.prove_native(claim, grinding, level, stage)?;
            let range_image = kernel.terminal_values()?[0];
            if output != plan.evaluate_leaf_polynomial(&coefficients, range_image) {
                return Err(Error::Arithmetic("native range leaf terminal differs"));
            }
            (point, range_image, None)
        };
        akita_types::stage1_range_image::<F, F, _>(grinding, level, stage, range_image)?;
        Ok(Stage1Reduction {
            point,
            range_image,
            virtual_response,
        })
    }
    fn prove_stage2(
        &self,
        digits: &Column,
        linear_weights: &[Column],
        stage1: &Stage1Reduction,
        statement: Stage2Statement<'_>,
        grinding: &mut akita_types::ProverGrinding<'_>,
        level: u32,
    ) -> Result<Stage2Reduction> {
        if linear_weights.is_empty()
            || linear_weights.len() > COLUMNS - 3
            || linear_weights.iter().any(|w| w.len() != digits.len())
            || stage1.point.len() != digits.len().ilog2() as usize
        {
            return Err(Error::Shape("invalid native Stage-2 witness domain"));
        }
        let mut columns = vec![digits.clone(), self.equality(&stage1.point)?];
        columns.extend_from_slice(linear_weights);
        let mut terms = vec![
            Term::new(statement.range_batching, &[0, 0, 1])?,
            Term::new(statement.range_batching, &[0, 1])?,
        ];
        for index in 2..columns.len() {
            terms.push(Term::new(F::one(), &[0, index])?);
        }
        if let Some((layout, gamma)) = statement.binary {
            let index = columns.len();
            columns.push(self.restricted_equality(layout, &stage1.point)?);
            terms.extend([
                Term::new(gamma, &[0, 0, index])?,
                Term::new(gamma, &[0, index])?,
            ]);
        }
        let mut kernel = Sumcheck::new(self, columns, terms)?;
        let input = statement.range_batching * stage1.range_image + statement.linear_claim;
        let (point, output) = kernel.prove_native(
            input,
            grinding,
            akita_params::SumcheckProtocol::Stage2,
            level,
            0,
        )?;
        let values = kernel.terminal_values()?;
        if kernel.terminal_expression()? != output {
            return Err(Error::Arithmetic("native Stage-2 terminal differs"));
        }
        akita_types::stage2_w_eval::<F, F, _>(grinding, level, values[0])?;
        Ok(Stage2Reduction {
            point,
            witness_evaluation: values[0],
        })
    }
}

pub trait StandardReference {
    fn prove_native(
        &mut self,
        claim: F,
        grinding: &mut akita_types::ProverGrinding<'_>,
        protocol: akita_params::SumcheckProtocol,
        level: u32,
        stage: u32,
    ) -> Result<(Vec<F>, F)>;
}
impl StandardReference for Sumcheck<'_> {
    fn prove_native(
        &mut self,
        claim: F,
        grinding: &mut akita_types::ProverGrinding<'_>,
        protocol: akita_params::SumcheckProtocol,
        level: u32,
        stage: u32,
    ) -> Result<(Vec<F>, F)> {
        let shape = akita_sumcheck::SumcheckShape::new(self.num_rounds(), self.degree())?;
        let mut channel =
            akita_types::GrindingSumcheckProver::<F, F>::new(grinding, protocol, level, stage);
        Ok(akita_sumcheck::prove_sumcheck::<F, F, _, _>(
            &mut NativeRounds {
                kernel: self,
                claim,
            },
            &mut channel,
            shape,
            0,
        )?)
    }
}

pub trait EqReference {
    fn prove_native(
        &mut self,
        claim: F,
        grinding: &mut akita_types::ProverGrinding<'_>,
        level: u32,
        stage: u32,
    ) -> Result<(Vec<F>, F)>;
}
impl EqReference for EqSumcheck<'_> {
    fn prove_native(
        &mut self,
        claim: F,
        grinding: &mut akita_types::ProverGrinding<'_>,
        level: u32,
        stage: u32,
    ) -> Result<(Vec<F>, F)> {
        let shape = akita_sumcheck::SumcheckShape::new(self.num_rounds(), self.degree())?;
        let mut channel = akita_types::GrindingSumcheckProver::<F, F>::new(
            grinding,
            akita_params::SumcheckProtocol::Stage1,
            level,
            stage,
        );
        Ok(akita_sumcheck::prove_eq_factored_sumcheck::<F, F, _, _>(
            &mut NativeEqRounds {
                kernel: self,
                claim,
            },
            &mut channel,
            shape,
            0,
        )?)
    }
}

impl From<jolt_sumcheck::SumcheckError<F>> for Error {
    fn from(e: jolt_sumcheck::SumcheckError<F>) -> Self {
        Self::Protocol(e.to_string())
    }
}

impl Gpu {
    // Reference: FlashProve 9e2bdd8, prover/hiding/token_sumcheck.cuh:173-209.
    // Keep pending folds and the next sums in one submission. Akita retains its
    // CPU transcript; Metal uses command-buffer barriers instead of CUDA's
    // resident-grid synchronization. No future challenge is predicted.
    fn fused_round(
        &self,
        columns: &[Column],
        terms: &DeviceBuffer<Term>,
        point: &[F],
        degree: usize,
        domain: usize,
        equality: Option<usize>,
    ) -> Result<(Vec<Column>, Vec<F>)> {
        let round = point.len();
        let jobs: Vec<(usize, usize)> = columns
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let extra = round - c.meta.base_round as usize;
                let compact = matches!(c.meta.kind, 1 | 2 | 4 | 31 | 32 | 34 | 35);
                let periodic = matches!(c.meta.kind, 21..=23);
                let deferred_row = (c.meta.kind == 19 && round < c.meta.period.ilog2() as usize)
                    || (matches!(c.meta.kind, 37 | 38) && round < c.meta.reserved.ilog2() as usize);
                let fixed = matches!(c.meta.kind, 3 | 8 | 9 | 15 | 24 | 27 | 33)
                    || (periodic && c.meta.period == 1);
                (!fixed && !deferred_row && extra != 0 && (!compact || extra >= 4)).then(|| {
                    (
                        i,
                        if c.meta.kind == 29 {
                            (c.meta.period as usize).div_ceil(1usize << extra)
                        } else if periodic {
                            (c.meta.period as usize >> extra).max(1)
                        } else {
                            domain
                        },
                    )
                })
            })
            .collect();
        let storage_len = jobs
            .iter()
            .try_fold(0usize, |sum, &(_, len)| sum.checked_add(len))
            .and_then(|n| n.checked_mul(4))
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or(Error::Shape("folded workspace overflow"))?;
        let storage = if jobs.is_empty() {
            None
        } else {
            Some(Rc::new(DeviceBuffer::<u32>::zeroed(
                &self.device,
                storage_len,
            )?))
        };
        let mut folded = columns.to_vec();
        let mut offset = 0;
        for &(i, len) in &jobs {
            let periodic = matches!(columns[i].meta.kind, 21..=23);
            let prefix = columns[i].meta.kind == 29;
            folded[i] = Column {
                words: storage.as_ref().unwrap().clone(),
                device: self.identity.clone(),
                meta: Meta {
                    kind: if prefix {
                        29
                    } else if periodic {
                        21
                    } else {
                        0
                    },
                    len: domain as u32,
                    base_round: round as u32,
                    reserved: offset as u32,
                    period: if periodic || prefix { len as u32 } else { 0 },
                },
            };
            offset += len;
        }
        let before = self.metadata(columns)?;
        let after = self.metadata(&folded)?;
        let challenges = self.point(point)?;
        let mask = jobs.iter().fold(0u32, |mask, &(i, _)| mask | (1 << i));
        let dummy = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let destination = storage.as_deref().unwrap_or(&dummy);
        let len = domain / 2;
        let blocks = len.div_ceil(THREADS);
        let partials = DeviceBuffer::<F>::zeroed(&self.device, blocks * (degree + 1))?;
        let mut output = DeviceBuffer::<F>::zeroed(&self.device, degree + 1)?;
        let params = Params {
            len: len as u32,
            round: round as u32,
            columns: columns.len() as u32,
            terms: terms.len() as u32,
            degree: degree as u32,
            extra: [equality.map_or(0, |i| i as u32 + 1), mask, 0],
        };
        let reduction = [blocks as u32, (degree + 1) as u32];
        let mut batch = Batch::new(&self.device)?;
        // The same thread computes bound pairs, writes the next state and
        // accumulates its round polynomial; no second pass reads folded data.
        unsafe {
            let mut args = self.input_bindings(columns);
            args.extend([
                Binding::buffer(&before),
                Binding::buffer(terms),
                Binding::buffer(&challenges),
                Binding::buffer(&partials),
                Binding::value(&params),
                Binding::buffer(destination),
                Binding::buffer(&after),
            ]);
            batch.dispatch_unchecked(
                self.library.pipeline("round_sum")?,
                &args,
                Grid::linear(blocks * THREADS, THREADS),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("reduce")?,
                &[
                    Binding::buffer(&partials),
                    Binding::buffer(&output),
                    Binding::value(&reduction),
                ],
                Grid::linear((degree + 1) * THREADS, THREADS),
            )?;
        }
        self.submit(batch, 2)?;
        let q = output.read()?.to_vec();
        self.inspected(q.len() * 16);
        Ok((folded, q))
    }
    /// Reads only one final evaluation per column. This is not a PCS opening.
    pub fn evaluations(&self, columns: &[Column], point: &[F]) -> Result<Vec<F>> {
        if columns.is_empty() || columns.len() > COLUMNS {
            return Err(Error::Shape("invalid column count"));
        }
        for c in columns {
            let extra = point
                .len()
                .checked_sub(c.meta.base_round as usize)
                .ok_or(Error::Shape("fold goes backwards"))?;
            if (!(matches!(c.meta.kind, 3 | 8 | 9 | 15 | 19 | 24 | 27 | 33 | 37 | 38)
                || (matches!(c.meta.kind, 21..=23) && c.meta.period == 1))
                && extra > 4)
                || c.len() != 1usize << extra
            {
                return Err(Error::Shape("columns not reduced to terminal size"));
            }
        }
        let meta = self.metadata(columns)?;
        let challenges = self.point(point)?;
        let mut output = DeviceBuffer::<F>::zeroed(&self.device, columns.len())?;
        let p = [columns.len() as u32, point.len() as u32];
        let mut bindings = self.input_bindings(columns);
        bindings.extend([
            Binding::buffer(&meta),
            Binding::buffer(&challenges),
            Binding::buffer(&output),
            Binding::value(&p),
        ]);
        self.dispatch("end_values", &bindings, columns.len(), THREADS)?;
        let values = output.read()?.to_vec();
        self.inspected(values.len() * 16);
        Ok(values)
    }
}

impl Sumcheck<'_> {
    pub fn point(&self) -> &[F] {
        &self.point
    }
    pub fn bind_challenge(&mut self, challenge: F) -> Result<()> {
        if !self.pending {
            return Err(Error::Shape("no pending Sumcheck round"));
        }
        self.point.push(challenge);
        self.pending = false;
        Ok(())
    }
    pub fn terminal_values(&self) -> Result<Vec<F>> {
        if self.pending || self.point.len() != self.num_rounds() {
            return Err(Error::Shape("Sumcheck not finished"));
        }
        self.gpu.evaluations(&self.columns, &self.point)
    }
    pub fn terminal_expression(&self) -> Result<F> {
        let values = self.terminal_values()?;
        self.terms
            .iter()
            .try_fold(F::zero(), |sum, t| Ok(sum + t.evaluate(&values)?))
    }
}
impl ProveRounds<F, Error> for Sumcheck<'_> {
    fn num_rounds(&self) -> usize {
        self.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>> {
        if let Some(r) = bind {
            self.bind_challenge(r)?;
        }
        if self.pending || round != self.point.len() || round >= self.num_rounds() {
            return Err(Error::Shape("out-of-order Sumcheck round"));
        }
        let (columns, coefficients) = self.gpu.fused_round(
            &self.columns,
            &self.term_buffer,
            &self.point,
            self.degree,
            self.original_len >> round,
            None,
        )?;
        self.columns = columns;
        let sum = coefficients.iter().copied().sum::<F>() + coefficients[0];
        if sum != previous_claim {
            return Err(Error::Arithmetic("Sumcheck input claim does not hold"));
        }
        self.pending = true;
        Ok(UnivariatePoly::new(coefficients))
    }
    fn finish_rounds(&mut self, bind: F) -> Result<()> {
        self.bind_challenge(bind)?;
        if self.point.len() != self.num_rounds() {
            return Err(Error::Shape("Sumcheck finished early"));
        }
        Ok(())
    }
}

impl EqSumcheck<'_> {
    pub fn current_tau(&self) -> F {
        self.tau
            .get(self.kernel.point.len())
            .copied()
            .unwrap_or(F::zero())
    }
    pub fn round_polynomial(
        &mut self,
        round: usize,
        claim: F,
    ) -> Result<jolt_poly::OmittedConstantPoly<F>> {
        let k = &mut self.kernel;
        if k.pending || round != k.point.len() || round >= self.tau.len() {
            return Err(Error::Shape("out-of-order normalized round"));
        }
        let (columns, q) = k.gpu.fused_round(
            &k.columns,
            &k.term_buffer,
            &k.point,
            k.degree,
            k.original_len >> round,
            Some(self.equality),
        )?;
        if q[0] + self.tau[round] * q[1..].iter().copied().sum::<F>() != claim {
            return Err(Error::Arithmetic("normalized input claim does not hold"));
        }
        k.columns = columns;
        k.pending = true;
        Ok(jolt_poly::OmittedConstantPoly::from_q_coefficients(q))
    }
    pub fn bind_challenge(&mut self, round: usize, challenge: F) -> Result<()> {
        if round != self.kernel.point.len() {
            return Err(Error::Shape("out-of-order normalized challenge"));
        }
        self.kernel.bind_challenge(challenge)
    }
    pub fn finish(&self) -> Result<()> {
        if self.kernel.pending || self.kernel.point.len() != self.tau.len() {
            return Err(Error::Shape("normalized Sumcheck not finished"));
        }
        Ok(())
    }
    pub fn terminal_values(&self) -> Result<Vec<F>> {
        let mut values = self.kernel.terminal_values()?;
        values.truncate(self.equality);
        Ok(values)
    }
    pub fn terminal_expression(&self) -> Result<F> {
        let mut values = self.kernel.terminal_values()?;
        values[self.equality] = F::one();
        self.kernel
            .terms
            .iter()
            .try_fold(F::zero(), |sum, t| Ok(sum + t.evaluate(&values)?))
    }
}

impl Gpu {
    fn point(&self, point: &[F]) -> Result<DeviceBuffer<u32>> {
        let zero = [F::zero()];
        Ok(DeviceBuffer::from_slice(
            &self.device,
            bytemuck::cast_slice(if point.is_empty() { &zero } else { point }),
        )?)
    }
}

// Test-only attribution. Split submissions change scheduling, so these timings
// explain kernel costs rather than replacing the unsplit proof measurement.
thread_local! {
    pub(crate) static TAIL_LIMIT: Cell<usize> = const { Cell::new(512) };
    static DISPATCH_PROFILE: std::cell::RefCell<Option<Vec<(String, f64)>>> = const { std::cell::RefCell::new(None) };
}
pub(crate) fn profile_dispatch<'a>(
    gpu: &Gpu,
    name: &str,
    bindings: &[Binding<'a>],
    grid: Grid,
) -> Result<bool> {
    if !DISPATCH_PROFILE.with(|p| p.borrow().is_some()) {
        return Ok(false);
    }
    let mut batch = Batch::new(&gpu.device)?;
    // Same validated bindings, grid and dispatch order as production.
    unsafe {
        batch.dispatch_unchecked(gpu.library.pipeline(name)?, bindings, grid)?;
    }
    let seconds = batch.commit_and_wait()?.as_secs_f64();
    DISPATCH_PROFILE.with(|p| {
        p.borrow_mut()
            .as_mut()
            .unwrap()
            .push((name.to_owned(), seconds))
    });
    Ok(true)
}
pub(crate) fn dispatch_profile(active: bool) -> Vec<(String, f64)> {
    DISPATCH_PROFILE.with(|p| {
        p.replace(if active { Some(Vec::new()) } else { None })
            .unwrap_or_default()
    })
}
