// CPU protocol orchestration is retained solely as a test oracle. The
// production crate has no CPU transcript progression or native callback driver.
use akita_gpu_prover::*;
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
