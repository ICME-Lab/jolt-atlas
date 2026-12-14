// Experimental verifier only. The standard, independently built verifier
// is the control. No external value participates in the answer path.
mod pages {
    use super::*;
    use akita_error::AkitaError;
    use akita_types::{
        setup_claims::{SetupClaim as Claim, SetupPolynomialId as Id, SetupQuery as Query},
        AkitaExpandedSetup, AkitaVerifierSetup,
    };
    use akita_verifier::{AkitaVerifier, SetupClaimAccumulator, SetupClaimAdvice, SetupMode, TrustedTerminalCache};
    use jolt_field::MulBaseUnreduced;
    const D: usize = 64;
    const PAGE: usize = 4096;
    type Checked<T> = std::result::Result<T, AkitaError>;

    struct Seeded<'a> {
        setup: &'a AkitaExpandedSetup<F>,
        id: Id,
        direct: usize,
        log: Vec<(Vec<u8>, E)>,
        audit: bool,
    }
    fn name(query: &Query<E>) -> Checked<Vec<u8>> {
        let mut bytes = vec![];
        query.append_descriptor_bytes::<F>(&mut bytes)?;
        Ok(bytes)
    }
    impl SetupClaimAdvice<E> for Seeded<'_> {
        fn answer(&mut self, q: &Query<E>) -> Checked<E> {
            let start = Instant::now();
            q.validate(&self.id)?;
            // The only exported queries are contributions of actual folds.
            // The smallest containing domain avoids padding every later level
            // to the length of the root. The checked claim keeps its full id.
            let mut n = D;
            let local = loop {
                let id = Id::new::<F, E>(self.setup, n)?;
                if q.validate(&id).is_ok() {
                    break id;
                }
                n = n
                    .checked_mul(2)
                    .filter(|&x| x <= self.id.field_len())
                    .ok_or(AkitaError::InvalidProof)?;
            };
            let bytes = q.compilation_bytes(&local, D)?;
            let terms = q.compile(&local, D, Some(&mut { bytes }))?;
            let rows = terms.iter().map(|t| t.active_index_len()).max().unwrap_or(0);
            let fields = rows
                .checked_mul(D)
                .filter(|&x| x <= self.direct)
                .ok_or(AkitaError::InvalidProof)?;
            if terms.iter().any(|t| {
                t.coefficient().len() != D
                    || t.lane() >= t.lanes()
                    || t.active_index_len() > t.index_len()
                    || t.index_len() != n / D
            }) {
                return Err(AkitaError::InvalidProof);
            }
            let split = start.elapsed().as_nanos();
            let seed = &self.setup.descriptor().setup_seed;
            let full = self
                .audit
                .then(|| akita_types::derive_public_matrix_prefix::<F>(fields, seed));
            let value = (0..fields.div_ceil(PAGE))
                .into_par_iter()
                .map_init(
                    || vec![F::zero(); PAGE],
                    |page, k| -> Checked<E> {
                        let lo = k * PAGE;
                        let hi = fields.min(lo + PAGE);
                        let data = &mut page[..hi - lo];
                        akita_types::derive_public_matrix_range(lo, data, seed)?;
                        if let Some(ref all) = full {
                            if all.as_field_slice()[lo..hi] != *data {
                                return Err(AkitaError::InvalidProof);
                            }
                        }
                        let mut sum = E::zero();
                        for term in &terms {
                            let stride = term.lanes();
                            let first = lo / D;
                            let offset = (term.lane() + stride - first % stride) % stride;
                            let end = (hi / D).min(term.active_index_len());
                            for row in (first + offset..end).step_by(stride) {
                                let w = term.index_weight(row);
                                if !w.is_zero() {
                                    let i = D * (row - first);
                                    sum += w * E::dot_base(term.coefficient(), &data[i..i + D]);
                                }
                            }
                        }
                        Ok(sum)
                    },
                )
                .try_reduce(E::zero, |a, b| Ok(a + b))?;
            if self.audit {
                eprintln!("page value {:?}", value);
                // Check the lane decomposition on its full domain, including
                // the omitted tail and all lanes of every row.
                let wide = q.compile(&self.id, D, None)?;
                let data = full.as_ref().unwrap().as_field_slice();
                if wide.len() != terms.len() {
                    return Err(AkitaError::InvalidProof);
                }
                let mut independent = E::zero();
                for (x, y) in terms.iter().zip(&wide) {
                    if x.coefficient() != y.coefficient()
                        || x.active_index_len() != y.active_index_len()
                        || (0..y.index_len()).any(|i| {
                            x.index_weight(i) != y.index_weight(i)
                                || (i >= y.active_index_len() && !y.index_weight(i).is_zero())
                        })
                    {
                        return Err(AkitaError::InvalidProof);
                    }
                    for (i, row) in data.chunks_exact(D).enumerate() {
                        let w = y.index_weight(i);
                        if !w.is_zero() {
                            independent += w * E::dot_base(y.coefficient(), row);
                        }
                    }
                }
                if independent != value {
                    return Err(AkitaError::InvalidProof);
                }
            }
            self.log.push((name(q)?, value));
            eprintln!(
                "page claim {} {} {} {} {} {} {} {} {}",
                self.log.len(),
                n,
                fields,
                terms.len(),
                terms.iter().map(|t| t.lanes()).max().unwrap_or(0),
                bytes,
                split,
                start.elapsed().as_nanos(),
                self.audit as u8
            );
            Ok(value)
        }
    }
    impl Seeded<'_> {
        fn close(&self, claims: &[Claim<E>], levels: usize) -> Checked<()> {
            if claims.len() != levels || claims.len() != self.log.len() {
                return Err(AkitaError::InvalidProof);
            }
            for (claim, (q, v)) in claims.iter().zip(&self.log) {
                if claim.polynomial() != &self.id || claim.value() != *v || name(claim.query())? != *q {
                    return Err(AkitaError::InvalidProof);
                }
            }
            Ok(())
        }
    }

    pub(super) struct Reader {
        verifier: AkitaVerifier<Coef>,
        direct: usize,
        levels: usize,
        audit: bool,
    }
    impl Reader {
        pub(super) fn new(material: &Material, scheme: &AkitaCommitmentScheme<Coef>) -> Result<Self> {
            let mode = std::env::var("AKITA_PAGES").unwrap_or_default();
            if mode.is_empty() {
                return Ok(Self {
                    verifier: scheme.verifier(material.verifier(scheme)?)?,
                    direct: 0,
                    levels: 0,
                    audit: false,
                });
            }
            if !matches!(mode.as_str(), "on" | "audit") || material.full.is_some() {
                return Err("set AKITA_PUBLIC_SETUP=prefix for pages".into());
            }
            let cat = scheme.schedules();
            let row = cat.rows().next().ok_or("missing row")?;
            let schedule = row.schedule();
            let req = akita_config::SetupRequirements::from_catalog::<Coef>(cat, material.n, material.count)?;
            if cat.rows().count() != 1
                || !req.prefix_slot_ids().is_empty()
                || schedule
                    .recursive_folds
                    .iter()
                    .any(|f| f.params.setup_prefix().is_some())
            {
                return Err("expected one direct schedule".into());
            }
            let layout = row.profiles().opening_layout()?;
            let size = |mode| akita_params::verifier_setup_matrix_capacity_for_schedule(schedule, &layout, mode);
            let direct = size(SetupMode::Check)?.num_field_elements;
            let count = size(SetupMode::Defer)?.num_field_elements;
            let mut terminal = 0;
            akita_params::accumulate_terminal_matrix_field_elements(&schedule.terminal, &mut terminal)?;
            if count == 0 || count.max(terminal) > direct || direct > req.matrix_capacity().num_field_elements {
                return Err("setup bounds".into());
            }
            let seed = akita_types::sample_akita_setup_seed();
            let descriptor = akita_types::AkitaSetupDescriptor {
                max_num_vars: material.n,
                max_num_batched_polys: material.count,
                num_field_elements: count,
                setup_seed: seed.clone(),
            };
            let shared_matrix = akita_types::derive_public_matrix_prefix::<F>(count, &seed);
            let setup = AkitaVerifierSetup::from_parts(
                Arc::new(AkitaExpandedSetup {
                    descriptor,
                    shared_matrix,
                }),
                akita_types::SetupPrefixVerifierRegistry::new(seed),
            )?;
            let verifier = AkitaVerifier::for_selection(
                setup,
                cat.clone(),
                row.selection(),
                Some(TrustedTerminalCache::Seeded),
                SetupMode::Defer,
            )?;
            if !verifier.admits(row.selection().row_digest) {
                return Err("unadmitted row".into());
            }
            eprintln!(
                "page setup {} {} {} {}",
                direct,
                count,
                terminal,
                verifier.terminal_ntt_cache_bytes()
            );
            Ok(Self {
                verifier,
                direct,
                levels: 1 + schedule.recursive_folds.len(),
                audit: mode == "audit",
            })
        }

        pub(super) fn verify(
            &self,
            proof: &[u8],
            domain: &[u8],
            statement: GroupBatchStatement<'_, E, F>,
        ) -> Result<()> {
            if self.levels == 0 {
                return Ok(self.verifier.batched_verify(
                    proof,
                    domain,
                    statement,
                    BasisMode::Lagrange,
                    SetupPolicy::Check(None),
                )?);
            }
            let setup = self.verifier.setup().expanded();
            let id = Id::new::<F, E>(setup, self.direct.checked_next_power_of_two().ok_or("setup length")?)?;
            let mut local = Seeded {
                setup,
                id: id.clone(),
                direct: self.direct,
                log: vec![],
                audit: self.audit,
            };
            let mut acc = SetupClaimAccumulator::new(id.clone()).with_advice(&mut local);
            self.verifier.batched_verify(
                proof,
                domain,
                statement,
                BasisMode::Lagrange,
                SetupPolicy::Defer(&mut acc),
            )?;
            let mut claims = acc.into_pending();
            local.close(&claims, self.levels)?;
            if self.audit {
                if self.levels < 2 || local.close(&claims[1..], self.levels).is_ok() {
                    return Err("missing answer".into());
                }
                claims.swap(0, 1);
                if local.close(&claims, self.levels).is_ok() {
                    return Err("permuted query".into());
                }
                claims.swap(0, 1);
                let zero = claims[0].clone();
                claims[0] = Claim::new(id.clone(), zero.query().clone(), zero.value() + E::one())?;
                if local.close(&claims, self.levels).is_ok() {
                    return Err("changed answer".into());
                }
                claims[0] = Claim::new(id, claims[1].query().clone(), zero.value())?;
                if local.close(&claims, self.levels).is_ok() {
                    return Err("changed query".into());
                }
                claims[0] = zero;
                local.close(&claims, self.levels)?;
            }
            eprintln!("page closed {} {}", claims.len(), self.audit as u8);
            Ok(())
        }
    }
}
