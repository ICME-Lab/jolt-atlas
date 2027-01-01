//! Order is fixed by the validated catalog, independently of when the roots were committed.
use super::*;

pub struct Joint {
    last: Group,
    profiles: [GroupCommitPhaseParams; 3],
}

impl Joint {
    pub fn load() -> Result<Self> {
        let cat = ValidatedScheduleCatalog::from_artifact_bytes(
            include_bytes!("../joint.catalog"),
            Word::schedule_family_name(),
            &policy_of::<Word>(CHUNKS),
            Word::ring_challenge_config,
        )?;
        let scheme = AkitaCommitmentScheme::new(TrustedScheduleCatalog::<Word>::new(cat, CHUNKS)?);
        let mut rows = scheme.schedules().rows();
        let row = rows.next().ok_or("missing joint schedule")?;
        check(rows.next().is_none(), "ambiguous joint schedule")?;
        let group = row.profiles();
        let [a, b] = group.precommitteds.as_slice() else {
            return Err("expected two prior roots".into());
        };
        let profiles = [*a, *b, group.final_group];
        for (n, profile) in [26, 30, 32].into_iter().zip(profiles) {
            let single = Group::schedule(n, 1)?;
            let key = GroupedGenerationRequest::new(PolynomialGroupLayout::new(n, 1), vec![]).key();
            check(
                single.resolve_key(&key)?.profiles().final_group == profile,
                "producer mismatch",
            )?;
        }
        drop(rows);
        let setup = scheme.setup_prover(32, 3)?;
        Ok(Self {
            last: Group {
                scheme,
                setup,
                params: profiles[2],
            },
            profiles,
        })
    }
    pub fn device_setup(&self, out: impl std::io::Write) -> Result<()> {
        self.last.device_setup(out)
    }
    pub fn verify(&self, groups: [(&[u8], Query); 3], binding: &[u8], proof: &[u8]) -> Result<()> {
        check(binding.len() == 32, "joint binding")?;
        let roots = self
            .profiles
            .iter()
            .zip(&groups)
            .map(|(&p, (r, _))| Group::parse_for(p, r))
            .collect::<Result<Vec<_>>>()?;
        let mut claims = Vec::with_capacity(3);
        for (committed, (_, q)) in roots.iter().zip(groups) {
            claims.push(PolynomialGroupClaims::new(q.point, q.values, committed)?);
        }
        let g = &self.last;
        let row = g
            .scheme
            .schedules()
            .rows()
            .next()
            .ok_or("missing joint schedule")?;
        let statement =
            GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(claims)?)?;
        g.scheme
            .verifier(g.scheme.setup_verifier(&g.setup)?)?
            .batched_verify(
                proof,
                binding,
                statement,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )?;
        Ok(())
    }
}
